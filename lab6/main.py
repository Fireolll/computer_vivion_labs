import os
import cv2
import numpy as np
import pandas as pd

from config import (
    VIDEO_PATH,
    OUTPUT_DIR,
    MOG2_HISTORY,
    MOG2_VAR_THRESHOLD,
    MORPH_CLOSE_KERNEL_SIZE,
    MORPH_OPEN_KERNEL_SIZE,
    MIN_CONTOUR_AREA,
    MAX_CONTOUR_AREA_RATIO,
    MIN_CONTOUR_WIDTH,
    MIN_CONTOUR_HEIGHT,
    TRAIN_SPLIT_RATIO,
    SAMPLE_FRAME_INDEX,
    MAX_SAVED_TEST_FRAMES,
    SHOW_PREVIEW_WINDOW,
)
from src.preprocessing import resize_frame, enhance_frame
from src.features import extract_features
from src.classifier import train_hierarchical_identifier
from src.visualization import save_research_plots


def detect_vehicles_in_mask(fg_mask, frame_shape):
    """Повертає відфільтровані обмежувальні рамки (x, y, w, h) транспортних засобів."""
    frame_area = frame_shape[0] * frame_shape[1]
    max_area = frame_area * MAX_CONTOUR_AREA_RATIO

    contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bboxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = w * h
        if (
            MIN_CONTOUR_AREA <= area <= max_area
            and w >= MIN_CONTOUR_WIDTH
            and h >= MIN_CONTOUR_HEIGHT
        ):
            bboxes.append((x, y, w, h))
    return bboxes


def collect_train_features(video_path, train_end_frame):
    """Фаза 1 (Train): Збір векторів ознак на навчальній частині відеопотоку."""
    cap = cv2.VideoCapture(video_path)
    bg_subtractor = cv2.createBackgroundSubtractorMOG2(
        history=MOG2_HISTORY, varThreshold=MOG2_VAR_THRESHOLD, detectShadows=False
    )
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, MORPH_CLOSE_KERNEL_SIZE)
    open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, MORPH_OPEN_KERNEL_SIZE)

    train_features = []
    sample_orig, sample_enh = None, None
    frame_idx = 0

    while frame_idx < train_end_frame:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        resized_orig = resize_frame(frame)
        enhanced = enhance_frame(frame)

        if frame_idx == SAMPLE_FRAME_INDEX:
            sample_orig, sample_enh = resized_orig.copy(), enhanced.copy()

        fg_mask = bg_subtractor.apply(enhanced)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, close_kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, open_kernel)

        # Пропускаємо перші 15 кадрів ініціалізації моделі фону MOG2
        if frame_idx <= 15:
            continue

        for x, y, w, h in detect_vehicles_in_mask(fg_mask, enhanced.shape):
            roi = enhanced[y:y + h, x:x + w]
            feat = extract_features(roi, (x, y, w, h))
            train_features.append(feat)

    cap.release()
    return np.array(train_features), sample_orig, sample_enh


def evaluate_and_visualize_test(video_path, train_end_frame, scaler, knn, label_map):
    """
    Фаза 2 (Test): Перевірка навченої моделі на невикористаній тестовій частині відео,
    підрахунок статистики передбачень та збереження розмічених кадрів у output/.
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    bg_subtractor = cv2.createBackgroundSubtractorMOG2(
        history=MOG2_HISTORY, varThreshold=MOG2_VAR_THRESHOLD, detectShadows=False
    )
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, MORPH_CLOSE_KERNEL_SIZE)
    open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, MORPH_OPEN_KERNEL_SIZE)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    test_frames_count = max(1, total_frames - train_end_frame)
    save_interval = max(1, test_frames_count // (MAX_SAVED_TEST_FRAMES + 1))

    window_name = "Vehicle Identification (Test Split) - Press Q or ESC to exit"
    can_show = SHOW_PREVIEW_WINDOW and (os.name == "nt" or bool(os.environ.get("DISPLAY")))
    window_initialized = False

    frame_idx = 0
    saved_count = 0
    test_predictions = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        enhanced = enhance_frame(frame)
        fg_mask = bg_subtractor.apply(enhanced)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, close_kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, open_kernel)

        # Навчальні кадри використовуємо лише для актуального стану фону MOG2
        if frame_idx <= train_end_frame:
            continue

        bboxes = detect_vehicles_in_mask(fg_mask, enhanced.shape)
        annotated = enhanced.copy()

        for x, y, w, h in bboxes:
            roi = enhanced[y:y + h, x:x + w]
            feat = extract_features(roi, (x, y, w, h)).reshape(1, -1)
            feat_scaled = scaler.transform(feat)

            cluster_id = int(knn.predict(feat_scaled)[0])
            vehicle_type = label_map[cluster_id]
            test_predictions.append(vehicle_type)

            color = (0, 220, 0) if "Compact" in vehicle_type else (0, 165, 255)
            cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
            cv2.putText(
                annotated,
                vehicle_type,
                (x, max(20, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
            )

        cv2.putText(
            annotated,
            f"TEST SPLIT | Frame: {frame_idx}/{total_frames}",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )

        # Збереження контрольних розмічених кадрів у output/
        test_rel_idx = frame_idx - train_end_frame
        if len(bboxes) > 0 and saved_count < MAX_SAVED_TEST_FRAMES and test_rel_idx % save_interval == 0:
            saved_count += 1
            out_img_path = os.path.join(OUTPUT_DIR, f"detected_test_frame_{saved_count:02d}.jpg")
            cv2.imwrite(out_img_path, annotated)
            print(f"[INFO] Збережено розмічений тестовий кадр: {out_img_path}")

        if can_show:
            if not window_initialized:
                cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
                window_initialized = True

            # Перевірка, чи користувач не закрив вікно хрестиком (×)
            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                print("[INFO] Вікно закрито користувачем.")
                break

            preview = cv2.resize(annotated, (0, 0), fx=0.65, fy=0.65)
            cv2.imshow(window_name, preview)

            key = cv2.waitKey(25) & 0xFF
            # Вихід по Esc (27), 'q'/'Q' (англ.) або 'й'/'Й' (укр. розкладка)
            if key in (27, ord("q"), ord("Q"), ord("й") & 0xFF, ord("Й") & 0xFF):
                print("[INFO] Перегляд зупинено натисканням клавіші виходу.")
                break

    cap.release()
    if window_initialized:
        cv2.destroyAllWindows()
        cv2.waitKey(1)

    return test_predictions


def main():
    if not os.path.exists(VIDEO_PATH):
        print(f"[ERROR] Відеофайл не знайдено за шляхом: {VIDEO_PATH}")
        return

    cap = cv2.VideoCapture(VIDEO_PATH)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    train_end_frame = int(total_frames * TRAIN_SPLIT_RATIO)
    print(f"[INFO] Вхідне відео: {orig_w}x{orig_h}, всього кадрів: {total_frames}")
    print(f"[INFO] Розділення вибірки: Train = 1..{train_end_frame} ({int(TRAIN_SPLIT_RATIO*100)}%), "
          f"Test = {train_end_frame+1}..{total_frames} ({100 - int(TRAIN_SPLIT_RATIO*100)}%)")

    print("\n[INFO] Фаза 1: Збір векторів ознак на навчальній вибірці...")
    train_features, sample_orig, sample_enh = collect_train_features(VIDEO_PATH, train_end_frame)

    if len(train_features) < 5:
        print("[ERROR] Недостатньо об'єктів у навчальній вибірці для побудови моделі.")
        return

    df_features = pd.DataFrame(
        train_features,
        columns=["Area", "Aspect_Ratio", "Mean_H", "Mean_S", "Mean_V", "Hu_Moment_1_Log"],
    )
    print(f"\n[INFO] Зібрано навчальних ROI: {len(train_features)} "
          f"(середня кількість об'єктів на кадр: {len(train_features) / max(1, train_end_frame - 15):.2f})")
    print("[INFO] Статистика навчальних векторів ознак (верифікація):")
    print(df_features.describe().round(2))

    # Навчання ієрархічної моделі та обчислення метрик якості кластеризації
    scaler, knn, Z, label_map, metrics = train_hierarchical_identifier(train_features)
    print("\n[INFO] Метрики якості ієрархічної кластеризації (Train):")
    print(f"  - Cophenetic Correlation Coefficient: {metrics['cophenetic_correlation']:.4f}")
    print(f"  - Silhouette Score: {metrics['silhouette_score']:.4f}")
    print(f"  - Інтерпретація кластерів: {label_map}")

    # Візуалізація гістограм та дендрограми
    if sample_orig is not None:
        save_research_plots(sample_orig, sample_enh, Z)

    # Тестування на невикористаній частині відеопотоку та збереження розмічених кадрів
    print("\n[INFO] Фаза 2: Валідація моделі на тестовій вибірці та збереження кадрів...")
    test_preds = evaluate_and_visualize_test(VIDEO_PATH, train_end_frame, scaler, knn, label_map)
    if test_preds:
        pred_counts = pd.Series(test_preds).value_counts().to_dict()
        print(f"[INFO] Розподіл класифікованих об'єктів на тестовій вибірці (ROI): {pred_counts}")


if __name__ == "__main__":
    main()