import json
import os
import time

import cv2
import numpy as np

from config import (
    VIDEO_PATH,
    OUTPUT_DIR,
    OUTPUT_VIDEO_PATH,
    OUTPUT_PLOT_PATH,
    OUTPUT_JSON_PATH,
    SCREENSHOT_TEMPLATE,
    PROCESS_WIDTH,
    WARMUP_FRAMES,
    COUNT_LINE_Y_RATIO,
    MAX_AGE,
    MIN_TRACK_HITS,
    MAX_SAVED_SCREENSHOTS,
    SHOW_PREVIEW_WINDOW,
    PREVIEW_SCALE,
)
from src.preprocessing import resize_frame, enhance_frame
from src.detector import MotionDetector
from src.tracker import Tracker
from src.counter import LineCounter
from src.visualization import draw_frame, save_research_plots


def pick_evenly(items, n):
    """Обирає n елементів, рівномірно розподілених по списку."""
    if len(items) <= n:
        return list(items)
    idx = np.linspace(0, len(items) - 1, n).round().astype(int)
    return [items[i] for i in sorted(set(idx))]


def main():
    if not os.path.exists(VIDEO_PATH):
        print(f"[ERROR] Відеофайл не знайдено: {VIDEO_PATH}")
        return
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    cap = cv2.VideoCapture(VIDEO_PATH)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    proc_w = PROCESS_WIDTH
    proc_h = int(round(orig_h * PROCESS_WIDTH / float(orig_w)))
    line_y = int(proc_h * COUNT_LINE_Y_RATIO)

    print("=" * 64)
    print("МКР № 9: підрахунок кількості автівок у відеопотоці")
    print("=" * 64)
    print(f"[INFO] Відео: {os.path.basename(VIDEO_PATH)}, {orig_w}x{orig_h}, {src_fps:.2f} fps, кадрів: {total_frames}")
    print(f"[INFO] Робоча роздільність: {proc_w}x{proc_h}; лінія підрахунку: y = {line_y} "
          f"({COUNT_LINE_Y_RATIO:.2f} H)")
    print(f"[INFO] Прогрів MOG2: {WARMUP_FRAMES} кадрів; MAX_AGE = {MAX_AGE}; MIN_TRACK_HITS = {MIN_TRACK_HITS}")

    writer = cv2.VideoWriter(OUTPUT_VIDEO_PATH, cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (proc_w, proc_h))
    if not writer.isOpened():
        print("[ERROR] Не вдалося створити відеофайл для запису.")
        return

    detector = MotionDetector()
    tracker = Tracker()
    counter = LineCounter(line_y)

    can_show = SHOW_PREVIEW_WINDOW and (os.name == "nt" or bool(os.environ.get("DISPLAY")))
    window_name = "Vehicle Counting - Press Q or ESC to exit"

    frame_ids, cumulative, active_per_frame = [], [], []
    crossing_shots = []   # (frame_idx, jpeg_bytes) для кожного перетину
    frame_idx = 0
    t_start = time.perf_counter()

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        resized = resize_frame(frame)
        enhanced = enhance_frame(resized)    # resize_frame тут — no-op (ширина вже PROCESS_WIDTH)

        boxes = detector.detect(enhanced)    # MOG2 обов'язково «бачить» кожен кадр, у т.ч. прогрівні
        newly_counted = []
        if frame_idx > WARMUP_FRAMES:
            tracker.update(boxes)
            newly_counted = counter.update(tracker.tracks, frame_idx)

        visible = tracker.visible_tracks()
        annotated = draw_frame(resized, visible, line_y, counter.total_vehicles,
                               frame_idx, total_frames, flash=bool(newly_counted))
        writer.write(annotated)

        frame_ids.append(frame_idx)
        cumulative.append(counter.total_vehicles)
        active_per_frame.append(len(visible))

        if newly_counted:
            ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if ok:
                crossing_shots.append((frame_idx, buf.tobytes()))
            ids = ", ".join(str(t.track_id) for t in newly_counted)
            print(f"[COUNT] кадр {frame_idx:4d}: перетин лінії, ID {ids} -> Total Vehicles = {counter.total_vehicles}")

        if can_show:
            cv2.imshow(window_name, cv2.resize(annotated, (0, 0), fx=PREVIEW_SCALE, fy=PREVIEW_SCALE))
            if (cv2.waitKey(1) & 0xFF) in (27, ord("q"), ord("Q")):
                print("[INFO] Перегляд зупинено користувачем.")
                break

        if frame_idx % 100 == 0:
            elapsed = time.perf_counter() - t_start
            print(f"[INFO] Оброблено {frame_idx}/{total_frames} кадрів ({frame_idx / elapsed:.1f} FPS)")

    elapsed = time.perf_counter() - t_start
    cap.release()
    writer.release()
    if can_show:
        cv2.destroyAllWindows()

    avg_fps = frame_idx / elapsed if elapsed > 0 else 0.0

    # Контрольні скріншоти — рівномірно по всьому відео
    saved_shots = []
    for i, (fidx, data) in enumerate(pick_evenly(crossing_shots, MAX_SAVED_SCREENSHOTS), start=1):
        path = SCREENSHOT_TEMPLATE.format(i)
        with open(path, "wb") as f:
            f.write(data)
        saved_shots.append({"file": os.path.basename(path), "frame": fidx})

    save_research_plots(frame_ids, cumulative, active_per_frame, counter.events)

    results = {
        "video": {
            "path": os.path.basename(VIDEO_PATH),
            "original_resolution": [orig_w, orig_h],
            "processing_resolution": [proc_w, proc_h],
            "fps": round(src_fps, 3),
            "total_frames": total_frames,
            "processed_frames": frame_idx,
        },
        "parameters": {
            "count_line_y": line_y,
            "count_line_y_ratio": COUNT_LINE_Y_RATIO,
            "warmup_frames": WARMUP_FRAMES,
            "max_age": MAX_AGE,
            "min_track_hits": MIN_TRACK_HITS,
        },
        "total_unique_tracks_created": tracker.total_created,
        "suppressed_duplicate_crossings": counter.suppressed,
        "total_vehicles": counter.total_vehicles,
        "count_events": [
            {"frame": f, "track_id": tid, "direction": d} for f, tid, d in counter.events
        ],
        "direction_summary": {
            "down": sum(1 for _, _, d in counter.events if d == "down"),
            "up": sum(1 for _, _, d in counter.events if d == "up"),
        },
        "max_active_tracks": int(max(active_per_frame)) if active_per_frame else 0,
        "average_processing_fps": round(avg_fps, 2),
        "processing_time_sec": round(elapsed, 2),
        "screenshots": saved_shots,
    }
    with open(OUTPUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 64)
    print("ПІДСУМОК")
    print("=" * 64)
    print(f"  Параметри відео               : {orig_w}x{orig_h} @ {src_fps:.2f} fps, {frame_idx} кадрів")
    print(f"  Усього створено треків        : {tracker.total_created} (включно з відкинутим шумом)")
    print(f"  Придушено дублікатів перетину : {counter.suppressed}")
    print(f"  Підсумковий лічильник авто    : {counter.total_vehicles}")
    print(f"  Напрямки (вниз / вгору)       : {results['direction_summary']['down']} / {results['direction_summary']['up']}")
    print(f"  Середній FPS обробки          : {avg_fps:.2f}")
    print(f"  Відео                         : {OUTPUT_VIDEO_PATH}")
    print(f"  Графік                        : {OUTPUT_PLOT_PATH}")
    print(f"  JSON                          : {OUTPUT_JSON_PATH}")
    print(f"  Скріншотів                    : {len(saved_shots)}")


if __name__ == "__main__":
    main()
