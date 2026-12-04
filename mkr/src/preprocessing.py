import cv2
from config import PROCESS_WIDTH, GAUSSIAN_KERNEL, CLAHE_CLIP_LIMIT, CLAHE_TILE_GRID_SIZE


def resize_frame(frame, target_width=PROCESS_WIDTH):
    """Пропорційне масштабування кадру до цільової ширини для стабільної та швидкої обробки."""
    h, w = frame.shape[:2]
    if w == target_width:
        return frame
    scale = target_width / float(w)
    target_height = int(round(h * scale))
    return cv2.resize(frame, (target_width, target_height), interpolation=cv2.INTER_AREA)


def enhance_frame(frame):
    """
    Попередня обробка та покращення якості кадру:
    1. Масштабування 4K-кадру до робочої роздільності.
    2. Зменшення шумів (фільтрація Гаусса).
    3. Адаптивне вирівнювання гістограми яскравості (CLAHE) у просторі LAB.
    """
    resized = resize_frame(frame)
    denoised = cv2.GaussianBlur(resized, GAUSSIAN_KERNEL, 0)
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID_SIZE)
    l_enhanced = clahe.apply(l_channel)

    enhanced_lab = cv2.merge((l_enhanced, a_channel, b_channel))
    enhanced_bgr = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)
    return enhanced_bgr