import cv2
import numpy as np


def gray_world_white_balance(img_bgr: np.ndarray) -> np.ndarray:
    """Корекція кольору: баланс білого за припущенням «сірого світу» (Gray World)."""
    img_f = img_bgr.astype(np.float32)
    means = img_f.mean(axis=(0, 1)) + 1e-6
    gray_mean = float(means.mean())
    balanced = img_f * (gray_mean / means)
    return np.clip(balanced, 0, 255).astype(np.uint8)


def preprocess_color(img_bgr: np.ndarray, cfg) -> np.ndarray:
    """Корекція кольору (Gray World + CLAHE) без перетворення у відтінки сірого."""
    work = img_bgr.copy()

    if cfg.use_white_balance:
        work = gray_world_white_balance(work)

    if cfg.use_clahe:
        lab = cv2.cvtColor(work, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        clahe = cv2.createCLAHE(
            clipLimit=cfg.clahe_clip_limit,
            tileGridSize=cfg.clahe_tile_grid,
        )
        l_clahe = clahe.apply(l_chan)
        work = cv2.cvtColor(cv2.merge((l_clahe, a_chan, b_chan)), cv2.COLOR_LAB2BGR)

    return work


def preprocess(img_bgr, cfg, is_highres: bool = False):
    work = preprocess_color(img_bgr, cfg)

    # Перетворення у відтінки сірого та просторова фільтрація
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)

    if is_highres and cfg.use_bing_blur:
        gray = cv2.GaussianBlur(gray, cfg.bing_blur_kernel, cfg.bing_blur_sigma)

    if cfg.use_median:
        gray = cv2.medianBlur(gray, 3)

    return gray
