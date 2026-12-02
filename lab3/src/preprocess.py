"""Етапи 1–2: Завантаження, корекція кольору/гістограми (LAB+CLAHE) та двостороння фільтрація."""
import os
from typing import Tuple

import cv2
import numpy as np

from .config import PipelineConfig


def load_image(image_path: str) -> np.ndarray:
    """Завантажує вхідне зображення; у разі відсутності файлу підіймає FileNotFoundError."""
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Вхідне зображення не знайдено: {image_path}")
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Не вдалося декодувати зображення: {image_path}")
    return img


def apply_gamma(image: np.ndarray, gamma: float) -> np.ndarray:
    """Гамма-корекція I_out = 255 * (I_in / 255)^(1/gamma) через LUT."""
    if abs(gamma - 1.0) < 1e-3:
        return image
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(image, table)


def enhance_and_filter(
    bgr: np.ndarray, cfg: PipelineConfig
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Перетворення у LAB, CLAHE, гамма-корекція та двостороння фільтрація."""
    gray_before = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    work = bgr.copy()

    if cfg.use_clahe:
        lab = cv2.cvtColor(work, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=cfg.clahe_clip_limit, tileGridSize=cfg.clahe_tile_grid)
        l_clahe = clahe.apply(l_chan)
        work = cv2.cvtColor(cv2.merge((l_clahe, a_chan, b_chan)), cv2.COLOR_LAB2BGR)

    if cfg.use_gamma:
        work = apply_gamma(work, cfg.gamma)

    if cfg.use_bilateral:
        work = cv2.bilateralFilter(
            work,
            d=cfg.bilateral_d,
            sigmaColor=cfg.bilateral_sigma_color,
            sigmaSpace=cfg.bilateral_sigma_space,
        )

    gray_after = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    return work, gray_before, gray_after
