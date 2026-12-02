"""Етапи 3–4: Колірна та порогова сегментація будівель, морфологія та Watershed."""
from typing import Optional

import cv2
import numpy as np

from .config import PipelineConfig


def segment_buildings(
    filtered_bgr: np.ndarray, gray_after: np.ndarray, cfg: PipelineConfig
) -> np.ndarray:
    """Комбінує HSV-маску пригнічення рослинності з Otsu та Adaptive Threshold."""
    masks = []
    if cfg.use_otsu:
        _, otsu_mask = cv2.threshold(gray_after, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        masks.append(otsu_mask)

    if cfg.use_adaptive:
        adaptive_mask = cv2.adaptiveThreshold(
            gray_after,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            cfg.adaptive_block_size,
            cfg.adaptive_c,
        )
        masks.append(adaptive_mask)

    if not masks:
        _, fallback = cv2.threshold(gray_after, 127, 255, cv2.THRESH_BINARY)
        combined = fallback
    elif len(masks) == 1:
        combined = masks[0]
    else:
        combined = cv2.bitwise_or(masks[0], masks[1])

    if cfg.use_hsv_mask:
        hsv = cv2.cvtColor(filtered_bgr, cv2.COLOR_BGR2HSV)
        lower_veg = np.array([cfg.veg_hue_min, cfg.veg_sat_min, cfg.veg_val_min])
        upper_veg = np.array([cfg.veg_hue_max, 255, 255])
        veg_mask = cv2.inRange(hsv, lower_veg, upper_veg)
        non_veg_mask = cv2.bitwise_not(veg_mask)
        combined = cv2.bitwise_and(combined, non_veg_mask)

    return combined


def morphological_refinement(mask: np.ndarray, cfg: PipelineConfig) -> np.ndarray:
    """Opening усуває дрібний шум (авто, тіні), Closing об'єднує фрагменти дахів."""
    k_open = cv2.getStructuringElement(cv2.MORPH_RECT, cfg.open_kernel_size)
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, cfg.close_kernel_size)

    opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open, iterations=cfg.open_iterations)
    return cv2.morphologyEx(opened, cv2.MORPH_CLOSE, k_close, iterations=cfg.close_iterations)


def split_touching_watershed(
    morph_mask: np.ndarray, bgr: np.ndarray, cfg: PipelineConfig
) -> Optional[np.ndarray]:
    """Розділяє злиплі сусідні корпуси методом Watershed за мапою відстаней."""
    if not cfg.use_watershed or np.count_nonzero(morph_mask) == 0:
        return None

    dist = cv2.distanceTransform(morph_mask, cv2.DIST_L2, 5)
    max_dist = float(dist.max())
    if max_dist <= 0:
        return None

    _, sure_fg = cv2.threshold(dist, cfg.watershed_dist_ratio * max_dist, 255, cv2.THRESH_BINARY)
    sure_fg = sure_fg.astype(np.uint8)
    sure_bg = cv2.dilate(morph_mask, np.ones((3, 3), np.uint8), iterations=2)
    unknown = cv2.subtract(sure_bg, sure_fg)

    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0

    markers = cv2.watershed(bgr.copy(), markers)
    # Очищуємо межі вододілу (-1) на бінарній масці
    separated = morph_mask.copy()
    separated[markers == -1] = 0
    return separated
