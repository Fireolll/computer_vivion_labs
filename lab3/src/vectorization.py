"""Етап 5: Векторизація (Suzuki-Abe cv2.findContours) та геометрична фільтрація контурів."""
from typing import Dict, List, Tuple

import cv2
import numpy as np

from .config import PipelineConfig


def vectorize_and_filter(
    morph_mask: np.ndarray, cfg: PipelineConfig
) -> Tuple[List[Dict], int]:
    """
    Виділяє зовнішні контури та відбирає будівлі за фізичною площею,
    мінімальною шириною (minAreaRect), Solidity, Extent, Compactness та Aspect Ratio.
    """
    contours, _ = cv2.findContours(morph_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    raw_count = len(contours)
    buildings: List[Dict] = []

    min_area = cfg.min_area_px
    max_area = cfg.max_area_px
    min_width = cfg.min_width_px

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if not (min_area <= area <= max_area):
            continue

        perimeter = cv2.arcLength(cnt, True)
        if perimeter < 1e-5:
            continue

        # Мінімальна ширина орієнтованого прямокутника відсіює тонкі дороги та колії
        (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
        short_side = min(rw, rh)
        if short_side < min_width:
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        rect_area = float(w * h)
        extent = area / rect_area if rect_area > 0 else 0.0

        hull = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull)
        solidity = area / hull_area if hull_area > 0 else 0.0

        aspect_ratio = max(w / float(h), h / float(w)) if min(w, h) > 0 else 999.0
        compactness = (4.0 * np.pi * area) / (perimeter ** 2)

        if (
            solidity >= cfg.min_solidity
            and extent >= cfg.min_extent
            and compactness >= cfg.min_compactness
            and aspect_ratio <= cfg.max_aspect_ratio
        ):
            buildings.append({
                "contour": cnt,
                "bbox": (x, y, w, h),
                "area": area,
                "perimeter": perimeter,
                "short_side": short_side,
                "solidity": solidity,
                "extent": extent,
                "compactness": compactness,
            })

    buildings.sort(key=lambda item: (item["bbox"][1] // 60, item["bbox"][0]))
    return buildings, raw_count
