"""Незалежна перевірка гомографії H за вручну розміченими контрольними точками."""
import json
import os
from typing import Optional

import cv2
import numpy as np


def independent_reprojection_error(control_points_path: str, H) -> Optional[float]:
    """Проєктує контрольні точки Landsat через H і рахує середню похибку до точок Bing (px)."""
    if H is None or not os.path.exists(control_points_path):
        return None

    with open(control_points_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    pairs = data.get("pairs", [])
    if not pairs:
        return None

    src = np.float32([p["landsat"] for p in pairs]).reshape(-1, 1, 2)
    dst = np.float32([p["bing"] for p in pairs]).reshape(-1, 1, 2)
    proj = cv2.perspectiveTransform(src, H)
    err = np.linalg.norm(dst.reshape(-1, 2) - proj.reshape(-1, 2), axis=1)
    return float(err.mean())
