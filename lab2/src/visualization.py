"""Візуалізація результатів: розмітка контурів, монтаж етапів обробки."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import cv2
import numpy as np

from .vectorization import Detection


def draw_detections(bgr: np.ndarray, detections: Sequence[Detection],
                    color: tuple = (60, 220, 60), thickness: int = 2,
                    numbers: bool = True, fill_alpha: float = 0.0) -> np.ndarray:
    """Малює полігони корпусів; нестандартна форма зберігається як є."""
    vis = bgr.copy()
    if fill_alpha > 0:
        overlay = vis.copy()
        for det in detections:
            cv2.drawContours(overlay, [det.polygon.reshape(-1, 1, 2)], -1, color, -1)
        vis = cv2.addWeighted(overlay, fill_alpha, vis, 1 - fill_alpha, 0)

    for i, det in enumerate(detections, start=1):
        cv2.drawContours(vis, [det.polygon.reshape(-1, 1, 2)], -1, color, thickness)
        for hole in det.holes:
            cv2.drawContours(vis, [hole], -1, color, 1)
        if numbers:
            cx, cy = int(det.centroid[0]), int(det.centroid[1])
            cv2.putText(vis, str(i), (cx - 6, cy + 4), cv2.FONT_HERSHEY_SIMPLEX,
                        0.42, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(vis, str(i), (cx - 6, cy + 4), cv2.FONT_HERSHEY_SIMPLEX,
                        0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return vis


def draw_annotations(bgr: np.ndarray, data: dict, color: tuple = (40, 200, 40),
                     hole_color: tuple = (255, 190, 40), thickness: int = 2) -> np.ndarray:
    """Малює еталонну ручну розмітку (полігони JSON) на знімку."""
    vis = bgr.copy()
    for entry in data.get("buildings", []):
        pts = np.array(entry.get("points", []), dtype=np.int32)
        if len(pts) >= 3:
            cv2.polylines(vis, [pts], True, color, thickness, cv2.LINE_AA)
            centre = pts.mean(axis=0)
            cv2.putText(vis, str(entry.get("id", "")), (int(centre[0]) - 6, int(centre[1]) + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(vis, str(entry.get("id", "")), (int(centre[0]) - 6, int(centre[1]) + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        for hole in entry.get("holes", []):
            hp = np.array(hole, dtype=np.int32)
            if len(hp) >= 3:
                cv2.polylines(vis, [hp], True, hole_color, 1, cv2.LINE_AA)
    return vis


def caption(tile: np.ndarray, text: str) -> np.ndarray:
    """Підпис над зображенням у монтажі етапів."""
    h, w = tile.shape[:2]
    bar = np.full((26, w, 3), 32, np.uint8)
    cv2.putText(bar, text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (230, 230, 230), 1, cv2.LINE_AA)
    return np.vstack([bar, tile])


def to_bgr3(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img


def stage_montage(stages: Dict[str, np.ndarray], titles: Dict[str, str],
                  order: Sequence[str], cols: int = 3, tile_size: tuple = (420, 274)) -> np.ndarray:
    """Монтаж етапів обробки в один файл для звіту."""
    tiles = []
    for key in order:
        img = to_bgr3(stages[key])
        tile = cv2.resize(img, tile_size, interpolation=cv2.INTER_AREA)
        tiles.append(caption(tile, titles.get(key, key)))
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 32))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    return np.vstack(rows)


def save(path: str | Path, image: np.ndarray) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), image)
