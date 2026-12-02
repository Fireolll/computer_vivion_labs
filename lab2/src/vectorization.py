"""Векторизація: побудова контурів, апроксимація полігонів, фільтрація.

Ключова особливість предметної області: корпуси КПІ мають нестандартну
форму (П-, U-, O-подібні, з внутрішніми дворами). Тому замість
обмежувальних прямокутників використовується зовнішній контур
(RETR_CCOMP: зовнішня межа + внутрішні отвори-двори), який далі
апроксимується довільним полігоном (approxPolyDP).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Sequence, Tuple

import cv2
import numpy as np

from .config import PipelineConfig


@dataclass
class Detection:
    """Один знайдений об'єкт (корпус) у векторному поданні."""
    polygon: np.ndarray                  # (N, 2) вершини зовнішнього контуру
    bbox: tuple                          # (x, y, w, h)
    area: float
    solidity: float
    extent: float
    centroid: tuple                      # (cx, cy)
    holes: List[np.ndarray] = field(default_factory=list)   # двори / отвори
    mean_gray: float = 0.0
    mean_chroma: float = 0.0
    texture: float = 0.0
    long_edge_ratio: float = 0.0
    reject_reason: str = ""

    @property
    def aspect(self) -> float:
        _, _, w, h = self.bbox
        return max(w / max(h, 1), h / max(w, 1))


def bbox_iou(a: tuple, b: tuple) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter == 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / union if union else 0.0


def containment(a: tuple, b: tuple) -> float:
    """Частка меншого прямокутника, що накривається більшим."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    smaller = min(aw * ah, bw * bh)
    return inter / smaller if smaller else 0.0


def long_edge_ratio(polygon: np.ndarray, min_edge: float) -> float:
    """Частка периметра, що припадає на довгі прямі сторони.

    Корпуси мають довгі рівні фасади, а ділянки ґрунту/газони — короткі
    ламані межі. Ознака відсіює "непрямокутний" фон.
    """
    if len(polygon) < 2:
        return 0.0
    nxt = np.roll(polygon, -1, axis=0)
    lengths = np.linalg.norm(nxt - polygon, axis=1)
    perimeter = float(lengths.sum())
    if perimeter <= 0:
        return 0.0
    return float(lengths[lengths >= min_edge].sum() / perimeter)


def _region_detection(labels: np.ndarray, label: int, bbox: Tuple[int, int, int, int],
                      maps: dict, cfg: PipelineConfig) -> Detection | None:
    """Обчислює векторне подання та ознаки однієї області."""
    x, y, w, h = bbox
    pad = 2
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1 = min(labels.shape[1], x + w + pad)
    y1 = min(labels.shape[0], y + h + pad)

    sub = (labels[y0:y1, x0:x1] == label).astype(np.uint8)
    if sub.sum() == 0:
        return None
    contours, hierarchy = cv2.findContours(sub, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not contours or hierarchy is None:
        return None
    hierarchy = hierarchy[0]

    best = None
    for idx, contour in enumerate(contours):
        if hierarchy[idx][3] != -1:
            continue
        if best is None or cv2.contourArea(contour) > cv2.contourArea(contours[best]):
            best = idx
    if best is None:
        return None

    contour = contours[best].copy()
    contour[:, 0, 0] += x0
    contour[:, 0, 1] += y0
    area = float(cv2.contourArea(contour))
    if area < 10:
        return None

    holes = []
    child = hierarchy[best][2]
    while child != -1:
        if cv2.contourArea(contours[child]) > 40:
            hole = contours[child].copy()
            hole[:, 0, 0] += x0
            hole[:, 0, 1] += y0
            holes.append(hole)
        child = hierarchy[child][0]

    bx, by, bw, bh = cv2.boundingRect(contour)
    hull_area = float(cv2.contourArea(cv2.convexHull(contour)))
    solidity = area / hull_area if hull_area > 0 else 0.0
    extent = area / float(bw * bh) if bw * bh > 0 else 0.0

    approx = cv2.approxPolyDP(contour, cfg.approx_epsilon, True).reshape(-1, 2)
    region = sub.astype(bool)
    gray_c = maps["gray"][y0:y1, x0:x1]
    chroma_c = maps["chroma"][y0:y1, x0:x1]
    texture_c = maps["texture"][y0:y1, x0:x1]

    return Detection(
        polygon=approx,
        bbox=(bx, by, bw, bh),
        area=area,
        solidity=solidity,
        extent=extent,
        centroid=(bx + bw / 2.0, by + bh / 2.0),
        holes=holes,
        mean_gray=float(gray_c[region].mean()) if region.any() else 0.0,
        mean_chroma=float(chroma_c[region].mean()) if region.any() else 0.0,
        texture=float(texture_c[region].std()) if region.any() else 0.0,
        long_edge_ratio=long_edge_ratio(approx.astype(np.float32), cfg.long_edge_px),
    )


def extract_detections(labels: np.ndarray, regions: Sequence[Tuple[int, tuple]],
                       maps: dict, cfg: PipelineConfig) -> List[Detection]:
    """Векторизує кожну область сегментації у полігон з ознаками."""
    detections = []
    for label, bbox in regions:
        det = _region_detection(labels, label, bbox, maps, cfg)
        if det is not None:
            detections.append(det)
    return detections


def filter_detections(detections: List[Detection], cfg: PipelineConfig) -> List[Detection]:
    """Відсіювання не-будівель за геометричними та фотометричними ознаками."""
    accepted = []
    for det in detections:
        reason = ""
        if det.area < cfg.min_area:
            reason = "area<min"
        elif det.area > cfg.max_area:
            reason = "area>max"
        elif det.solidity < cfg.min_solidity:
            reason = "solidity"
        elif det.extent < cfg.min_extent:
            reason = "extent"
        elif det.bbox[2] < cfg.min_width or det.bbox[3] < cfg.min_height:
            reason = "size"
        elif det.aspect > cfg.max_aspect:
            reason = "aspect"
        elif det.mean_chroma > cfg.max_region_chroma:
            reason = "chroma"
        elif det.mean_gray < cfg.min_region_gray:
            reason = "dark"
        elif det.texture > cfg.max_region_texture:
            reason = "texture"
        elif det.long_edge_ratio < cfg.min_long_edge_ratio:
            reason = "geometry"
        det.reject_reason = reason
        if not reason:
            accepted.append(det)
    return accepted


def merge_detections(detections: List[Detection], cfg: PipelineConfig) -> List[Detection]:
    """Об'єднання фрагментів одного корпусу (перетин або вкладеність bbox)."""
    ordered = sorted(detections, key=lambda d: d.area, reverse=True)
    kept: List[Detection] = []
    for det in ordered:
        duplicate = False
        for other in kept:
            if (bbox_iou(det.bbox, other.bbox) >= cfg.merge_iou
                    or containment(det.bbox, other.bbox) >= cfg.merge_containment):
                duplicate = True
                break
        if duplicate:
            det.reject_reason = "duplicate"
        else:
            kept.append(det)
    return kept


def vectorize(labels: np.ndarray, regions: Sequence[Tuple[int, tuple]],
              maps: dict, cfg: PipelineConfig):
    """Повний ланцюг векторизації. Повертає (прийняті, відсіяні) об'єкти."""
    candidates = extract_detections(labels, regions, maps, cfg)
    accepted = filter_detections(candidates, cfg)
    kept = merge_detections(accepted, cfg)
    kept.sort(key=lambda d: (d.centroid[1], d.centroid[0]))
    rejected = [d for d in candidates if d.reject_reason]
    return kept, rejected
