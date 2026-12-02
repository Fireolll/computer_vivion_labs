"""Ядро програми: підрахунок корпусів та валідація за ручною розміткою."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

from .config import PipelineConfig
from .preprocess import preprocess
from .segmentation import build_mask, split_regions
from .vectorization import Detection, bbox_iou, vectorize


@dataclass
class Result:
    """Результат обробки одного зображення."""
    image: np.ndarray
    stages: Dict[str, np.ndarray]
    detections: List[Detection] = field(default_factory=list)
    rejected: List[Detection] = field(default_factory=list)

    @property
    def count(self) -> int:
        return len(self.detections)


class BuildingCounter:
    """Конвеєр: підготовка -> сегментація -> векторизація -> підрахунок."""

    def __init__(self, cfg: Optional[PipelineConfig] = None):
        self.cfg = cfg or PipelineConfig()

    def process(self, bgr: np.ndarray) -> Result:
        cfg = self.cfg
        filtered, maps = preprocess(bgr, cfg)
        mask, raw_mask = build_mask(maps, cfg)
        labels, regions = split_regions(mask, bgr, cfg)
        all_dets, rejected = vectorize(labels, regions, maps, cfg)

        stages = {
            "original": bgr,
            "color": maps["corrected"],
            "filtered": filtered,
            "texture": cv2.applyColorMap(
                cv2.normalize(maps["texture"], None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8),
                cv2.COLORMAP_TURBO),
            "raw_mask": raw_mask,
            "mask": mask,
        }
        return Result(image=bgr, stages=stages, detections=all_dets, rejected=rejected)


def load_annotations(path: str | Path) -> Dict:
    """Читання файлу ручної розмітки (JSON), створеного annotation_tool.py."""
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _polygon(entry: Dict) -> np.ndarray:
    pts = entry.get("points") or entry.get("polygon") or []
    return np.array(pts, dtype=np.float32).reshape(-1, 2)


def validate(detections: List[Detection], annotations: Dict) -> Dict:
    """Порівняння результату програми з еталонною ручною розміткою.

    Критерій відповідності: центр ваги знайденого контуру лежить усередині
    полігона еталонного корпусу (або IoU обмежувальних рамок > 0.3).
    """
    buildings = [b for b in annotations.get("buildings", []) if b.get("label", "building") == "building"]
    polys = [_polygon(b) for b in buildings]
    used = [False] * len(polys)
    tp, fp, ious = 0, 0, []

    for det in detections:
        cx, cy = det.centroid
        match_idx = -1
        for i, poly in enumerate(polys):
            if used[i] or len(poly) < 3:
                continue
            inside = cv2.pointPolygonTest(poly.astype(np.int32), (float(cx), float(cy)), False) >= 0
            iou = bbox_iou(det.bbox, tuple(cv2.boundingRect(poly.astype(np.int32))))
            if inside or iou >= 0.30:
                match_idx = i
                ious.append(iou)
                break
        if match_idx >= 0:
            used[match_idx] = True
            tp += 1
        else:
            fp += 1

    fn = sum(1 for u in used if not u)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "reference": len(buildings),
        "detected": len(detections),
        "tp": tp, "fp": fp, "fn": fn,
        "precision": precision, "recall": recall, "f1": f1,
        "mean_iou": float(np.mean(ious)) if ious else 0.0,
        "abs_error": len(detections) - len(buildings),
        "rel_error": (len(detections) - len(buildings)) / len(buildings) if buildings else 0.0,
    }


def export_json(result: Result, path: str | Path) -> None:
    """Експорт векторного подання знайдених корпусів."""
    data = {
        "count": result.count,
        "buildings": [
            {
                "id": i + 1,
                "polygon": [[int(x), int(y)] for x, y in det.polygon],
                "bbox": list(map(int, det.bbox)),
                "area_px": round(det.area, 1),
                "solidity": round(det.solidity, 3),
                "extent": round(det.extent, 3),
                "holes": len(det.holes),
            }
            for i, det in enumerate(result.detections)
        ],
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)


def export_csv(result: Result, path: str | Path) -> None:
    """Експорт таблиці вимірювань для подальшого аналізу (pandas/matplotlib)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("id,x,y,w,h,area_px,solidity,extent,aspect,mean_gray,mean_chroma,texture\n")
        for i, det in enumerate(result.detections):
            x, y, w, h = det.bbox
            fh.write(f"{i + 1},{x},{y},{w},{h},{det.area:.1f},{det.solidity:.3f},"
                     f"{det.extent:.3f},{det.aspect:.2f},{det.mean_gray:.1f},"
                     f"{det.mean_chroma:.1f},{det.texture:.1f}\n")
