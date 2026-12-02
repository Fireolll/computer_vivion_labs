"""Модуль верифікації: IoU-зіставлення з еталоном, Precision/Recall/F1, абляція та Grid Search."""
import json
import os
from dataclasses import replace
from typing import Dict, List, Tuple

import cv2
import numpy as np

from .config import PipelineConfig
from .preprocess import enhance_and_filter
from .segmentation import morphological_refinement, segment_buildings, split_touching_watershed
from .vectorization import vectorize_and_filter


def bbox_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    """Обчислює Intersection over Union (IoU) для двох рамок (x, y, w, h)."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def load_reference(ref_path: str) -> List[Tuple[int, int, int, int]]:
    """Завантажує еталонні координати будівель із JSON-файлу."""
    if not os.path.exists(ref_path):
        raise FileNotFoundError(f"Файл еталону не знайдено: {ref_path}")
    with open(ref_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [tuple(b["bbox"]) for b in data.get("buildings", [])]


def evaluate_detections(
    detections: List[Dict],
    ref_bboxes: List[Tuple[int, int, int, int]],
    iou_threshold: float = 0.25,
) -> Dict:
    """Зіставляє знайдені будівлі з еталоном та обчислює TP, FP, FN, Precision, Recall, F1."""
    matched_ref = set()
    ious: List[float] = []
    tp = 0

    for det in detections:
        db = det["bbox"]
        cx, cy = db[0] + db[2] / 2.0, db[1] + db[3] / 2.0
        best_idx = -1
        best_iou = 0.0

        for idx, rb in enumerate(ref_bboxes):
            if idx in matched_ref:
                continue
            iou = bbox_iou(db, rb)
            inside_ref = (rb[0] <= cx <= rb[0] + rb[2]) and (rb[1] <= cy <= rb[1] + rb[3])
            if (iou >= iou_threshold or inside_ref) and iou >= best_iou:
                best_iou = iou
                best_idx = idx

        if best_idx >= 0:
            matched_ref.add(best_idx)
            ious.append(best_iou)
            tp += 1

    fp = len(detections) - tp
    fn = len(ref_bboxes) - tp
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "reference_count": len(ref_bboxes),
        "detected_count": len(detections),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "mean_iou": round(float(np.mean(ious)) if ious else 0.0, 4),
    }


def _run_config_metrics(
    raw_bgr: np.ndarray, cfg: PipelineConfig, ref_bboxes: List[Tuple[int, int, int, int]]
) -> Dict:
    filtered_bgr, _, gray_after = enhance_and_filter(raw_bgr, cfg)
    seg_mask = segment_buildings(filtered_bgr, gray_after, cfg)
    morph_mask = morphological_refinement(seg_mask, cfg)
    ws_mask = split_touching_watershed(morph_mask, raw_bgr, cfg)
    final_mask = ws_mask if ws_mask is not None else morph_mask
    buildings, raw_cnt = vectorize_and_filter(final_mask, cfg)
    metrics = evaluate_detections(buildings, ref_bboxes)
    metrics["raw_contours"] = raw_cnt
    return metrics


def run_ablation_study(
    raw_bgr: np.ndarray, base_cfg: PipelineConfig, ref_bboxes: List[Tuple[int, int, int, int]]
) -> List[Dict]:
    """Абляційне дослідження: почергове вимкнення кожного етапу + справедлива база ЛР1."""
    variants = [
        ("Повний конвеєр (ЛР №3)", base_cfg),
        ("Без CLAHE", replace(base_cfg, use_clahe=False)),
        ("Без гамма-корекції", replace(base_cfg, use_gamma=False)),
        ("Без Bilateral Filter", replace(base_cfg, use_bilateral=False)),
        ("Без HSV-маски рослинності", replace(base_cfg, use_hsv_mask=False)),
        ("Без Adaptive Threshold", replace(base_cfg, use_adaptive=False)),
        ("Без Otsu Threshold", replace(base_cfg, use_otsu=False)),
        ("Без Watershed", replace(base_cfg, use_watershed=False)),
        (
            "База (ЛР №1: без фільтрації, той самий геом. фільтр)",
            replace(
                base_cfg,
                use_clahe=False,
                use_gamma=False,
                use_bilateral=False,
                use_hsv_mask=False,
                use_otsu=False,
                use_adaptive=False,
                use_watershed=False,
            ),
        ),
    ]

    results = []
    for name, cfg in variants:
        m = _run_config_metrics(raw_bgr, cfg, ref_bboxes)
        m["variant"] = name
        results.append(m)
    return results


def run_grid_search(
    raw_bgr: np.ndarray, base_cfg: PipelineConfig, ref_bboxes: List[Tuple[int, int, int, int]]
) -> Tuple[PipelineConfig, Dict, List[Dict]]:
    """Підбір гіперпараметрів за критерієм максимізації F1."""
    best_f1 = -1.0
    best_cfg = base_cfg
    best_metrics: Dict = {}
    history: List[Dict] = []

    for clip in [1.5, 2.5, 3.5]:
        for sat_min in [40, 52, 65]:
            for adap_c in [-5, -7, -10]:
                for min_m2 in [180.0, 220.0, 280.0]:
                    cand = replace(
                        base_cfg,
                        clahe_clip_limit=clip,
                        veg_sat_min=sat_min,
                        adaptive_c=adap_c,
                        min_area_m2=min_m2,
                    )
                    m = _run_config_metrics(raw_bgr, cand, ref_bboxes)
                    row = {
                        "clahe_clip_limit": clip,
                        "veg_sat_min": sat_min,
                        "adaptive_c": adap_c,
                        "min_area_m2": min_m2,
                        "detected": m["detected_count"],
                        "f1": m["f1"],
                        "precision": m["precision"],
                        "recall": m["recall"],
                    }
                    history.append(row)
                    if m["f1"] > best_f1:
                        best_f1 = m["f1"]
                        best_cfg = cand
                        best_metrics = m

    history.sort(key=lambda r: r["f1"], reverse=True)
    return best_cfg, best_metrics, history[:10]
