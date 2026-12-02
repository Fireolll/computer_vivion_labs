"""Ядро конвеєра: оркестрація етапів обробки, валідація, абляція та Grid Search."""
import json
import os
from dataclasses import replace
from typing import Dict, List, Tuple

import numpy as np

from .config import PipelineConfig
from .evaluate import evaluate_detections, load_reference, run_ablation_study, run_grid_search
from .preprocess import enhance_and_filter, load_image
from .segmentation import morphological_refinement, segment_buildings, split_touching_watershed
from .vectorization import vectorize_and_filter
from .visualization import draw_detections, save_outputs_and_panel


class BuildingCounterPipeline:
    """Модульний ООП-конвеєр підрахунку будівель (архітектурна спадкоємність від ЛР № 1)."""

    def __init__(self, config: PipelineConfig | None = None):
        self.config = config or PipelineConfig()

    def run_baseline_lr1(self, bgr: np.ndarray) -> Tuple[List[Dict], int]:
        """Справедлива базова лінія: без фільтрації/CLAHE/HSV, але з тим самим геом. фільтром."""
        base_cfg = replace(
            self.config,
            use_clahe=False,
            use_gamma=False,
            use_bilateral=False,
            use_hsv_mask=False,
            use_otsu=False,
            use_adaptive=False,
            use_watershed=False,
        )
        filtered_bgr, _, gray_after = enhance_and_filter(bgr, base_cfg)
        seg_mask = segment_buildings(filtered_bgr, gray_after, base_cfg)
        return vectorize_and_filter(seg_mask, base_cfg)

    def run(self, run_ablation: bool = False, run_sweep: bool = False) -> Dict:
        raw_bgr = load_image(self.config.image_path)
        filtered_bgr, gray_before, gray_after = enhance_and_filter(raw_bgr, self.config)
        seg_mask = segment_buildings(filtered_bgr, gray_after, self.config)
        morph_mask = morphological_refinement(seg_mask, self.config)
        ws_mask = split_touching_watershed(morph_mask, raw_bgr, self.config)
        final_mask = ws_mask if ws_mask is not None else morph_mask

        buildings, raw_contours_count = vectorize_and_filter(final_mask, self.config)
        annotated_bgr = draw_detections(raw_bgr, buildings)

        panel_path = save_outputs_and_panel(
            self.config.output_dir,
            raw_bgr, gray_before, gray_after, filtered_bgr,
            seg_mask, final_mask, annotated_bgr, buildings,
        )

        # Верифікація проти ручного еталону
        ref_bboxes = load_reference(self.config.ref_path) if os.path.exists(self.config.ref_path) else []
        metrics = evaluate_detections(buildings, ref_bboxes) if ref_bboxes else {}

        base_buildings, base_raw = self.run_baseline_lr1(raw_bgr)
        base_metrics = evaluate_detections(base_buildings, ref_bboxes) if ref_bboxes else {}

        report_payload = {
            "image": self.config.image_path,
            "resolution": [raw_bgr.shape[1], raw_bgr.shape[0]],
            "meters_per_pixel": self.config.meters_per_pixel,
            "raw_contours": raw_contours_count,
            "detected_buildings": len(buildings),
            "metrics_lr3": metrics,
            "baseline_lr1_raw_contours": base_raw,
            "metrics_baseline_lr1": base_metrics,
        }

        if run_ablation and ref_bboxes:
            ablation = run_ablation_study(raw_bgr, self.config, ref_bboxes)
            report_payload["ablation"] = ablation

        if run_sweep and ref_bboxes:
            _, best_m, top_hist = run_grid_search(raw_bgr, self.config, ref_bboxes)
            report_payload["grid_search_best"] = best_m
            report_payload["grid_search_top10"] = top_hist

        os.makedirs(self.config.output_dir, exist_ok=True)
        metrics_path = os.path.join(self.config.output_dir, "metrics.json")
        with open(metrics_path, "w", encoding="utf-8") as mf:
            json.dump(report_payload, mf, ensure_ascii=False, indent=2)

        print("=" * 70)
        print("ВЕРИФІКАЦІЯ ТА МЕТРИКИ КОНВЕЄРА (ЛР №3)")
        print("=" * 70)
        print(f"Зображення             : {self.config.image_path} ({raw_bgr.shape[1]}x{raw_bgr.shape[0]} px)")
        print(f"Масштаб                : {self.config.meters_per_pixel:.2f} м/px")
        print(f"Виявлено будівель      : {len(buildings)} (сирих контурів: {raw_contours_count})")
        if metrics:
            print(
                f"Метрики ЛР №3 (еталон={metrics['reference_count']}): "
                f"TP={metrics['tp']}, FP={metrics['fp']}, FN={metrics['fn']} | "
                f"P={metrics['precision']:.3f}, R={metrics['recall']:.3f}, F1={metrics['f1']:.3f}"
            )
        if base_metrics:
            print(
                f"Справедлива база ЛР №1 : виявлено={base_metrics['detected_count']} | "
                f"TP={base_metrics['tp']}, FP={base_metrics['fp']}, FN={base_metrics['fn']} | "
                f"P={base_metrics['precision']:.3f}, R={base_metrics['recall']:.3f}, F1={base_metrics['f1']:.3f}"
            )
        print(f"Метрики збережено у    : {metrics_path}")
        print(f"Панель збережена у     : {panel_path}")
        print("=" * 70)
        return report_payload
