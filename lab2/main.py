"""Підрахунок будівель головного кампусу КПІ за знімком Bing Maps.

Лабораторна робота №2, рівень складності ІІ, варіант 2.2.

Приклади запуску:
    python main.py
    python main.py --image data/kpi_campus.png --out-dir output --save-stages
    python main.py --color-mode gray --method canny
    python main.py --validate data/annotations.json
    python main.py --sweep
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2

from src.config import PipelineConfig
from src.counter import (BuildingCounter, export_csv, export_json,
                         load_annotations, validate)
from src.visualization import draw_detections, save, stage_montage

STAGE_TITLES = {
    "original": "1. Вихідний знімок Bing Maps",
    "color": "2. Корекція кольору + CLAHE",
    "filtered": "3. Медіанна фільтрація",
    "texture": "4. Карта текстури (лапласіан)",
    "raw_mask": "5. Порогова маска дахів",
    "mask": "6. Морфологічна чистка маски",
}
STAGE_ORDER = ["original", "color", "filtered", "texture", "raw_mask", "mask"]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Підрахунок будівель на аерофотознімку (OpenCV, ЛР №2 вар. 2.2)")
    p.add_argument("--image", default="data/kpi_campus.png", help="вхідний растровий знімок")
    p.add_argument("--out-dir", default="output", help="каталог для результатів")
    p.add_argument("--color-mode", default="none", choices=["none", "gray", "sepia", "negative"],
                   help="корекція кольору (етап 3.1)")
    p.add_argument("--method", default="contour", choices=["contour", "canny", "gabor"],
                   help="спосіб векторизації (етап 3.2)")
    p.add_argument("--value-min", type=int, default=None, help="поріг яскравості даху (V)")
    p.add_argument("--exg-max", type=int, default=None, help="поріг індексу зелені 2G-R-B")
    p.add_argument("--min-area", type=float, default=None, help="мінімальна площа корпусу, px²")
    p.add_argument("--max-area", type=float, default=None, help="максимальна площа корпусу, px²")
    p.add_argument("--no-clahe", action="store_true", help="вимкнути локальне вирівнювання")
    p.add_argument("--save-stages", action="store_true", help="зберегти монтаж етапів обробки")
    p.add_argument("--validate", default=None, help="JSON ручної розмітки для валідації")
    p.add_argument("--sweep", action="store_true", help="R&D: перебір комбінацій етапів")
    p.add_argument("--no-numbers", action="store_true", help="не нумерувати знайдені корпуси")
    p.add_argument("--quiet", action="store_true")
    return p


def config_from_args(args: argparse.Namespace) -> PipelineConfig:
    cfg = PipelineConfig()
    # значення за замовчуванням беруться з PipelineConfig (єдине джерело істини)
    cfg.color_mode = args.color_mode
    cfg.vector_method = args.method
    if args.exg_max is not None:
        cfg.exg_max = args.exg_max
    if args.value_min is not None:
        cfg.value_min = args.value_min
    if args.min_area is not None:
        cfg.min_area = args.min_area
    if args.max_area is not None:
        cfg.max_area = args.max_area
    cfg.use_clahe = not args.no_clahe
    return cfg


def sweep(image_path: str, out_dir: Path, base: PipelineConfig) -> list[dict]:
    """R&D-перебір: як комбінація етапів впливає на кількість знайдених корпусів."""
    img = cv2.imread(image_path)
    rows = []
    combos = []
    for color_mode in ("none", "gray", "sepia", "negative"):
        for method in ("contour", "canny", "gabor"):
            combos.append((color_mode, method, base.value_min, base.exg_max))
    for value_min, exg_max in ((80, 45), (88, 55), (96, 45), (96, 65)):
        combos.append(("none", "contour", value_min, exg_max))

    for color_mode, method, value_min, exg_max in combos:
        cfg = PipelineConfig.from_dict(base.to_dict())
        cfg.color_mode, cfg.vector_method = color_mode, method
        cfg.value_min, cfg.exg_max = value_min, exg_max
        t0 = time.perf_counter()
        result = BuildingCounter(cfg).process(img)
        elapsed = time.perf_counter() - t0
        rows.append({
            "color_mode": color_mode, "method": method,
            "value_min": value_min, "exg_max": exg_max,
            "count": result.count, "time_s": round(elapsed, 2),
        })
        print(f"{color_mode:9s} {method:8s} v>{value_min:3d} exg<{exg_max:3d} -> "
              f"{result.count:3d} об'єктів  ({elapsed:.2f} c)")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "sweep.csv", "w", encoding="utf-8") as fh:
        fh.write("color_mode,method,value_min,exg_max,count,time_s\n")
        for r in rows:
            fh.write(f"{r['color_mode']},{r['method']},{r['value_min']},"
                     f"{r['exg_max']},{r['count']},{r['time_s']}\n")
    return rows


def main() -> int:
    # консоль Windows за замовчуванням cp1252 — примусово UTF-8 для кирилиці
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

    args = build_parser().parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    image = cv2.imread(args.image)
    if image is None:
        print(f"Помилка: не вдалось відкрити зображення {args.image}")
        return 2

    cfg = config_from_args(args)
    if args.sweep:
        sweep(args.image, out_dir, cfg)
        return 0

    t0 = time.perf_counter()
    result = BuildingCounter(cfg).process(image)
    elapsed = time.perf_counter() - t0

    overlay = draw_detections(result.image, result.detections, numbers=not args.no_numbers)
    save(out_dir / "detected_buildings.png", overlay)
    export_json(result, out_dir / "buildings.json")
    export_csv(result, out_dir / "buildings.csv")
    if args.save_stages:
        save(out_dir / "stages.png",
             stage_montage(result.stages, STAGE_TITLES, STAGE_ORDER))

    info = {
        "image": args.image,
        "image_size": list(image.shape[1::-1]),
        "method": cfg.vector_method,
        "color_mode": cfg.color_mode,
        "count": result.count,
        "time_s": round(elapsed, 3),
        "config": cfg.to_dict(),
        "detections": [
            {"id": i + 1, "bbox": list(map(int, d.bbox)), "area_px": round(d.area, 1),
             "solidity": round(d.solidity, 3), "extent": round(d.extent, 3),
             "centroid": [round(d.centroid[0], 1), round(d.centroid[1], 1)]}
            for i, d in enumerate(result.detections)
        ],
    }

    if args.validate:
        annotations = load_annotations(args.validate)
        metrics = validate(result.detections, annotations)
        info["validation"] = metrics
        print("\nВалідація за ручною розміткою:")
        print(f"  еталон: {metrics['reference']}, знайдено: {metrics['detected']}")
        print(f"  TP={metrics['tp']}  FP={metrics['fp']}  FN={metrics['fn']}")
        print(f"  precision={metrics['precision']:.3f}  recall={metrics['recall']:.3f}  "
              f"F1={metrics['f1']:.3f}  IoU={metrics['mean_iou']:.2f}")

    with open(out_dir / "result.json", "w", encoding="utf-8") as fh:
        json.dump(info, fh, ensure_ascii=False, indent=2)

    if not args.quiet:
        print(f"Зображення: {args.image} ({image.shape[1]}x{image.shape[0]})")
        print(f"Метод векторизації: {cfg.vector_method}, корекція кольору: {cfg.color_mode}")
        print(f"Знайдено будівель: {result.count}  (час обробки {elapsed:.2f} c)")
        print(f"Результати: {out_dir/'detected_buildings.png'}, {out_dir/'buildings.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
