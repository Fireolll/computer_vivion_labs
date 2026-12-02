"""Точка входу для запуску модульного конвеєра підрахунку будівель (ЛР № 3)."""
import argparse

from src.config import PipelineConfig
from src.counter import BuildingCounterPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ЛР №3: Підрахунок будівель на супутниковому знімку")
    parser.add_argument("--image", default="data/kpi_bing.png", help="Шлях до вхідного зображення")
    parser.add_argument("--ref", default="data/kpi_reference.json", help="Шлях до JSON-еталону")
    parser.add_argument("--output", default="output", help="Директорія для збереження результатів")
    parser.add_argument("--ablation", action="store_true", help="Запустити абляційне дослідження")
    parser.add_argument("--sweep", action="store_true", help="Запустити Grid Search за F1")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = PipelineConfig(image_path=args.image, ref_path=args.ref, output_dir=args.output)
    pipeline = BuildingCounterPipeline(config=cfg)
    pipeline.run(run_ablation=args.ablation, run_sweep=args.sweep)
