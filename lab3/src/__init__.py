"""Модульний пакет для автоматизованого підрахунку будівель (ЛР № 3)."""
from .config import PipelineConfig
from .counter import BuildingCounterPipeline

__all__ = ["PipelineConfig", "BuildingCounterPipeline"]
