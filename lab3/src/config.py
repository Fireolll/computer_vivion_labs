"""Конфігурація гіперпараметрів R&D-конвеєра обробки зображення (ЛР № 3)."""
from dataclasses import dataclass
from typing import Tuple


@dataclass
class PipelineConfig:
    """Параметри з фізичними одиницями (метри/піксель) та прапорцями абляції."""
    image_path: str = "data/kpi_bing.png"
    ref_path: str = "data/kpi_reference.json"
    output_dir: str = "output"
    meters_per_pixel: float = 0.70  # Масштаб знімка Bing Maps (1250x800 px)

    # Прапорці етапів (для абляційного дослідження)
    use_clahe: bool = True
    use_gamma: bool = True
    use_bilateral: bool = True
    use_hsv_mask: bool = True
    use_otsu: bool = True
    use_adaptive: bool = True
    use_watershed: bool = True

    # 1. Корекція контрасту (CLAHE у просторі LAB) та гамма-корекція
    clahe_clip_limit: float = 1.5
    clahe_tile_grid: Tuple[int, int] = (8, 8)
    gamma: float = 1.05

    # 2. Просторова фільтрація шумів (Bilateral Filter: радіус 4 px -> sigma_space=2.5)
    bilateral_d: int = 9
    bilateral_sigma_color: float = 45.0
    bilateral_sigma_space: float = 2.5

    # 3. Сегментація (пригнічення яскравої рослинності в HSV + Otsu / Adaptive)
    veg_hue_min: int = 35
    veg_hue_max: int = 88
    veg_sat_min: int = 40
    veg_val_min: int = 35
    adaptive_block_size: int = 51
    adaptive_c: int = -5

    # 4. Морфологічна обробка та Watershed
    open_kernel_size: Tuple[int, int] = (5, 5)
    close_kernel_size: Tuple[int, int] = (7, 7)
    open_iterations: int = 2
    close_iterations: int = 1
    watershed_dist_ratio: float = 0.25

    # 5. Геометрична фільтрація у фізичних одиницях (перерахунок у px через meters_per_pixel)
    min_area_m2: float = 280.0
    max_area_m2: float = 15000.0
    min_width_m: float = 6.5       # Відсіює вузькі дороги та трамвайні колії
    min_solidity: float = 0.40
    min_extent: float = 0.28
    min_compactness: float = 0.08
    max_aspect_ratio: float = 5.5

    @property
    def min_area_px(self) -> float:
        return self.min_area_m2 / (self.meters_per_pixel ** 2)

    @property
    def max_area_px(self) -> float:
        return self.max_area_m2 / (self.meters_per_pixel ** 2)

    @property
    def min_width_px(self) -> float:
        return self.min_width_m / self.meters_per_pixel
