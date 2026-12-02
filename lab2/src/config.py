"""Параметри конвеєра обробки зображення (ЛР №2, варіант 2.2).

Усі пороги зібрані в одному dataclass-і, щоб їх можна було змінювати
з командного рядка (main.py) або в коді без редагування логіки.
"""
from dataclasses import dataclass, asdict, fields
from typing import Any, Dict


@dataclass
class PipelineConfig:
    # --- 1. Корекція кольору та підготовка (R&D етап 3.1) ---
    color_mode: str = "none"          # none | gray | sepia | negative
    use_clahe: bool = True            # локальне вирівнювання гістограми
    clahe_clip: float = 2.0
    clahe_grid: int = 8
    blur_ksize: int = 5               # медіанний фільтр (непарне число)

    # --- 2. Сегментація (етап 3.2) ---
    vector_method: str = "contour"    # contour | canny | gabor
    value_min: int = 92               # мін. яскравість (V у HSV) для даху
    exg_max: int = 45                 # макс. індекс надлишкової зелені 2G-R-B
    canny_low: int = 30
    canny_high: int = 90
    canny_dilate: int = 1
    gabor_lambda: float = 8.0
    gabor_sigma: float = 4.0
    gabor_threshold: float = 22.0

    # --- 3. Морфологія бінарної маски ---
    open_ksize: int = 3
    close_ksize: int = 5
    close_iterations: int = 1

    # --- 4. Розділення суміжних корпусів (маркерна сегментація) ---
    use_watershed: bool = True
    distance_threshold: float = 7.0   # поріг distance transform для маркерів

    # --- 5. Фільтрація контурів за геометричними та фотометричними ознаками ---
    min_area: float = 300.0
    max_area: float = 18000.0
    min_solidity: float = 0.45        # площа / площа опуклої оболонки
    min_extent: float = 0.30          # площа / площа прямокутника bbox
    min_width: int = 12
    min_height: int = 9
    max_aspect: float = 9.0           # обмеження на витягнуті об'єкти (дороги)
    max_region_chroma: float = 70.0
    min_region_gray: float = 70.0
    max_region_texture: float = 30.0  # std лапласіана: зелень "шумна", дах гладкий
    min_long_edge_ratio: float = 0.30 # частка довгих прямих сторін полігона
    long_edge_px: float = 18.0

    # --- 6. Векторне подання та об'єднання дублікатів ---
    approx_epsilon: float = 3.0       # точність апроксимації полігона, px
    merge_iou: float = 0.60
    merge_containment: float = 0.80

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PipelineConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})
