from dataclasses import dataclass
from typing import Tuple


@dataclass
class PipelineConfig:
    landsat_path: str = "data/landsat.png"
    bing_path: str = "data/bing.png"
    roi_path: str = "data/roi.json"
    control_points_path: str = "data/control_points.json"
    output_dir: str = "output"

    max_width: int = 1600
    detector: str = "SIFT"          # "SIFT" | "ORB"
    nfeatures: int = 6000
    ratio: float = 0.80
    ransac_thr: float = 10.0
    mutual_check: bool = True
    min_match_dist_px: float = 3.0

    # Корекція кольору та просторова фільтрація
    use_white_balance: bool = True
    use_clahe: bool = True
    clahe_clip_limit: float = 2.0
    clahe_tile_grid: Tuple[int, int] = (8, 8)
    use_bing_blur: bool = True
    bing_blur_kernel: Tuple[int, int] = (5, 5)
    bing_blur_sigma: float = 1.5
    use_median: bool = False

    # ---- ЛР № 5: ML-етапи (K-Means сегментація + DBSCAN) ----
    kmeans_k: int = 4
    kmeans_attempts: int = 5
    kmeans_k_sweep: Tuple[int, ...] = (2, 3, 4, 5, 6)
    kmeans_morph_size: int = 5
    kmeans_max_pixels_per_cluster: int = 300
    # eps = factor * max(H, W) знімка Bing (~104 px): DBSCAN запускається на всіх
    # якісних збігах і відсіює просторові викиди ДО фільтрації за маскою.
    dbscan_eps_factor: float = 0.10
    dbscan_min_samples: int = 2
    # Дилатація маски кластера забудови лише для відбору збігів (IoU і
    # візуалізація рахуються по вихідній, недилатованій масці).
    kmeans_mask_dilate_px: int = 15
