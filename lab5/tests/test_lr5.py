"""Модульні тести ML-етапів ЛР № 5 (рівень складності 1)."""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.matching import dbscan_filter_matches
from src.segmentation_ml import segment_landcover_kmeans


def _synthetic_two_zones(h: int = 120, w: int = 120, seed: int = 0):
    """Синтетичне зображення з 2 чіткими зонами: поле (зелене) та забудова."""
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), dtype=np.float32)

    # Ліва половина: зелене поле (низька текстура, високий ExG)
    img[:, : w // 2] = (45, 125, 45)
    # Права половина: сіра забудова (висока текстура, L вище, ExG ~ 0)
    img[:, w // 2:] = (170, 172, 174)

    # Дрібна текстура: сильна на забудові, слабка на полі
    noise = rng.normal(0, 3.0, img.shape)
    noise[:, w // 2:] += rng.normal(0, 26.0, img[:, w // 2:].shape)
    img = np.clip(img + noise, 0, 255).astype(np.uint8)
    return img


def test_kmeans_synthetic_two_zones():
    """K-Means на синтетичному зображенні з 2 зонами: Silhouette > 0.4."""
    img = _synthetic_two_zones()
    seg = segment_landcover_kmeans(img, k=2, attempts=5, morph_size=3)

    assert seg["silhouette"] is not None, "Silhouette Score не обчислено"
    assert seg["silhouette"] > 0.4, f"Silhouette={seg['silhouette']:.3f} <= 0.4"

    # Кластер забудови має накривати праву (текстуровану) половину кадру
    mask = seg["mask"]
    right = mask[:, img.shape[1] // 2 + 5:].mean()
    left = mask[:, : img.shape[1] // 2 - 5].mean()
    assert right > 40, "маска не накриває зону забудови"
    assert right > left, "кластер забудови помилково накриває поле"


def test_dbscan_rejects_spatial_outlier():
    """DBSCAN на 4 згрупованих точках + 1 далекому викиді: викид відсіяно."""
    kp2 = [
        cv2.KeyPoint(100, 100, 1),
        cv2.KeyPoint(106, 103, 1),
        cv2.KeyPoint(98, 96, 1),
        cv2.KeyPoint(103, 102, 1),
        cv2.KeyPoint(600, 420, 1),  # просторовий викид
    ]
    matches = [
        cv2.DMatch(_queryIdx=i, _trainIdx=i, _distance=1.0) for i in range(len(kp2))
    ]

    kept = dbscan_filter_matches(matches, kp2, eps_px=25.0, min_samples=3)
    kept_train = {m.trainIdx for m in kept}

    assert len(kept) == 4, f"очікували 4 збіги, отримали {len(kept)}"
    assert 4 not in kept_train, "просторовий викид не відсіяно"
    assert kept_train == {0, 1, 2, 3}


if __name__ == "__main__":
    test_kmeans_synthetic_two_zones()
    test_dbscan_rejects_spatial_outlier()
    print("[OK] Усі тести ЛР № 5 пройдено")
