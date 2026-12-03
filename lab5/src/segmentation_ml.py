"""ЛР № 5 — K-Means сегментація земного покриву (рівень складності 1).

Кожен піксель описується 5-вимірним стандартизованим вектором ознак:
  * L, a, b                  — канали кольору в просторі CIE LAB;
  * ExG = 2G - R - B         — індекс зелені (ліси й газони vs забудова);
  * texture                  — GaussianBlur(|∇²I|) — локальна щільність деталей
                               (дахи й дороги мають вищу текстуру, ніж поля).

Кластер забудови обирається автоматично: найвищі середні L і текстура
за найнижчого ExG, після чого маска очищується морфологією (Opening + Closing).
"""
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score

FEATURE_NAMES: Tuple[str, ...] = ("L", "a", "b", "ExG", "texture")

# Фіксовані кольори кластерів (BGR) для відображення
_PALETTE_BGR: Tuple[Tuple[int, int, int], ...] = (
    (54, 67, 244),    # червоний
    (99, 30, 233),    # малиновий
    (176, 39, 156),   # фіолетовий
    (12, 41, 208),    # темно-червоний
    (34, 126, 230),   # оранжевий
    (30, 204, 133),   # зелений
    (99, 227, 175),   # світло-зелений
    (54, 235, 180),   # жовто-зелений
    (178, 161, 209),  # світло-рожевий
)


def _local_texture(img_bgr: np.ndarray) -> np.ndarray:
    """Локальна текстура: GaussianBlur від модуля лапласіана |∇²I|."""
    if img_bgr.ndim == 3:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    else:
        gray = img_bgr.astype(np.float32)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
    return cv2.GaussianBlur(lap, (0, 0), 1.5)


def extract_pixel_features(img_bgr: np.ndarray) -> Dict[str, np.ndarray]:
    """Формує 5-вимірні стандартизовані ознаки для кожного пікселя зображення.

    Повертає:
        X            — (N, 5) float32, стандартизовані ознаки (Z-score);
        raw          — (N, 5) float32, ознаки до стандартизації;
        feature_maps — словник (H, W) карт у вихідних одиницях;
        shape        — (H, W) розміри зображення.
    """
    if img_bgr.ndim == 2:
        img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)

    h, w = img_bgr.shape[:2]
    bgr = img_bgr.astype(np.float32)
    b_chan, g_chan, r_chan = bgr[:, :, 0], bgr[:, :, 1], bgr[:, :, 2]

    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    l_chan, a_chan, b_lab = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]

    # Індекс зелені: ExG = 2G - R - B (у шкалі 0..255, потім стандартизація)
    exg = 2.0 * g_chan - r_chan - b_chan
    texture = _local_texture(img_bgr)

    feature_maps = {
        "L": l_chan,
        "a": a_chan,
        "b": b_lab,
        "ExG": exg,
        "texture": texture,
    }

    raw = np.dstack([feature_maps[name] for name in FEATURE_NAMES]).reshape(-1, len(FEATURE_NAMES))
    raw = raw.astype(np.float32)

    mean = raw.mean(axis=0)
    std = raw.std(axis=0)
    std[std < 1e-6] = 1.0
    x = (raw - mean) / std

    return {
        "X": x.astype(np.float32),
        "raw": raw,
        "feature_maps": feature_maps,
        "shape": (h, w),
    }


def _subsample_index(labels: np.ndarray, per_cluster: int, seed: int = 0) -> np.ndarray:
    """Рівномірно вибирає до `per_cluster` пікселів кожного кластера (для метрик)."""
    rng = np.random.default_rng(seed)
    parts: List[np.ndarray] = []
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        if idx.size > per_cluster:
            idx = rng.choice(idx, size=per_cluster, replace=False)
        parts.append(idx)
    return np.concatenate(parts) if parts else np.array([], dtype=np.int64)


def clustering_quality(x: np.ndarray, labels: np.ndarray,
                       per_cluster: int = 300, seed: int = 0) -> Dict[str, Optional[float]]:
    """Внутрішні метрики кластеризації: Silhouette Score та Davies-Bouldin Index."""
    n_clusters = int(np.unique(labels).size)
    if n_clusters < 2 or labels.size <= n_clusters:
        return {"silhouette": None, "davies_bouldin": None}

    idx = _subsample_index(labels, per_cluster, seed)
    silhouette = None
    if idx.size > n_clusters and np.unique(labels[idx]).size > 1:
        silhouette = float(silhouette_score(x[idx], labels[idx]))  # type: ignore[arg-type]

    davies_bouldin = float(davies_bouldin_score(x, labels))  # type: ignore[arg-type]
    return {"silhouette": silhouette, "davies_bouldin": davies_bouldin}


def _cluster_profiles(labels: np.ndarray, raw: np.ndarray, k: int) -> List[Dict[str, float]]:
    """Середні значення ознак (у вихідних одиницях) для кожного кластера."""
    profiles: List[Dict[str, float]] = []
    total = float(labels.size)
    for c in range(k):
        mask_c = labels == c
        n = int(mask_c.sum())
        row: Dict[str, float] = {
            "cluster": float(c),
            "pixels": float(n),
            "share": n / total if total > 0 else 0.0,
        }
        for j, name in enumerate(FEATURE_NAMES):
            row["mean_" + name] = float(raw[mask_c, j].mean()) if n else float("nan")
        profiles.append(row)
    return profiles


def _building_scores(profiles: List[Dict[str, float]], k: int) -> np.ndarray:
    """score = z(L) + z(texture) - z(ExG): найвища для забудови."""
    z = {}
    for key in ("mean_L", "mean_texture", "mean_ExG"):
        vals = np.array([p[key] for p in profiles], dtype=np.float64)
        sd = float(np.nanstd(vals))
        mu = float(np.nanmean(vals))
        z[key] = np.zeros(k) if not np.isfinite(sd) or sd < 1e-9 else (vals - mu) / sd
    score = np.nan_to_num(z["mean_L"] + z["mean_texture"] - z["mean_ExG"],
                          nan=-np.inf, posinf=-np.inf)
    return score


def _color_map(labels: np.ndarray, k: int) -> np.ndarray:
    """Кольорова карта кластерів (BGR)."""
    out = np.zeros(labels.shape + (3,), dtype=np.uint8)
    for c in range(k):
        out[labels == c] = _PALETTE_BGR[c % len(_PALETTE_BGR)]
    return out


def segment_landcover_kmeans(img_bgr: np.ndarray, k: int = 4, attempts: int = 5,
                             random_state: int = 0, morph_size: int = 5,
                             max_pixels_per_cluster: int = 300) -> Dict[str, object]:
    """K-Means сегментація земного покриву на K кластерів.

    Повертає словник із мапою кластерів, маскою забудови, обраним кластером,
    метриками якості та профілями кластерів.
    """
    feats = extract_pixel_features(img_bgr)
    x = feats["X"]           # type: ignore[assignment]
    raw = feats["raw"]       # type: ignore[assignment]
    h, w = feats["shape"]    # type: ignore[misc]

    kmeans = KMeans(n_clusters=k, n_init=attempts, init="k-means++",
                    random_state=random_state)
    labels_flat = kmeans.fit_predict(x).astype(np.int32)
    labels = labels_flat.reshape(h, w)

    quality = clustering_quality(x, labels_flat, max_pixels_per_cluster, random_state)
    profiles = _cluster_profiles(labels_flat, raw, k)
    scores = _building_scores(profiles, k)

    building_idx = int(np.argmax(scores))
    for p, s in zip(profiles, scores):
        p["building_score"] = float(s)

    mask = np.where(labels == building_idx, 255, 0).astype(np.uint8)

    # Морфологічне очищення маски: Opening + Closing
    if morph_size and morph_size >= 3:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_size, morph_size))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        # Відновлення зв'язності: лишаємо лише суттєві компоненти
        n_labels, comp, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if n_labels > 1:
            min_area = max(0.002 * h * w, 16.0)
            clean = np.zeros_like(mask)
            for i in range(1, n_labels):
                if stats[i, cv2.CC_STAT_AREA] >= min_area:
                    clean[comp == i] = 255
            mask = clean

    return {
        "k": k,
        "labels": labels,
        "cluster_map": _color_map(labels, k),
        "mask": mask,
        "building_idx": building_idx,
        "building_mask_ratio": float(np.count_nonzero(mask)) / float(h * w),
        "silhouette": quality["silhouette"],
        "davies_bouldin": quality["davies_bouldin"],
        "profiles": profiles,
    }


def evaluate_k_sweep(img_bgr: np.ndarray, k_values: Sequence[int] = (2, 3, 4, 5, 6),
                     attempts: int = 5, morph_size: int = 5,
                     max_pixels_per_cluster: int = 300) -> List[Dict[str, object]]:
    """Перебір K для обґрунтування вибору числа кластерів."""
    rows: List[Dict[str, object]] = []
    for k in k_values:
        seg = segment_landcover_kmeans(img_bgr, k=k, attempts=attempts,
                                       morph_size=morph_size,
                                       max_pixels_per_cluster=max_pixels_per_cluster)
        rows.append({
            "k": k,
            "silhouette": seg["silhouette"],
            "davies_bouldin": seg["davies_bouldin"],
            "building_idx": seg["building_idx"],
            "building_mask_ratio": seg["building_mask_ratio"],
        })
    return rows


def mask_iou_with_roi(mask: np.ndarray, roi_polygon: Optional[Sequence[Sequence[float]]]) -> Optional[float]:
    """IoU між автоматичною маскою кластера та ручним полігоном ROI (data/roi.json)."""
    if roi_polygon is None or len(roi_polygon) < 3:
        return None
    h, w = mask.shape[:2]
    ref = np.zeros((h, w), dtype=np.uint8)
    poly = np.round(np.array(roi_polygon, dtype=np.float64)).astype(np.int32)
    cv2.fillPoly(ref, [poly], 255)

    auto = mask > 0
    manual = ref > 0
    union = np.count_nonzero(auto | manual)
    if union == 0:
        return 0.0
    return float(np.count_nonzero(auto & manual)) / float(union)


def dilate_mask(mask: np.ndarray, px: int) -> np.ndarray:
    """Розширює маску на `px` пікселів (для відбору збігів біля межі кластера)."""
    if mask is None or not px or px <= 0:
        return mask
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(px) + 1, 2 * int(px) + 1))
    return cv2.dilate(mask, k)


def filter_matches_by_mask(matches, kp1, kp2, mask: np.ndarray, roi=None):
    """Лишає лише SIFT-збіги, що потрапляють у маску кластера забудови.

    Додатково (якщо передано roi) відкидає матчі поза ручним полігоном на Bing.
    """
    if mask is None or not matches:
        return matches
    h, w = mask.shape[:2]
    poly = None
    if roi is not None and roi.get("img2"):
        poly = np.array(roi["img2"], dtype=np.int32)

    kept = []
    for m in matches:
        x1, y1 = kp1[m.queryIdx].pt
        x2, y2 = kp2[m.trainIdx].pt
        if not (0 <= int(y1) < h and 0 <= int(x1) < w):
            continue
        if mask[int(y1), int(x1)] == 0:
            continue
        if poly is not None and cv2.pointPolygonTest(poly, (float(x2), float(y2)), False) < 0:
            continue
        kept.append(m)
    return kept
