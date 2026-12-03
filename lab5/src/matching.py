import cv2
import numpy as np
from sklearn.cluster import DBSCAN


def _filter_spatial_clusters(matches, kp1, kp2, min_dist_px: float):
    """Відсіює скупчення кількох SIFT-орієнтацій в одній точці (< min_dist_px)."""
    if min_dist_px <= 0:
        return matches
    kept = []
    for m in sorted(matches, key=lambda x: x.distance):
        p1 = np.array(kp1[m.queryIdx].pt)
        p2 = np.array(kp2[m.trainIdx].pt)
        too_close = False
        for k in kept:
            kp1_k = np.array(kp1[k.queryIdx].pt)
            kp2_k = np.array(kp2[k.trainIdx].pt)
            if np.linalg.norm(p2 - kp2_k) < min_dist_px or np.linalg.norm(p1 - kp1_k) < min_dist_px:
                too_close = True
                break
        if not too_close:
            kept.append(m)
    return kept


def match_descriptors(des1, des2, cfg, kp1=None, kp2=None):
    if des1 is None or des2 is None:
        return []
    if cfg.detector.upper() == "SIFT":
        bf = cv2.BFMatcher(cv2.NORM_L2)
    else:
        bf = cv2.BFMatcher(cv2.NORM_HAMMING)

    knn = bf.knnMatch(des1, des2, k=2)
    good = []
    for pair in knn:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < cfg.ratio * n.distance:
            good.append(m)

    if cfg.mutual_check:
        knn_rev = bf.knnMatch(des2, des1, k=2)
        rev_idx = set()
        for pair in knn_rev:
            if len(pair) < 2:
                continue
            m, n = pair
            if m.distance < cfg.ratio * n.distance:
                rev_idx.add(m.queryIdx)
        good = [m for m in good if m.trainIdx in rev_idx]

    # One-to-one за trainIdx
    best_by_train = {}
    for m in good:
        if m.trainIdx not in best_by_train or m.distance < best_by_train[m.trainIdx].distance:
            best_by_train[m.trainIdx] = m

    deduped = sorted(best_by_train.values(), key=lambda m: m.distance)
    if kp1 is not None and kp2 is not None:
        deduped = _filter_spatial_clusters(deduped, kp1, kp2, getattr(cfg, "min_match_dist_px", 0.0))
    return deduped


def dbscan_filter_matches(matches, kp2, eps_px: float, min_samples: int = 3):
    """DBSCAN-фільтрація SIFT-збігів за просторовою щільністю в координатах Bing.

    Групує точки kp2 (trainIdx) у просторі зображення-супутника: поодинокі
    викиди (label == -1) та кластери менші за `min_samples` відсіюються ще до
    подачі збігів у RANSAC.
    """
    if not matches or eps_px <= 0 or min_samples < 2:
        return list(matches)

    pts = np.float32([kp2[m.trainIdx].pt for m in matches])
    labels = DBSCAN(eps=float(eps_px), min_samples=int(min_samples)).fit_predict(pts)

    unique, counts = np.unique(labels, return_counts=True)
    keep_labels = {int(lab) for lab, cnt in zip(unique, counts)
                   if lab != -1 and cnt >= min_samples}

    return [m for m, lab in zip(matches, labels) if int(lab) in keep_labels]


def ransac_homography(kp1, kp2, matches, thr=5.0):
    if len(matches) < 4:
        return None, []
    cv2.setRNGSeed(0)
    src = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, thr)
    if mask is None:
        return H, []
    inliers = [matches[i] for i in range(len(matches)) if mask[i][0] == 1]
    return H, inliers
