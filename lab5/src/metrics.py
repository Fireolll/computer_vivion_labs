import cv2
import numpy as np


def mean_reprojection_error(kp1, kp2, inliers, H):
    if H is None or not inliers:
        return None
    src = np.float32([kp1[m.queryIdx].pt for m in inliers]).reshape(-1, 1, 2)
    dst = np.float32([kp2[m.trainIdx].pt for m in inliers]).reshape(-1, 1, 2)
    proj = cv2.perspectiveTransform(src, H)
    err = np.linalg.norm(dst.reshape(-1, 2) - proj.reshape(-1, 2), axis=1)
    return float(err.mean())


def in_roi(kp, roi, which="img1"):
    if roi is None:
        return True
    poly = roi.get(which)
    if poly is None:
        return True
    poly_np = np.array(poly, dtype=np.int32)
    return cv2.pointPolygonTest(
        poly_np, (float(kp.pt[0]), float(kp.pt[1])), False) >= 0


def compute_pid(kp1, kp2, matches, inliers, roi=None):
    if roi is None:
        n_good = len(matches)
        n_in = len(inliers)
    else:
        n_good = sum(1 for m in matches
                     if in_roi(kp1[m.queryIdx], roi, "img1")
                     and in_roi(kp2[m.trainIdx], roi, "img2"))
        n_in = sum(1 for m in inliers
                   if in_roi(kp1[m.queryIdx], roi, "img1")
                   and in_roi(kp2[m.trainIdx], roi, "img2"))
    p_id = (n_in / n_good) if n_good > 0 else 0.0
    return {
        "n_good_roi": n_good,
        "n_inliers_roi": n_in,
        "p_id": round(p_id, 4),
    }
