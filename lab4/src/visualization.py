import os
import cv2
import numpy as np


def save_matches(img1, kp1, img2, kp2, matches, path, roi=None):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if not matches:
        return

    vis1 = img1.copy()
    vis2 = img2.copy()

    if roi is not None:
        if roi.get("img1"):
            cv2.polylines(vis1, [np.array(roi["img1"], dtype=np.int32)], True, (0, 255, 0), 2)
        if roi.get("img2"):
            cv2.polylines(vis2, [np.array(roi["img2"], dtype=np.int32)], True, (0, 255, 0), 2)

    out = cv2.drawMatches(
        vis1, kp1, vis2, kp2, matches, None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    cv2.imwrite(path, out)
