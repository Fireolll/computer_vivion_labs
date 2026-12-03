import cv2
import numpy as np


def extract_features(roi_bgr, bbox):
    """
    Формує вектор ознак виявленого об'єкта (ROI):
    [площа, співвідношення сторін, середні значення H, S, V, логарифмований момент Ху №1]
    """
    x, y, w, h = bbox
    area = float(w * h)
    aspect_ratio = float(w) / (h + 1e-5)

    roi_hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    mean_h, mean_s, mean_v, _ = cv2.mean(roi_hsv)

    gray_roi = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    moments = cv2.moments(gray_roi)
    hu1_raw = cv2.HuMoments(moments)[0][0]
    hu1_log = -np.sign(hu1_raw) * np.log10(np.abs(hu1_raw) + 1e-12)

    return np.array([area, aspect_ratio, mean_h, mean_s, mean_v, hu1_log])