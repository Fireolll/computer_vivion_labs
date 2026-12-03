import cv2


def build_detector(cfg):
    if cfg.detector.upper() == "SIFT":
        return cv2.SIFT_create(nfeatures=cfg.nfeatures)
    if cfg.detector.upper() == "ORB":
        return cv2.ORB_create(nfeatures=cfg.nfeatures)
    raise ValueError("Невідомий детектор: " + cfg.detector)


def detect(detector, gray):
    kp, des = detector.detectAndCompute(gray, None)
    return kp, des
