"""Препроцесинг растру: корекція кольору, фільтрація, карта ознак.

Реалізує етапи 3.1 завдання (корекція кольору: відтінки сірого, сепія,
негатив) та підготовку ознак для сегментації дахів.
"""
from __future__ import annotations

import cv2
import numpy as np

from .config import PipelineConfig


def to_gray(bgr: np.ndarray) -> np.ndarray:
    """Переведення зображення у відтінки сірого."""
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def to_sepia(bgr: np.ndarray) -> np.ndarray:
    """Тонування зображення у сепію (матричне перетворення каналів)."""
    gray = to_gray(bgr).astype(np.float32)
    sepia = np.dstack([gray * 0.272, gray * 0.534, gray * 0.131])
    return np.clip(sepia, 0, 255).astype(np.uint8)


def color_correction(bgr: np.ndarray, mode: str) -> np.ndarray:
    """Корекція кольору згідно з обраним режимом."""
    if mode == "gray":
        return cv2.cvtColor(to_gray(bgr), cv2.COLOR_GRAY2BGR)
    if mode == "sepia":
        return to_sepia(bgr)
    if mode == "negative":
        return cv2.bitwise_not(bgr)
    return bgr.copy()


def apply_clahe(bgr: np.ndarray, clip: float, grid: int) -> np.ndarray:
    """CLAHE по каналу L у просторі Lab — підсилення локального контрасту."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid))
    return cv2.cvtColor(cv2.merge([clahe.apply(l), a, b]), cv2.COLOR_LAB2BGR)


def denoise(bgr: np.ndarray, ksize: int) -> np.ndarray:
    """Медіанна фільтрація — прибирає дрібну текстуру (трава, шум стиснення)."""
    k = ksize if ksize % 2 == 1 else ksize + 1
    return cv2.medianBlur(bgr, k)


def feature_maps(bgr: np.ndarray) -> dict:
    """Обчислення ознак для сегментації дахів.

    chroma  — різниця max(R,G,B) - min(R,G,B): дахи сірі (низька chroma),
              газони та дерева зелені (висока chroma);
    value   — яскравість V у HSV: дахи яскравіші за тінь і дорожнє покриття;
    exg     — індекс надлишкової зелені 2G - R - B (додатково для R&D);
    texture — std лапласіана у вікні: гладкий дах має низьку текстуру.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    b, g, r = [c.astype(np.int16) for c in cv2.split(bgr)]
    chroma = (np.maximum.reduce([r, g, b]) - np.minimum.reduce([r, g, b])).astype(np.uint8)
    gray = to_gray(bgr)
    lap = cv2.Laplacian(cv2.GaussianBlur(gray, (3, 3), 0), cv2.CV_32F, ksize=3)
    # локальна дисперсія лапласіана (текстурність ділянки)
    texture = cv2.blur(np.abs(lap), (9, 9))
    return {
        "chroma": chroma,
        "value": hsv[:, :, 2],
        "gray": gray,
        "exg": np.clip(2 * g - r - b, 0, 255).astype(np.uint8),
        "texture": texture,
    }


def preprocess(bgr: np.ndarray, cfg: PipelineConfig) -> tuple[np.ndarray, dict]:
    """Повний ланцюг підготовки: корекція кольору -> CLAHE -> фільтрація."""
    corrected = color_correction(bgr, cfg.color_mode)
    if cfg.use_clahe:
        corrected = apply_clahe(corrected, cfg.clahe_clip, cfg.clahe_grid)
    filtered = denoise(corrected, cfg.blur_ksize)
    maps = feature_maps(filtered)
    maps["corrected"] = corrected
    maps["filtered"] = filtered
    return filtered, maps
