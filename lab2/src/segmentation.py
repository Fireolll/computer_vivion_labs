"""Сегментація (виділення) дахів будівель.

Реалізовано три взаємозамінні стратегії векторизації (завдання 3.2):
  contour — порогова маска за яскравістю та індексом зелені + контури;
  canny   — контури Canny із замиканням країв і заливкою замкнених областей;
  gabor   — енергія банку фільтрів Габора (текстурна ознака).

Після бінаризації виконується маркерна сегментація (distance transform +
watershed), яка розділяє суміжні корпуси, що злиплися в одну бінарну область,
і водночас зберігає реальний (нестандартний) обрис кожного корпусу.
"""
from __future__ import annotations

from typing import List, Tuple

import cv2
import numpy as np

from .config import PipelineConfig


def roof_mask(maps: dict, cfg: PipelineConfig) -> np.ndarray:
    """Маска "схоже на дах": достатньо яскраво і не зелено (не газон/дерева)."""
    value, exg = maps["value"], maps["exg"]
    mask = ((value >= cfg.value_min) & (exg <= cfg.exg_max)).astype(np.uint8) * 255
    return mask


def canny_mask(maps: dict, cfg: PipelineConfig) -> np.ndarray:
    """Замкнені краї Canny + заливка внутрішніх областей."""
    gray = maps["gray"]
    edges = cv2.Canny(gray, cfg.canny_low, cfg.canny_high, L2gradient=True)
    edges = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
                       iterations=cfg.canny_dilate)
    h, w = gray.shape
    free = (edges == 0).astype(np.uint8)
    ff = free.copy()
    ff_mask = np.zeros((h + 2, w + 2), np.uint8)
    for x in range(0, w, 8):
        for y in (0, h - 1):
            if ff[y, x] == 1:
                cv2.floodFill(ff, ff_mask, (x, y), 2)
    for y in range(0, h, 8):
        for x in (0, w - 1):
            if ff[y, x] == 1:
                cv2.floodFill(ff, ff_mask, (x, y), 2)
    interior = (ff == 1).astype(np.uint8) * 255
    return cv2.bitwise_and(interior, roof_mask(maps, cfg))


def gabor_mask(maps: dict, cfg: PipelineConfig) -> np.ndarray:
    """Текстурна маска: енергія відгуку банку фільтрів Габора."""
    gray = maps["gray"].astype(np.float32)
    energy = np.zeros_like(gray, dtype=np.float32)
    for theta in (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4):
        kernel = cv2.getGaborKernel((15, 15), cfg.gabor_sigma, theta,
                                    cfg.gabor_lambda, 0.5, 0, ktype=cv2.CV_32F)
        kernel -= kernel.mean()
        energy = np.maximum(energy, np.abs(cv2.filter2D(gray, cv2.CV_32F, kernel)))
    edge_like = (energy >= cfg.gabor_threshold).astype(np.uint8) * 255
    return cv2.bitwise_and(edge_like, roof_mask(maps, cfg))


def refine(mask: np.ndarray, cfg: PipelineConfig) -> np.ndarray:
    """Морфологічна чистка: видалення дрібних шумів і замикання розривів."""
    if cfg.open_ksize > 1:
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.open_ksize, cfg.open_ksize)))
    if cfg.close_ksize > 1:
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.close_ksize, cfg.close_ksize)),
            iterations=cfg.close_iterations)
    return mask


def build_mask(maps: dict, cfg: PipelineConfig) -> Tuple[np.ndarray, np.ndarray]:
    """Повертає (уточнена маска, сира маска) для обраної стратегії."""
    method = cfg.vector_method.lower()
    if method == "canny":
        raw = canny_mask(maps, cfg)
    elif method == "gabor":
        raw = gabor_mask(maps, cfg)
    else:
        raw = roof_mask(maps, cfg)
    return refine(raw, cfg), raw


def split_regions(mask: np.ndarray, bgr: np.ndarray, cfg: PipelineConfig
                  ) -> Tuple[np.ndarray, List[Tuple[int, Tuple[int, int, int, int]]]]:
    """Розділення маски на окремі об'єкти.

    Маркери будуються за локальними максимумами distance transform: "товсті"
    ділянки (корпуси) дають маркер, тонкі (дороги, тротуари) — ні. Далі
    watershed розподіляє пікселі маски між маркерами.

    Повертає (карта міток, список (мітка, bbox)).
    """
    if cfg.use_watershed:
        dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        cores = (dist > cfg.distance_threshold).astype(np.uint8)
        n, markers = cv2.connectedComponents(cores)
        markers = markers + 1                      # 1 — фон
        unknown = cv2.subtract(mask, cores * 255)
        markers[unknown == 255] = 0
        labels = cv2.watershed(bgr, markers)
        regions = []
        for label in range(2, n + 1):
            region = ((labels == label) & (mask > 0)).astype(np.uint8)
            if region.sum() == 0:
                continue
            ys, xs = np.nonzero(region)
            bbox = (int(xs.min()), int(ys.min()),
                    int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
            regions.append((label, bbox))
        return labels, regions

    n, labels = cv2.connectedComponents(mask)
    regions = []
    for label in range(1, n):
        ys, xs = np.nonzero(labels == label)
        if len(xs) == 0:
            continue
        bbox = (int(xs.min()), int(ys.min()),
                int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
        regions.append((label, bbox))
    return labels, regions
