"""
Процедурні текстури поверхонь сцени.

Співставлення стереозображень (stereo matching) працює лише за наявності
дрібної неоднорідної текстури: за однорідних ділянок функція відмінності
(block matching cost) не має вираженого мінімуму. Тому кожна поверхня сцени
отримує власну випадкову текстуру з високою частотою, яку модель рендерить
у колір відповідної поверхні.
"""

import cv2
import numpy as np


class Texture:
    """Періодична (tileable) випадкова текстура з білінійною вибіркою."""

    def __init__(self, seed, size, blur):
        rng = np.random.default_rng(seed)
        noise = rng.random((size, size)).astype(np.float32)
        noise = cv2.GaussianBlur(noise, (0, 0), blur)
        noise = cv2.normalize(noise, None, 0.0, 1.0, cv2.NORM_MINMAX)
        self.data = noise
        self.size = int(size)

    def sample(self, u, v):
        """Білінійна вибірка текстури за нормалізованими координатами [0, 1)."""
        size = self.size
        x = (np.asarray(u, dtype=np.float64) % 1.0) * size
        y = (np.asarray(v, dtype=np.float64) % 1.0) * size
        x0 = np.floor(x).astype(np.int64) % size
        y0 = np.floor(y).astype(np.int64) % size
        x1 = (x0 + 1) % size
        y1 = (y0 + 1) % size
        fx = (x - np.floor(x))[:, None]
        fy = (y - np.floor(y))[:, None]
        d = self.data
        top = d[y0, x0][:, None] * (1.0 - fx) + d[y0, x1][:, None] * fx
        bottom = d[y1, x0][:, None] * (1.0 - fx) + d[y1, x1][:, None] * fx
        return (top * (1.0 - fy) + bottom * fy)[:, 0]


def colorize(texture_values, base_color, amplitude=95.0):
    """Перетворює значення текстури у RGB-колір поверхні (uint8)."""
    base = np.asarray(base_color, dtype=np.float64)[None, :]
    values = np.asarray(texture_values, dtype=np.float64)[:, None]
    colors = base + (values - 0.5) * amplitude
    return np.clip(colors, 0.0, 255.0).astype(np.uint8)
