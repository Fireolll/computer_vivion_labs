"""
Модель камери-обскури та програмний рендеринг текстурованої хмари точок.

Камера задається матрицею внутрішніх параметрів K, орієнтацією (матриця
переходу "світ - камера" R_cw) та оптичним центром C. Проекція точки
світу P у піксель (u, v) і глибину z виконується за класичною моделлю
перспективної проекції (див. п. 3.1 звіту).

Рендеринг виконано методом "splatting": кожна точка сцени проектується у
піксель, після чого формується z-буфер (мінімальна глибина на піксель) та
колір найближчої поверхні. Це дає змогу отримати узгоджену пару зображень
з відомою еталонною глибиною для кожного пікселя.
"""

from dataclasses import dataclass

import cv2
import numpy as np

import config


def look_at(center, target, up=(0.0, 0.0, 1.0)):
    """Матриця R_cw ("світ - камера") для камери, що дивиться у target."""
    center = np.asarray(center, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)

    z_axis = target - center
    z_axis = z_axis / np.linalg.norm(z_axis)
    x_axis = np.cross(z_axis, up)
    x_axis = x_axis / np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    return np.vstack([x_axis, y_axis, z_axis])


def rotation_z(angle_deg):
    """Матриця повороту навколо світової осі Z (кут зведення стереопари)."""
    a = np.deg2rad(angle_deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


@dataclass
class Camera:
    """Камера-обскура: внутрішні параметри, поза та роздільність зображення."""

    name: str
    K: np.ndarray
    R_cw: np.ndarray
    C: np.ndarray
    width: int = config.IMAGE_WIDTH
    height: int = config.IMAGE_HEIGHT

    @property
    def R_wc(self):
        return self.R_cw.T

    def to_camera(self, points_world):
        """Переводить точки світу у систему координат камери."""
        return (np.asarray(points_world, dtype=np.float64) - self.C) @ self.R_cw.T

    def project(self, points_world):
        """Повертає піксельні координати (u, v), глибину z та маску видимості."""
        points_cam = self.to_camera(points_world)
        z = points_cam[:, 2]
        valid = z > 1e-6
        z_safe = np.where(valid, z, 1.0)
        u = self.K[0, 0] * points_cam[:, 0] / z_safe + self.K[0, 2]
        v = self.K[1, 1] * points_cam[:, 1] / z_safe + self.K[1, 2]
        valid &= (u > -1.0) & (u < self.width) & (v > -1.0) & (v < self.height)
        return u, v, z, valid


@dataclass
class RenderedView:
    """Результат рендерингу: зображення, z-буфер та маска покриття."""

    image: np.ndarray      # (H, W, 3) uint8
    depth: np.ndarray      # (H, W) float32, глибина у камері
    coverage: np.ndarray   # (H, W) bool


def _splat_nearest(px, py, z, values, height, width, splat, fill=np.inf):
    """
    Записує values у пікселі (px, py) з z-буфером.

    Точки сортуються від далеких до близьких, тому останнім у піксель
    записується найближча поверхня; z-буфер отримує мінімальну глибину.
    """
    order = np.argsort(-z, kind="stable")
    px = px[order]
    py = py[order]
    z_sorted = z[order]
    v_sorted = values[order]

    out_values = np.full((height, width, *values.shape[1:]), 0.0, dtype=np.float32)
    out_depth = np.full((height, width), fill, dtype=np.float32)

    for dy in range(splat):
        for dx in range(splat):
            x = px + dx
            y = py + dy
            inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
            if not np.any(inside):
                continue
            out_values[y[inside], x[inside]] = v_sorted[inside]
            out_depth[y[inside], x[inside]] = np.minimum(
                out_depth[y[inside], x[inside]], z_sorted[inside])
    return out_values, out_depth


def render(points, colors, camera, splat=config.RENDER_SPLAT,
           blur_sigma=config.RENDER_BLUR_SIGMA):
    """Рендерить текстуровану хмару точок у зображення камери."""
    u, v, z, valid = camera.project(points)
    if not np.any(valid):
        raise ValueError(f"Камера {camera.name}: жодна точка сцени не видима")

    u = u[valid]
    v = v[valid]
    z = z[valid]
    cols = colors[valid].astype(np.float32)

    px = np.floor(u).astype(np.int64)
    py = np.floor(v).astype(np.int64)
    image, depth = _splat_nearest(px, py, z, cols, camera.height, camera.width, splat)
    image = np.clip(image, 0.0, 255.0).astype(np.uint8)

    holes = depth == np.inf
    depth = np.where(holes, 0.0, depth)

    # Заповнення дрібних "дірок" між сплатами (субпіксельне покриття).
    # Заповнюються лише отвори в межах сцени: фон за камерою лишається чорним.
    filled_depth = depth.copy()
    for _ in range(2):
        empty = filled_depth <= 0.0
        if not np.any(empty):
            break
        grown = cv2.dilate(filled_depth, np.ones((3, 3), np.uint8))
        filled_depth[empty] = grown[empty]

    gaps = (depth <= 0.0) & (filled_depth > 0.0)
    if np.any(gaps):
        mask = gaps.astype(np.uint8) * 255
        image = cv2.inpaint(image, mask, 2, cv2.INPAINT_TELEA)
    depth = filled_depth

    if blur_sigma and blur_sigma > 0:
        image = cv2.GaussianBlur(image, (0, 0), blur_sigma)

    return RenderedView(image=image, depth=depth, coverage=depth > 0.0)
