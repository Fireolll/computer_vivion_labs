"""
Стереориг: два канали (камери) з різними кутовими ракурсами.

Стереопара формується двома камерами зі спільними внутрішніми параметрами,
оптичні центри яких рознесені на базу B уздовж світової осі X. Кожна камера
може бути зведена до центра сцени на кут a/2 (конвергенція, "toe-in"), що
відповідає різним значенням кутового ракурсу каналів стереопари.

Крім синтетичної пари, модуль дозволяє завантажити реальну стереопару з
відкритих джерел (data/stereo_left.png, data/stereo_right.png) - у цьому
разі відомими вважаються лише фокусна відстань і база (див. config.EXTERNAL_*).
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

import config
from src.camera import Camera, look_at, render, rotation_z

BASE_POINTS = ("площина", "куб", "сфера")


def _intrinsics(focal=config.FOCAL_PX, width=config.IMAGE_WIDTH,
                height=config.IMAGE_HEIGHT):
    return np.array([
        [focal, 0.0, (width - 1) / 2.0],
        [0.0, focal, (height - 1) / 2.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)


@dataclass
class StereoRig:
    """Стереопара: база (м), кут зведення (град) та дві камери."""

    baseline: float
    angle_deg: float
    left: Camera
    right: Camera

    @property
    def name(self):
        return f"B = {self.baseline * 1000:.0f} мм, кут = {self.angle_deg:g}°"

    def relative_pose(self):
        """Відносна поза: R (права відносно лівої) та T (у координатах лівої)."""
        R = self.right.R_cw @ self.left.R_cw.T
        T = self.left.R_cw @ (self.right.C - self.left.C)
        return R, T

    def render(self, points, colors):
        """Рендерить ліве та праве зображення стереопари."""
        left_view = render(points, colors, self.left)
        right_view = render(points, colors, self.right)
        return left_view, right_view


def make_rig(baseline=config.REFERENCE_BASELINE,
             angle_deg=config.REFERENCE_ANGLE,
             center=config.CAMERA_CENTER,
             target=config.CAMERA_TARGET,
             focal=config.FOCAL_PX,
             width=config.IMAGE_WIDTH,
             height=config.IMAGE_HEIGHT):
    """Будує стереориг із заданою базою та кутом зведення камер."""
    base_R = look_at(center, target)
    base_C = np.asarray(center, dtype=np.float64)
    half_b = baseline / 2.0

    cameras = {}
    for side, sign, yaw in (("left", -1.0, -angle_deg / 2.0),
                            ("right", 1.0, angle_deg / 2.0)):
        offset = np.array([sign * half_b, 0.0, 0.0])
        R_cw = rotation_z(yaw) @ base_R
        cameras[side] = Camera(
            name=side,
            K=_intrinsics(focal, width, height),
            R_cw=R_cw,
            C=base_C + offset,
            width=width,
            height=height,
        )
    return StereoRig(baseline=baseline, angle_deg=angle_deg,
                     left=cameras["left"], right=cameras["right"])


def has_external_pair():
    """Чи є у проєкті реальна стереопара з відкритих джерел."""
    left = config.BASE_DIR / config.EXTERNAL_LEFT
    right = config.BASE_DIR / config.EXTERNAL_RIGHT
    return left.exists() and right.exists()


def load_external_pair():
    """
    Завантажує реальну стереопару (наприклад, із відкритого датасету).

    Повертає (left, right, focal_px, baseline_m).
    """
    import cv2

    left_path = config.BASE_DIR / config.EXTERNAL_LEFT
    right_path = config.BASE_DIR / config.EXTERNAL_RIGHT
    left = cv2.imread(str(Path(left_path)), cv2.IMREAD_COLOR)
    right = cv2.imread(str(Path(right_path)), cv2.IMREAD_COLOR)
    if left is None or right is None:
        raise FileNotFoundError("Не вдалося прочитати зовнішню стереопару")
    if left.shape != right.shape:
        h = min(left.shape[0], right.shape[0])
        w = min(left.shape[1], right.shape[1])
        left = left[:h, :w]
        right = right[:h, :w]
    return left, right, config.EXTERNAL_FOCAL_PX, config.EXTERNAL_BASELINE_MM / 1000.0
