"""
Тривимірна реконструкція: диспаратність -> глибина -> хмара точок (PLY).

Глибина відновлюється за формулою тріангуляції Z = f·B / d, де f та B -
фокусна відстань і база ректифікованої стереопари, а d - диспаратність.
Хмара точок формується функцією cv2.reprojectImageTo3D за матрицею Q та
переводиться з ректифікованої системи координат лівої камери у світову.
"""

from dataclasses import dataclass

import cv2
import numpy as np

import config


@dataclass
class Reconstruction:
    """Хмара точок: координати, кольори, маска валідних пікселів."""

    points: np.ndarray   # (N, 3) float32, світова система координат
    colors: np.ndarray   # (N, 3) uint8
    mask: np.ndarray    # (H, W) bool, пікселі, що дали точки
    depth: np.ndarray   # (H, W) float32, глибина у ректифікованій камері


def depth_from_disparity(disparity, focal, baseline):
    """Глибина за диспаратністю: Z = f·B / d (0 там, де d = 0)."""
    depth = np.zeros_like(disparity, dtype=np.float32)
    valid = disparity > 0.0
    depth[valid] = focal * baseline / disparity[valid]
    return depth


def _voxel_downsample(points, colors, voxel):
    """Проріджування хмари точок до одного представника на воксель."""
    if points.shape[0] == 0 or voxel <= 0:
        return points, colors
    keys = np.floor(points / voxel).astype(np.int64)
    _, unique_index, inverse = np.unique(keys, axis=0, return_index=True,
                                        return_inverse=True)
    counts = np.bincount(inverse)
    summed = np.zeros((counts.size, 3), dtype=np.float64)
    np.add.at(summed, inverse, points.astype(np.float64))
    averaged = summed / counts[:, None]
    summed_colors = np.zeros((counts.size, 3), dtype=np.float64)
    np.add.at(summed_colors, inverse, colors.astype(np.float64))
    averaged_colors = np.clip(summed_colors / counts[:, None], 0, 255).astype(np.uint8)
    return averaged.astype(np.float32), averaged_colors


def reconstruct(rectified, disparity, image, world_camera, max_points=None):
    """Будує хмару точок у світовій системі координат за диспаратністю."""
    height, width = disparity.shape
    ys, xs = np.mgrid[0:height, 0:width]
    mask = (disparity > 0.0) & np.isfinite(disparity)

    depth = depth_from_disparity(disparity, rectified.focal, rectified.baseline)
    fx = rectified.focal
    cx = float(rectified.K[0, 2])
    cy = float(rectified.K[1, 2])
    u = xs + rectified.offset[0]
    v = ys + rectified.offset[1]
    x_rect = (u - cx) * depth / fx
    y_rect = (v - cy) * depth / fx
    points_rect = np.stack([x_rect, y_rect, depth], axis=2)

    low, high = config.DEPTH_RANGE_M
    mask &= (depth >= low) & (depth <= high)
    mask &= np.isfinite(points_rect).all(axis=2)
    # Фон без текстури (чорний) не має давати точок хмари.
    mask &= image.mean(axis=2) > config.CLOUD_MIN_BRIGHTNESS
    # Статистичне видалення викидів: глибина проти локальної медіани.
    filled = depth.copy()
    for _ in range(2):
        filled = np.where(filled > 0, filled,
                           cv2.dilate(filled, np.ones((3, 3), np.uint8)))
    median = cv2.medianBlur(filled, 5)
    tolerance = np.maximum(0.01, config.CLOUD_DEPTH_OUTLIER * depth)
    mask &= np.abs(depth - median) <= tolerance

    if not np.any(mask):
        return Reconstruction(points=np.empty((0, 3), np.float32),
                               colors=np.empty((0, 3), np.uint8),
                               mask=mask, depth=depth)

    points = points_rect[mask]
    # Ректифікована камера -> камера лівої камери -> світова система.
    # x_rect = R_left x_cam, тому x_cam = R_left^T x_rect.
    x_left = points @ rectified.R_left
    points_world = world_camera.C + x_left @ world_camera.R_cw
    colors = image[mask]

    points_world, colors = _voxel_downsample(points_world, colors, config.VOXEL_SIZE_M)
    limit = max_points or config.MAX_CLOUD_POINTS
    if points_world.shape[0] > limit:
        keep = np.linspace(0, points_world.shape[0] - 1, limit).astype(int)
        points_world = points_world[keep]
        colors = colors[keep]

    return Reconstruction(points=points_world.astype(np.float32), colors=colors,
                           mask=mask, depth=depth)


def cloud_statistics(reconstruction):
    """Статистика хмари точок для звіту."""
    points = reconstruction.points
    if points.shape[0] == 0:
        return {"points": 0}
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    depth = np.linalg.norm(points - np.array(config.CAMERA_CENTER), axis=1)
    return {
        "points": int(points.shape[0]),
        "bbox_m": [round(float(v), 4) for v in (maxs - mins)],
        "median_range_m": round(float(np.median(depth)), 4),
        "min_range_m": round(float(depth.min()), 4),
        "max_range_m": round(float(depth.max()), 4),
    }


def write_ply(path, points, colors):
    """Записує хмару точок у бінарний формат PLY (x, y, z, r, g, b)."""
    points = np.asarray(points, dtype=np.float32)
    colors = np.asarray(colors, dtype=np.uint8)
    if points.shape[0] != colors.shape[0]:
        raise ValueError("Кількість точок і кольорів не збігається")

    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        "comment reconstructed by lab8_reconstruction (stereo SGBM)\n"
        f"element vertex {points.shape[0]}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    )
    data = np.empty(points.shape[0], dtype=[
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
    ])
    data["x"] = points[:, 0]
    data["y"] = points[:, 1]
    data["z"] = points[:, 2]
    data["red"] = colors[:, 0]
    data["green"] = colors[:, 1]
    data["blue"] = colors[:, 2]

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as handle:
        handle.write(header.encode("ascii"))
        handle.write(data.tobytes())
    return path
