"""
Ректифікація стереопари та формування еталонної (ground truth) диспаратності.

Стереопара має базу вздовж світової осі X та довільні (зведені) орієнтації
камер. Ректифікація виконується приведенням обох камер до спільної орієнтації
(паралельний стереориг): кожне зображення повертається так, щоб оптичні осі
стали паралельними, а вісь X - уздовж бази. Після цього відповідні точки
лежать на одному рядку, а диспаратність d = u_l - u_r пов'язана з глибиною
Z співвідношенням Z = f·B / d.

Оскільки сцена синтетична, для кожного пікселя відома еталонна диспаратність
та глибина: точки сцени проектуються у обидві ректифіковані камери, а
видимість перевіряється за z-буфером (точка має бути найближчою у своєму
пікселі в обох камерах). Це дає змогу кількісно оцінити похибку
реконструкції, а не лише візуально.
"""

from dataclasses import dataclass

import cv2
import numpy as np

import config
from src.camera import look_at


@dataclass
class RectifiedPair:
    """Ректифікована стереопара, еталонні карти та геометрія тріангуляції."""

    left: np.ndarray            # (H, W, 3) uint8
    right: np.ndarray           # (H, W, 3) uint8
    gt_disparity: np.ndarray     # (H, W) float32, 0 - немає еталона
    gt_depth: np.ndarray         # (H, W) float32, глибина у ректифікованій камері
    K: np.ndarray                # внутрішні параметри ректифікованої камери
    R_left: np.ndarray           # початкова ліва камера -> ректифікована
    R_right: np.ndarray          # початкова права камера -> ректифікована
    baseline: float              # база (відстань між оптичними центрами), м
    focal: float                 # f_x ректифікованої камери, px
    offset: tuple                # (x, y) зсуву після обрізання
    full_size: tuple             # (H, W) до обрізання


def _map_rotation(rig):
    """Спільна орієнтація: перехід "камера -> ректифікована" для обох камер."""
    R_base = look_at(config.CAMERA_CENTER, config.CAMERA_TARGET)
    return (R_base @ rig.left.R_cw.T, R_base @ rig.right.R_cw.T)


def _project_rectified(points, camera, R_map, K):
    """Проектує точки світу у ректифіковану камеру (u, v, z)."""
    x_cam = (points - camera.C) @ camera.R_cw.T
    x_rect = x_cam @ R_map.T
    z = x_rect[:, 2]
    z_safe = np.where(np.abs(z) < 1e-9, 1e-9, z)
    u = K[0, 0] * x_rect[:, 0] / z_safe + K[0, 2]
    v = K[1, 1] * x_rect[:, 1] / z_safe + K[1, 2]
    return u, v, z


def _nearest_buffer(u, v, z, width, height, splat):
    """z-буфер найближчої поверхні для набору проекцій."""
    px = np.floor(u).astype(np.int64)
    py = np.floor(v).astype(np.int64)
    inside = (px >= 0) & (px < width) & (py >= 0) & (py < height)
    buf = np.full((height, width), np.inf, dtype=np.float32)
    if not np.any(inside):
        return buf
    px, py, z = px[inside], py[inside], z[inside].astype(np.float32)
    order = np.argsort(-z, kind="stable")
    buf[py[order], px[order]] = z[order]
    return buf


def _ground_truth(rig, points, R_left, R_right):
    """Еталонна диспаратність і глибина у ректифікованій лівій камері."""
    K = rig.left.K
    u_l, v_l, z_l = _project_rectified(points, rig.left, R_left, K)
    u_r, v_r, z_r = _project_rectified(points, rig.right, R_right, K)

    buf_l = _nearest_buffer(u_l, v_l, z_l, rig.left.width, rig.left.height,
                            config.RENDER_SPLAT)
    buf_r = _nearest_buffer(u_r, v_r, z_r, rig.right.width, rig.right.height,
                             config.RENDER_SPLAT)

    px_l = np.floor(u_l).astype(np.int64)
    py_l = np.floor(v_l).astype(np.int64)
    px_r = np.floor(u_r).astype(np.int64)
    py_r = np.floor(v_r).astype(np.int64)

    inside = ((px_l >= 0) & (px_l < rig.left.width) & (py_l >= 0)
              & (py_l < rig.left.height) & (px_r >= 0) & (px_r < rig.right.width)
              & (py_r >= 0) & (py_r < rig.right.height))
    inside &= (z_l > 1e-4) & (z_r > 1e-4)

    idx = np.flatnonzero(inside)
    visible = np.zeros(points.shape[0], dtype=bool)
    if idx.size:
        ok = (np.isclose(buf_l[py_l[idx], px_l[idx]], z_l[idx], atol=1e-5)
              & np.isclose(buf_r[py_r[idx], px_r[idx]], z_r[idx], atol=1e-5))
        visible[idx[ok]] = True

    gt_disp = np.zeros((rig.left.height, rig.left.width), dtype=np.float32)
    gt_depth = np.zeros((rig.left.height, rig.left.width), dtype=np.float32)
    sel = np.flatnonzero(visible)
    if sel.size:
        order = np.argsort(-z_l[sel], kind="stable")
        sel = sel[order]
        disparity = (u_l[sel] - u_r[sel]).astype(np.float32)
        depth = z_l[sel].astype(np.float32)
        px, py = px_l[sel], py_l[sel]
        for dy in range(config.RENDER_SPLAT):
            for dx in range(config.RENDER_SPLAT):
                x = px + dx
                y = py + dy
                good = (x >= 0) & (x < rig.left.width) & (y >= 0) & (y < rig.left.height)
                gt_disp[y[good], x[good]] = disparity[good]
                gt_depth[y[good], x[good]] = depth[good]

    # Еталон має сенс лише там, де диспаратність додатна та в межах пошуку.
    gt_disp[(gt_disp <= 0.5) | (gt_disp >= config.SGBM_NUM_DISPARITIES - 1)] = 0.0
    gt_depth[gt_disp <= 0.0] = 0.0
    return gt_disp, gt_depth


def rectify(rig, points, left_view, right_view):
    """Ректифікує пару зображень, обрізає їх та формує еталонні карти."""
    K = rig.left.K
    D = np.zeros(5, dtype=np.float64)
    R_left, R_right = _map_rotation(rig)
    size = (rig.left.width, rig.left.height)

    map_lx, map_ly = cv2.initUndistortRectifyMap(K, D, R_left, K, size, cv2.CV_32FC1)
    map_rx, map_ry = cv2.initUndistortRectifyMap(K, D, R_right, K, size, cv2.CV_32FC1)

    left = cv2.remap(left_view.image, map_lx, map_ly, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT)
    right = cv2.remap(right_view.image, map_rx, map_ry, cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_CONSTANT)

    ones = np.ones((rig.left.height, rig.left.width), dtype=np.uint8) * 255
    valid_l = cv2.remap(ones, map_lx, map_ly, cv2.INTER_NEAREST,
                       borderMode=cv2.BORDER_CONSTANT) > 0
    valid_r = cv2.remap(ones, map_rx, map_ry, cv2.INTER_NEAREST,
                       borderMode=cv2.BORDER_CONSTANT) > 0
    valid = (valid_l & valid_r).astype(np.uint8) * 255
    x0, y0, w, h = cv2.boundingRect(valid)
    if w < 32 or h < 32:
        x0, y0, w, h = 0, 0, rig.left.width, rig.left.height

    gt_disp, gt_depth = _ground_truth(rig, points, R_left, R_right)
    left = left[y0:y0 + h, x0:x0 + w].copy()
    right = right[y0:y0 + h, x0:x0 + w].copy()
    gt_disp = gt_disp[y0:y0 + h, x0:x0 + w].copy()
    gt_depth = gt_depth[y0:y0 + h, x0:x0 + w].copy()

    baseline = float(np.linalg.norm(rig.right.C - rig.left.C))
    return RectifiedPair(
        left=left, right=right, gt_disparity=gt_disp, gt_depth=gt_depth,
        K=K, R_left=R_left, R_right=R_right, baseline=baseline,
        focal=float(K[0, 0]), offset=(x0, y0), full_size=size)


def epipolar_lines(rig, left_points, width=None, count=8):
    """
    Рівняння епіполярних ліній на правому зображенні для заданих точок
    лівого (до ректифікації) - для ілюстрації роботи ректифікації.
    """
    width = width or rig.right.width
    R, T = rig.relative_pose()
    K_l, K_r = rig.left.K, rig.right.K

    tx = np.array([[0.0, -T[2], T[1]],
                   [T[2], 0.0, -T[0]],
                   [-T[1], T[0], 0.0]])
    F = np.linalg.inv(K_r).T @ tx @ R @ np.linalg.inv(K_l)

    indices = np.linspace(0, len(left_points) - 1, count).astype(int)
    lines = []
    for point in np.asarray(left_points)[indices]:
        line = F @ np.array([point[0], point[1], 1.0])
        if abs(line[1]) < 1e-9:
            continue
        y_left = int(round((-line[2] - line[0] * 0) / line[1]))
        y_right = int(round((-line[2] - line[0] * (width - 1)) / line[1]))
        lines.append((point, (0, y_left), (width - 1, y_right)))
    return lines
