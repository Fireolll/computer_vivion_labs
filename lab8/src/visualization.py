"""
Візуалізація результатів: сцена, стереопара, ректифікація, конвеєр
обробки, хмара точок та залежності якості від параметрів стереопари.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config
from src import rectification

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["figure.dpi"] = 150
plt.rcParams.update({"font.size": 10.5, "axes.titlesize": 10.5,
                     "axes.labelsize": 10, "xtick.labelsize": 9,
                     "ytick.labelsize": 9})


def _save(fig, filename):
    path = config.OUTPUT_DIR / filename
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"[PLOT] Збережено: {path.name}")
    return path


def _equal_axes(ax, points, margin=0.01):
    center = (points.max(axis=0) + points.min(axis=0)) / 2.0
    radius = float((points.max(axis=0) - points.min(axis=0)).max()) / 2.0 + margin
    ax.set_xlim(center[0] - radius, center[0] + radius)
    ax.set_ylim(center[1] - radius, center[1] + radius)
    ax.set_zlim(max(0.0, center[2] - radius), center[2] + radius)


def plot_scene(scene):
    """Самостійно обраний об'єкт: текстурована сцена (площина, куб, сфера)."""
    step = max(1, scene.n_points // 45000)
    points = scene.points[::step]
    colors = scene.colors[::step].astype(np.float64) / 255.0

    views = ((18, -70, "вигляд спереду-збоку"),
             (30, -145, "вигляд ззаду-збоку"),
             (78, -90, "вигляд згори"))
    fig = plt.figure(figsize=(9.8, 3.7))
    for idx, (elev, azim, title) in enumerate(views, start=1):
        ax = fig.add_subplot(1, 3, idx, projection="3d")
        ax.scatter(points[:, 0], points[:, 1], points[:, 2], c=colors,
                   s=0.45, marker=".", linewidths=0)
        _equal_axes(ax, points)
        ax.set_xlabel("X, м", labelpad=-2)
        ax.set_ylabel("Y, м", labelpad=-2)
        ax.set_zlabel("Z, м", labelpad=-2)
        ax.set_title(title, fontsize=10.5)
        ax.view_init(elev=elev, azim=azim)
        ax.tick_params(labelsize=8)
    fig.suptitle(f"Синтезована сцена (варіант {config.VARIANT}): "
                 f"площина, куб, сфера; {scene.n_points:,} точок", fontsize=11.5)
    return _save(fig, "fig_scene.png")


def plot_stereo_pair(left, right, gt_disparity):
    """Зображення лівого та правого каналів і еталонна диспаратність."""
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.3))
    axes[0].imshow(left)
    axes[0].set_title("лівий канал стереопари", fontsize=10.5)
    axes[1].imshow(right)
    axes[1].set_title("правий канал стереопари", fontsize=10.5)
    masked = np.ma.masked_where(gt_disparity <= 0, gt_disparity)
    image = axes[2].imshow(masked, cmap="magma")
    axes[2].set_title("еталонна диспаратність (ground truth)", fontsize=10.5)
    colorbar = fig.colorbar(image, ax=axes[2], fraction=0.046, pad=0.04)
    colorbar.set_label("d, px", fontsize=9)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fmt = ", ".join(f"{v}°" for v in config.CONVERGENCE_DEG)
    fig.suptitle(f"Стереопара: B = {config.REFERENCE_BASELINE * 1000:.0f} мм, "
                 f"кут зведення = {config.REFERENCE_ANGLE:g}° "
                 f"(дослід: {fmt})", fontsize=11.5)
    return _save(fig, "fig_stereo_pair.png")


def _epipolar_points(left):
    height, width = left.shape[:2]
    xs = np.linspace(0.12 * width, 0.88 * width, 7)
    ys = np.linspace(0.12 * height, 0.88 * height, 7)
    return np.column_stack([xs, ys[::-1]])


def plot_rectification(rig, left_view, right_view, rectified):
    """Епіполярні лінії до та після ректифікації стереопари."""
    points = _epipolar_points(left_view.image)
    lines = rectification.epipolar_lines(rig, points, right_view.image.shape[1])
    colors = plt.cm.tab10(np.linspace(0, 1, max(1, len(lines))))

    fig, axes = plt.subplots(2, 2, figsize=(9.6, 7.0))
    axes[0, 0].imshow(left_view.image)
    axes[0, 0].set_title("лівий канал (до ректифікації)", fontsize=10)
    for (point, _, _), color in zip(lines, colors):
        axes[0, 0].plot(point[0], point[1], "o", ms=5, color=color)

    axes[0, 1].imshow(right_view.image)
    axes[0, 1].set_title("правий канал: епіполярні лінії", fontsize=10)
    for (_, start, end), color in zip(lines, colors):
        axes[0, 1].plot([start[0], end[0]], [start[1], end[1]], lw=1.0, color=color)

    axes[1, 0].imshow(rectified.left)
    axes[1, 0].set_title("лівий канал (після ректифікації)", fontsize=10)
    axes[1, 1].imshow(rectified.right)
    axes[1, 1].set_title("правий канал (після ректифікації)", fontsize=10)
    rows = np.linspace(18, rectified.left.shape[0] - 18, 9)
    for row, color in zip(rows, plt.cm.tab10(np.linspace(0, 1, 9))):
        axes[1, 0].axhline(row, color=color, lw=0.9)
        axes[1, 1].axhline(row, color=color, lw=0.9)

    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"Робота ректифікації: епіполярні лінії до та після "
                 f"(B = {rig.baseline * 1000:.0f} мм, "
                 f"кут = {rig.angle_deg:g}°)", fontsize=11.5)
    return _save(fig, "fig_rectification.png")


def plot_pipeline(rectified, disparity, reconstruction):
    """Основні карти конвеєра: пара, диспаратність, глибина, хмара."""
    gt = np.ma.masked_where(rectified.gt_disparity <= 0, rectified.gt_disparity)
    pred = np.ma.masked_where(disparity <= 0, disparity)
    depth = np.ma.masked_where(reconstruction.depth <= 0, reconstruction.depth)
    both = (disparity > 0) & (rectified.gt_disparity > 0)
    error = np.ma.masked_where(~both, np.abs(disparity - rectified.gt_disparity))

    fig, axes = plt.subplots(2, 3, figsize=(10.8, 6.0))
    panels = (
        (rectified.left, "ліве ректифіковане зображення", None, None),
        (rectified.right, "праве ректифіковане зображення", None, None),
        (pred, "SGBM-диспаратність (спектри + медіана)", "magma", "d, px"),
        (gt, "еталонна диспаратність", "magma", "d, px"),
        (depth, "відновлена глибина Z = fB/d", "viridis", "Z, м"),
        (error, "похибка диспаратності |d − d_ет|", "inferno", "px"),
    )
    for ax, (image, title, cmap, label) in zip(axes.ravel(), panels):
        if cmap is None:
            ax.imshow(image)
        else:
            shown = ax.imshow(image, cmap=cmap)
            colorbar = fig.colorbar(shown, ax=ax, fraction=0.046, pad=0.03)
            colorbar.set_label(label, fontsize=8.5)
            colorbar.ax.tick_params(labelsize=8)
        ax.set_title(title, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"Конвеєр 3D-реконструкції (B = "
                 f"{config.REFERENCE_BASELINE * 1000:.0f} мм, "
                 f"кут = {config.REFERENCE_ANGLE:g}°)", fontsize=11.5)
    return _save(fig, "fig_pipeline.png")


def plot_sweep(rows, x_key, x_label, title, filename):
    """Залежність точності реконструкції від параметра стереопари."""
    x_values = [row[x_key] for row in rows]
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 6.2))

    panels = (
        (0, 0, "rmse_disp", "RMSE диспаратності, px", "#c0392b"),
        (0, 1, "bad_1px", "частка поганих пікселів (1 px), %", "#8e44ad"),
        (1, 0, "rmse_depth_mm", "RMSE глибини, мм", "#1f6f3f"),
        (1, 1, "coverage", "покриття еталонних пікселів, %", "#1f4e79"),
    )
    for row_idx, col_idx, key, label, color in panels:
        ax = axes[row_idx, col_idx]
        values = np.array([item[key] for item in rows], dtype=np.float64)
        if key in ("bad_1px", "coverage"):
            values = values * 100.0
        ax.plot(x_values, values, "o-", color=color, lw=1.8, ms=5)
        for x, value in zip(x_values, values):
            ax.annotate(f"{value:.2f}", (x, value), textcoords="offset points",
                        xytext=(0, 8), ha="center", fontsize=8.5)
        ax.set_xlabel(x_label)
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
        ax.margins(y=0.15)

    fig.suptitle(title, fontsize=11.5)
    return _save(fig, filename)


def plot_cloud(points, colors):
    """Хмара точок, відновлена за ректифікованою стереопарою."""
    if points.shape[0] == 0:
        raise ValueError("Порожня хмара точок")
    step = max(1, points.shape[0] // 60000)
    sample = points[::step]
    rgb = colors[::step].astype(np.float64) / 255.0

    views = ((12, -80, "вигляд спереду"), (28, -135, "ізометричний вигляд"),
             (80, -90, "вигляд згори"))
    fig = plt.figure(figsize=(9.8, 3.7))
    for idx, (elev, azim, title) in enumerate(views, start=1):
        ax = fig.add_subplot(1, 3, idx, projection="3d")
        ax.scatter(sample[:, 0], sample[:, 1], sample[:, 2], c=rgb, s=0.45,
                   marker=".", linewidths=0)
        _equal_axes(ax, sample)
        ax.set_xlabel("X, м", labelpad=-2)
        ax.set_ylabel("Y, м", labelpad=-2)
        ax.set_zlabel("Z, м", labelpad=-2)
        ax.set_title(title, fontsize=10.5)
        ax.view_init(elev=elev, azim=azim)
        ax.tick_params(labelsize=8)
    fig.suptitle(f"Відновлена хмара точок ({points.shape[0]:,} точок, "
                 f"voxel = {config.VOXEL_SIZE_M * 1000:.1f} мм)", fontsize=11.5)
    return _save(fig, "fig_cloud.png")
