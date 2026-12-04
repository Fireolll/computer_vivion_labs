"""
Схеми архітектурного проектування для звіту:
- блок-схема алгоритму роботи програми;
- структурна схема програмного модуля (модулі та зв'язки);
- діаграма класів основних програмних сутностей.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle

import config

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["figure.dpi"] = 150

BOX_W = 3.6
BOX_H = 0.72


def _box(ax, x, y, text, shape="process", w=BOX_W, h=BOX_H, fontsize=9.3):
    if shape == "decision":
        points = [(x, y + h / 2), (x + w / 2, y), (x, y - h / 2), (x - w / 2, y)]
        ax.add_patch(Polygon(points, closed=True, facecolor="#fdf3d8",
                             edgecolor="#8a6d1f", lw=1.2))
    else:
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                    boxstyle="round,pad=0.02,rounding_size=0.1",
                                    facecolor="#e8eef8" if shape == "process" else "#dfe7f5",
                                    edgecolor="#2b4a7d", lw=1.2))
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize, linespacing=1.25)


def _arrow(ax, start, end, color="#2b4a7d", label=None, offset=(0.12, 0.0)):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.1,
                                shrinkA=0, shrinkB=0))
    if label:
        ax.text((start[0] + end[0]) / 2 + offset[0],
                (start[1] + end[1]) / 2 + offset[1], label, fontsize=7.5,
                color="#8a3b1f")


def make_flowchart():
    """Блок-схема алгоритму: цикл за параметрами стереопари."""
    fig, ax = plt.subplots(figsize=(8.9, 6.6))
    ax.axis("off")

    left_x, right_x = 1.85, 6.95
    ys = [5.45, 4.55, 3.65, 2.75, 1.85, 0.95, 0.05]

    left = [
        ("start", "Початок"),
        ("process", f"Синтез сцени (варіант {config.VARIANT}):\n"
                    f"площина, куб, сфера + текстури"),
        ("process", "Формування стереорига:\n"
                    f"база B, кут зведення a"),
        ("process", "Рендеринг лівого і правого\nканалів (splatting, z-буфер)"),
        ("process", "Ректифікація (stereoRectify),\nобрізання спільної області"),
        ("process", "Еталон: диспаратність і глибина\nза z-буфером обох камер"),
        ("process", "SGBM: диспаратність\nлівої та правої камер"),
    ]
    right = [
        ("process", "LRC-перевірка, фільтр\nспеклів, маска валідності"),
        ("process", "Глибина Z = fB/d,\nхмара точок (Q, PLY)"),
        ("process", "Метрики: покриття, RMSE,\nbad 1/2/4 px, RMSE глибини"),
        ("decision", "Є ще параметри\n(B, кут)?"),
        ("process", "Рисунки та звіт,\nresults.json"),
        ("start", "Кінець"),
    ]

    for idx, (shape, text) in enumerate(left):
        _box(ax, left_x, ys[idx], text, shape)
    for idx, (shape, text) in enumerate(right):
        y = ys[len(ys) - 1 - idx]
        _box(ax, right_x, y, text, shape)

    for idx in range(len(left) - 1):
        _arrow(ax, (left_x, ys[idx] - BOX_H / 2),
               (left_x, ys[idx + 1] + BOX_H / 2))
    _arrow(ax, (left_x + BOX_W / 2, ys[-1]), (right_x - BOX_W / 2, ys[-1]))
    for idx in range(len(right) - 1):
        _arrow(ax, (right_x, ys[len(ys) - 1 - idx] + BOX_H / 2),
               (right_x, ys[len(ys) - 2 - idx] - BOX_H / 2))

    decision_y = ys[3]
    _arrow(ax, (right_x, decision_y + BOX_H / 2),
           (right_x, ys[2] - BOX_H / 2), label="так",
           offset=(-0.5, 0.0))

    gap_x = 4.4
    ax.plot([right_x + BOX_W / 2, gap_x, gap_x, left_x + BOX_W / 2],
            [decision_y, decision_y, ys[-1], ys[-1]],
            color="#8a3b1f", lw=1.0, ls="--")
    ax.annotate("", xy=(left_x + BOX_W / 2, ys[-1]), xytext=(gap_x, ys[-1]),
                arrowprops=dict(arrowstyle="-|>", color="#8a3b1f", lw=1.0))
    ax.text(gap_x + 0.15, (decision_y + ys[-1]) / 2, "ні (наступний параметр)",
            rotation=90, fontsize=7.5, color="#8a3b1f", va="center")

    ax.set_xlim(0.0, 8.9)
    ax.set_ylim(-0.45, 6.0)
    ax.set_title("Блок-схема алгоритму 3D-реконструкції за стереопарою (ЛР № 8)",
                 fontsize=12)
    path = config.OUTPUT_DIR / "fig_flowchart.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"[PLOT] Збережено: {path.name}")
    return path


def make_module_scheme():
    """Структурна схема програмного модуля lab8_reconstruction/."""
    fig, ax = plt.subplots(figsize=(9.0, 5.8))
    ax.axis("off")

    def rect(x, y, w, h, text, face="#e8eef8", fontsize=9.2):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=face,
                               edgecolor="#2b4a7d", lw=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fontsize, linespacing=1.25)

    rect(0.15, 0.35, 2.45, 0.95, "config.py\n(параметри сцени,\nстереопари, SGBM)")
    rect(3.55, 3.15, 2.45, 0.85, "main.py\n(конвеєр, потоки,\nзвітність)")
    rect(0.15, 1.95, 2.45, 0.95, "src/scene.py\n(площина, куб, сфера;\nтекстури)")
    rect(0.15, 3.55, 2.45, 0.95, "src/texture.py\n(процедурні\nтекстури)")
    rect(0.15, 5.15, 2.45, 0.75, "src/camera.py\n(модель камери,\nрендеринг)")
    rect(3.55, 4.55, 2.45, 0.85, "src/stereo.py\n(стереориг:\nB, кут зведення)")
    rect(6.75, 5.15, 2.9, 0.75, "src/rectification.py\n(ректифікація, еталон)")
    rect(6.75, 3.85, 2.9, 0.95, "src/matching.py\n(SGBM, LRC,\nфільтр спеклів)")
    rect(6.75, 2.35, 2.9, 0.95, "src/reconstruction.py\n(Q, хмара точок,\nPLY)")
    rect(6.75, 0.85, 2.9, 0.95, "src/metrics.py\n(покриття, RMSE,\nbad-пікселі)")
    rect(3.55, 0.35, 2.95, 0.95, "src/visualization.py,\nsrc/diagrams.py\n(рисунки)")
    rect(3.55, 1.95, 2.95, 0.95, "output/\n(рисунки PNG, results.json,\nrun_log.txt, cloud.ply)",
         "#e6f2e6")

    def link(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color="#5a6b88", lw=1.0))

    link(2.6, 1.0, 3.55, 3.15)
    link(2.6, 2.4, 3.55, 3.25)
    link(2.6, 5.5, 3.55, 5.0)
    link(2.6, 4.0, 3.55, 4.7)
    link(2.6, 3.0, 3.55, 4.6)
    link(6.0, 3.55, 6.75, 5.5)
    link(6.0, 3.4, 6.75, 4.3)
    link(6.75, 3.85, 6.75, 3.3)
    link(6.75, 2.35, 6.75, 1.8)
    link(6.0, 3.2, 6.75, 1.3)
    link(6.75, 5.5, 6.75, 4.8)
    link(3.55, 3.15, 2.6, 2.4)
    link(6.75, 1.3, 6.5, 1.3)

    ax.set_xlim(0.0, 9.8)
    ax.set_ylim(0.1, 6.1)
    ax.set_title("Структурна схема програмного модуля lab8_reconstruction/",
                 fontsize=12)
    path = config.OUTPUT_DIR / "fig_modules.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"[PLOT] Збережено: {path.name}")
    return path


def make_class_diagram():
    """Діаграма класів основних сутностей проєкту (UML-подібна)."""
    fig, ax = plt.subplots(figsize=(9.6, 6.2))
    ax.axis("off")

    def klass(x, y, w, h, title, members, face="#eef2f9"):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=face,
                               edgecolor="#2b4a7d", lw=1.2))
        ax.plot([x, x + w], [y + h - 0.28, y + h - 0.28], color="#2b4a7d", lw=1.1)
        ax.text(x + w / 2, y + h - 0.14, title, ha="center", va="center",
                fontsize=10.5, weight="bold")
        ax.text(x + 0.08, y + h - 0.38, members, ha="left", va="top",
                fontsize=8.6, linespacing=1.3)

    klass(0.15, 3.9, 2.55, 1.85, "Texture",
          "data: ndarray\ntexture.tile()\nsample(u, v)")
    klass(0.15, 1.9, 2.55, 1.85, "Surface / Scene",
          "name: str\npoints: (N,3)\ncolors: (N,3)\nbuild_scene()")
    klass(0.15, 0.1, 2.55, 1.6, "Camera",
          "K: 3x3\nR_cw: 3x3\nC: (3,)\nproject(P) → u, v, z")

    klass(3.0, 3.9, 2.55, 1.85, "StereoRig",
          "baseline: float\nangle_deg: float\nleft, right: Camera\nrender() → views")
    klass(3.0, 1.9, 2.55, 1.85, "RectifiedPair",
          "left, right: image\ngt_disparity, gt_depth\nQ, R1, R2, P1, P2\nfocal, baseline")
    klass(3.0, 0.1, 2.55, 1.6, "Rectifier",
          "rectify() → pair\nepipolar_lines()")

    klass(5.85, 3.9, 2.55, 1.85, "DisparityResult",
          "disparity: (H,W)\nraw: (H,W)\nlrc, after_speckle\nseconds: float")
    klass(5.85, 1.9, 2.55, 1.85, "Matcher (SGBM)",
          "compute(left, right)\nlrc_check()\nremove_speckles()")
    klass(5.85, 0.1, 2.55, 1.6, "Reconstruction",
          "points, colors\nmask, depth\nreconstruct()\nwrite_ply()")

    klass(8.7, 3.9, 1.75, 1.85, "metrics",
          "evaluate()\nborder_mask()\nsummarize()")
    klass(8.7, 1.9, 1.75, 1.6, "visualization",
          "plot_scene()\nplot_pipeline()\nplot_sweep()")
    klass(8.7, 0.1, 1.75, 1.6, "diagrams",
          "flowchart()\nmodules()\nclasses()")

    def link(x1, y1, x2, y2, style="-|>"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle=style, color="#5a6b88", lw=1.0))

    link(2.7, 4.8, 3.0, 4.8)
    link(4.27, 3.9, 4.27, 3.75)
    link(4.27, 1.9, 4.27, 1.7)
    link(2.7, 2.8, 3.0, 2.8)
    link(5.55, 4.8, 5.85, 4.8)
    link(5.55, 2.8, 5.85, 2.8)
    link(5.85, 3.0, 5.85, 3.75)
    link(7.12, 1.9, 7.12, 1.7)
    link(8.4, 2.8, 8.7, 2.8)
    link(8.4, 1.0, 8.7, 1.0)
    link(8.4, 4.6, 8.7, 4.6)

    ax.set_xlim(0.0, 10.6)
    ax.set_ylim(0.0, 5.95)
    ax.set_title("Діаграма класів проєкту 3D-реконструкції", fontsize=12)
    path = config.OUTPUT_DIR / "fig_classes.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"[PLOT] Збережено: {path.name}")
    return path
