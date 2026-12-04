"""
Побудова схем архітектурного проектування для звіту:
- блок-схема алгоритму роботи скрипта;
- структурна схема програмного модуля (модулі та зв'язки між ними).
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Polygon
import numpy as np

import config

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["figure.dpi"] = 150

BOX_W = 3.6
BOX_H = 0.78


def _box(ax, x, y, text, shape="process", w=BOX_W, h=BOX_H, fontsize=8.5):
    """Малює вузол блок-схеми: процес, термінатор або рішення."""
    if shape == "decision":
        points = [(x, y + h / 2), (x + w / 2, y), (x, y - h / 2), (x - w / 2, y)]
        patch = Polygon(points, closed=True, facecolor="#fdf3d8",
                        edgecolor="#8a6d1f", lw=1.2)
        ax.add_patch(patch)
    else:
        patch = FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                               boxstyle="round,pad=0.02,rounding_size=0.12",
                               facecolor="#e8eef8" if shape == "process" else "#dfe7f5",
                               edgecolor="#2b4a7d", lw=1.2)
        ax.add_patch(patch)
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize, linespacing=1.3)


def _arrow(ax, start, end, label=None, label_offset=(0.12, 0.0)):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle="-|>", color="#2b4a7d", lw=1.1,
                                shrinkA=0, shrinkB=0))
    if label:
        ax.text((start[0] + end[0]) / 2 + label_offset[0],
                (start[1] + end[1]) / 2 + label_offset[1], label,
                fontsize=8, color="#8a3b1f")


def make_flowchart():
    """Блок-схема алгоритму роботи скрипта (два стовпці, цикл навчання)."""
    fig, ax = plt.subplots(figsize=(9.2, 6.4))
    ax.axis("off")

    left_x, right_x = 1.9, 7.3
    ys = [5.1, 4.0, 2.9, 1.8, 0.7, -0.4]

    nodes = {}

    # лівий стовпець (згори вниз)
    left = [
        ("start", "Початок"),
        ("process", f"Формування еталонних бітмап\n{config.N_CLASSES} спецзнаків "
                    f"у растрі {config.RASTER_HEIGHT}×{config.RASTER_WIDTH}"),
        ("process", f"Аугментація: зсув ±{config.MAX_SHIFT} px,\n"
                    f"шум 0–{config.MAX_NOISE_PIXELS} px → пул варіантів"),
        ("process", "Стратифікований поділ\n"
                    f"Train / Test ({int(config.TRAIN_RATIO * 100)} / "
                    f"{100 - int(config.TRAIN_RATIO * 100)})"),
        ("process", f"Ініціалізація W¹ ({config.N_INPUTS}×{config.N_HIDDEN}),\n"
                    f"W² ({config.N_HIDDEN}×{config.N_CLASSES}) — схема Хе"),
        ("process", "Прямий прохід:\nz¹ = xW¹+b¹, a¹ = ReLU(z¹)"),
    ]
    # правий стовпець (знизу вгору)
    right = [
        ("process", "z² = a¹W²+b²,\nŷ = softmax(z²)"),
        ("process", "Втрати L = крос-ентропія + L2"),
        ("process", "Зворотний прохід (backprop):\nδ² = ŷ − y, δ¹ = (δ²W²ᵀ)⊙1[z¹>0]"),
        ("decision", f"Епоха < {config.EPOCHS}?"),
        ("process", "Оцінка на Test: accuracy,\nматриця помилок, P/R/F1"),
        ("start", "Розпізнавання нових зразків\n(argmax ŷ) → Кінець"),
    ]

    for idx, (shape, text) in enumerate(left):
        _box(ax, left_x, ys[idx], text, shape)
        nodes[idx + 1] = (left_x, ys[idx])

    for idx, (shape, text) in enumerate(right):
        y = ys[len(ys) - 1 - idx]
        _box(ax, right_x, y, text, shape)
        nodes[len(left) + idx + 1] = (right_x, y)

    for idx in range(len(left) - 1):
        _arrow(ax, (left_x, ys[idx] - BOX_H / 2), (left_x, ys[idx + 1] + BOX_H / 2))

    _arrow(ax, (left_x + BOX_W / 2, ys[-1]), (right_x - BOX_W / 2, ys[-1]))

    for idx in range(len(right) - 1):
        bottom = ys[len(ys) - 1 - idx]
        top = ys[len(ys) - 2 - idx]
        _arrow(ax, (right_x, bottom + BOX_H / 2), (right_x, top - BOX_H / 2))

    decision_y = ys[2]
    _arrow(ax, (right_x, decision_y - BOX_H / 2),
           (right_x, ys[1] + BOX_H / 2), label="так", label_offset=(-0.45, 0.0))

    # петля повернення до прямого проходу (проміжок між стовпцями)
    gap_x = 4.55
    ax.plot([right_x - BOX_W / 2, gap_x, gap_x, left_x + BOX_W / 2],
            [decision_y, decision_y, ys[-1], ys[-1]],
            color="#8a3b1f", lw=1.0, ls="--")
    ax.annotate("", xy=(left_x + BOX_W / 2, ys[-1]),
                xytext=(gap_x, ys[-1]),
                arrowprops=dict(arrowstyle="-|>", color="#8a3b1f", lw=1.0))
    ax.text(gap_x + 0.12, (decision_y + ys[-1]) / 2, "ні (нова епоха)",
            rotation=90, fontsize=8, color="#8a3b1f", va="center")

    ax.set_xlim(0.0, 9.2)
    ax.set_ylim(-1.0, 5.8)
    ax.set_title("Блок-схема алгоритму ідентифікації спецзнаків (ЛР № 7)", fontsize=11)
    path = config.OUTPUT_DIR / "fig_flowchart.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"[PLOT] Збережено: {path.name}")
    return path


def make_module_scheme():
    """Структурна схема програмного модуля lab7_ann/."""
    fig, ax = plt.subplots(figsize=(9.6, 5.6))
    ax.axis("off")

    def rect(x, y, w, h, text, face="#e8eef8", fontsize=8.5):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=face,
                               edgecolor="#2b4a7d", lw=1.2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize)

    rect(0.2, 0.2, 2.3, 0.9, "config.py\n(растр, класи,\nгіперпараметри)", "#fdf3d8")
    rect(3.4, 2.1, 2.2, 0.85, "main.py\n(конвеєр обчислень)", "#dfe7f5")
    rect(3.4, 0.2, 2.2, 0.9, "src/dataset.py\n(шаблони, аугментація,\nTrain/Test)", "#e8eef8")
    rect(6.4, 2.1, 2.6, 0.85, "src/network.py\n(RawNeuralNetwork:\nforward / backward / train)",
         "#e8eef8")
    rect(6.4, 0.2, 2.6, 0.9, "src/metrics.py\n(accuracy, матриця\nпомилок, P/R/F1, Хеммінг)",
         "#e8eef8")
    rect(3.4, 3.6, 2.2, 0.85, "src/visualization.py\n(криві, матриця помилок,\nдемонстрації)",
         "#e8eef8")
    rect(0.2, 3.6, 2.3, 0.85, "src/diagrams.py\n(блок-схема,\nсхема модулів)", "#e8eef8")
    rect(6.4, 3.6, 2.6, 0.85, "output/\n(PNG-рисунки,\nresults.json)", "#e6f2e6")

    def link(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color="#5a6b88", lw=1.0))

    link(2.5, 1.1, 3.4, 2.2)      # config → main
    link(3.4, 2.5, 2.5, 3.6)      # main → diagrams
    link(4.5, 2.1, 4.5, 1.1)      # main → dataset
    link(5.6, 2.5, 6.4, 2.5)      # main → network
    link(5.6, 3.0, 6.4, 3.6)      # main → output
    link(5.6, 2.2, 6.4, 1.1)      # main → metrics
    link(4.5, 3.6, 4.5, 3.0)      # visualization → main
    link(6.4, 1.1, 6.4, 2.1)      # metrics → network

    ax.set_xlim(0, 9.4)
    ax.set_ylim(0, 4.8)
    ax.set_title("Структурна схема програмного модуля lab7_ann/", fontsize=11)
    path = config.OUTPUT_DIR / "fig_modules.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"[PLOT] Збережено: {path.name}")
    return path
