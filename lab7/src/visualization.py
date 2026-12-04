"""
Візуалізація результатів дослідження: шаблони класів, криві навчання,
матриця помилок, стійкість до шуму, вплив розміру прихованого шару та
приклади розпізнавання нових зображень.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["figure.dpi"] = 150


def _save(fig, filename):
    path = config.OUTPUT_DIR / filename
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"[PLOT] Збережено: {path.name}")
    return path


def plot_templates(prototypes):
    """Еталонні бінарні растри класів (навчальні шаблони)."""
    fig, axes = plt.subplots(1, len(prototypes), figsize=(12, 2.6))
    for ax, (name, image) in zip(np.atleast_1d(axes), prototypes.items()):
        ax.imshow(image, cmap="gray_r", vmin=0, vmax=1)
        ax.set_title(f"клас «{name}»", fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"Еталонні бінарні растри {config.RASTER_HEIGHT}×{config.RASTER_WIDTH} "
                 f"({config.N_CLASSES} класів)", fontsize=12)
    return _save(fig, "fig_templates.png")


def plot_architecture():
    """Структурна схема синтезованої нейромережі."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.axis("off")

    layers = [
        ("Вхід\n(растр)", config.N_INPUTS, 0),
        ("Прихований шар\nReLU", config.N_HIDDEN, 1),
        ("Вихід\nsoftmax", config.N_CLASSES, 2),
    ]
    xs = {0: 0.5, 1: 4.0, 2: 7.5}

    for title, count, idx in layers:
        x = xs[idx]
        shown = min(count, 6)
        y_positions = np.linspace(0.75, -0.75, shown)
        for y in y_positions:
            circle = plt.Circle((x, y), 0.16, facecolor="#e8eef8", edgecolor="#2b4a7d", lw=1.2)
            ax.add_patch(circle)
        ax.text(x, 1.0, title, ha="center", va="bottom", fontsize=10)
        ax.text(x, -1.05, f"n = {count}", ha="center", va="top", fontsize=10)

    for x_from, x_to in ((xs[0], xs[1]), (xs[1], xs[2])):
        for y_from in np.linspace(0.75, -0.75, min(6, config.N_INPUTS if x_from == xs[0] else config.N_HIDDEN)):
            for y_to in np.linspace(0.75, -0.75, min(6, config.N_HIDDEN if x_to == xs[1] else config.N_CLASSES)):
                ax.plot([x_from + 0.16, x_to - 0.16], [y_from, y_to],
                        color="#b9c6da", lw=0.5, zorder=0)

    ax.text(2.25, -1.05, f"W¹: {config.N_INPUTS}×{config.N_HIDDEN} + b¹",
            ha="center", va="top", fontsize=9, color="#2b4a7d")
    ax.text(5.75, -1.05, f"W²: {config.N_HIDDEN}×{config.N_CLASSES} + b²",
            ha="center", va="top", fontsize=9, color="#2b4a7d")
    ax.set_xlim(-0.4, 8.4)
    ax.set_ylim(-1.4, 1.35)
    ax.set_title("Структурна схема нейромережі ідентифікації символів", fontsize=12)
    return _save(fig, "fig_architecture.png")


def plot_training_curves(history):
    """Динаміка функції втрат і точності під час навчання."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    epochs = np.arange(1, len(history["loss"]) + 1)

    axes[0].plot(epochs, history["loss"], color="#c0392b", lw=1.6)
    axes[0].set_title("Динаміка функції втрат (cross-entropy + L2)")
    axes[0].set_xlabel("Епоха")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, np.array(history["train_acc"]) * 100, label="Train", lw=1.6)
    if history["val_acc"]:
        axes[1].plot(epochs, np.array(history["val_acc"]) * 100, label="Test", lw=1.6)
    axes[1].set_title("Точність ідентифікації за епохами")
    axes[1].set_xlabel("Епоха")
    axes[1].set_ylabel("Accuracy, %")
    axes[1].set_ylim(0, 102)
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    return _save(fig, "fig_training.png")


def plot_confusion(cm, class_names):
    """Матриця помилок на тестовій вибірці."""
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Розпізнаний клас")
    ax.set_ylabel("Істинний клас")
    ax.set_title("Матриця помилок (тестова вибірка)")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=10,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    return _save(fig, "fig_confusion.png")


def plot_robustness(levels, accuracies):
    """Залежність точності від рівня шуму тестових зображень."""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(levels, np.array(accuracies) * 100, "o-", lw=1.8, color="#27ae60")
    for level, acc in zip(levels, accuracies):
        ax.annotate(f"{acc * 100:.1f}%", (level, acc * 100), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=9)
    ax.set_xticks(list(levels))
    ax.set_title("Стійкість мережі до шуму тестових зображень")
    ax.set_xlabel("Кількість інвертованих пікселів на зображення")
    ax.set_ylabel("Accuracy, %")
    ax.grid(alpha=0.3)
    ax.set_ylim(0, 105)
    return _save(fig, "fig_robustness.png")


def plot_hidden_experiment(sizes, test_accuracies):
    """Вплив кількості нейронів прихованого шару на точність."""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar([str(s) for s in sizes], np.array(test_accuracies) * 100,
           color="#8e9fbf", edgecolor="#2b4a7d")
    for i, acc in enumerate(test_accuracies):
        ax.text(i, acc * 100 + 1, f"{acc * 100:.1f}%", ha="center", fontsize=9)
    ax.set_title("Вплив розміру прихованого шару на точність (Test)")
    ax.set_xlabel("Кількість нейронів прихованого шару")
    ax.set_ylabel("Accuracy, %")
    ax.set_ylim(0, 108)
    ax.grid(axis="y", alpha=0.3)
    return _save(fig, "fig_hidden.png")


def plot_demo(names, images, expected, predicted, probabilities, class_names):
    """Приклади розпізнавання нових зображень, яких не було у навчанні."""
    n = len(names)
    fig, axes = plt.subplots(1, n, figsize=(2.5 * n, 3.4))
    for ax, name, image, exp, pred, proba in zip(np.atleast_1d(axes), names, images,
                                                 expected, predicted, probabilities):
        ax.imshow(image.reshape(config.RASTER_HEIGHT, config.RASTER_WIDTH),
                  cmap="gray_r", vmin=0, vmax=1)
        color = "green" if exp == pred else "red"
        ax.set_title(f"«{class_names[pred]}»  p={proba * 100:.1f}%\n"
                     f"еталон: «{class_names[exp]}»", fontsize=9, color=color)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Розпізнавання нових зразків (не з навчальної вибірки)", fontsize=12)
    return _save(fig, "fig_demo.png")
