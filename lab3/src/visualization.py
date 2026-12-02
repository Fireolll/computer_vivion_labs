"""Модуль візуалізації контурів, гістограм яскравості та зведеної панелі 2x3."""
import os
from typing import Dict, List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np

CONTOUR_PALETTE_BGR: List[Tuple[int, int, int]] = [
    (219, 152, 52),
    (113, 204, 46),
    (182, 89, 155),
    (34, 126, 230),
    (60, 76, 231),
    (156, 188, 26),
]


def draw_detections(bgr: np.ndarray, buildings: List[Dict]) -> np.ndarray:
    """Наносить векторні контури, bounding boxes та порядкові номери будівель."""
    annotated = bgr.copy()
    for idx, bld in enumerate(buildings, start=1):
        color = CONTOUR_PALETTE_BGR[(idx - 1) % len(CONTOUR_PALETTE_BGR)]
        x, y, w, h = bld["bbox"]
        cv2.drawContours(annotated, [bld["contour"]], -1, color, 2)
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 255, 255), 1)
        label = f"#{idx}"
        pos = (x + 4, max(y + 16, 16))
        cv2.putText(annotated, label, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(annotated, label, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return annotated


def save_outputs_and_panel(
    output_dir: str,
    raw_bgr: np.ndarray,
    gray_before: np.ndarray,
    gray_after: np.ndarray,
    filtered_bgr: np.ndarray,
    seg_mask: np.ndarray,
    morph_mask: np.ndarray,
    annotated_bgr: np.ndarray,
    buildings: List[Dict],
) -> str:
    """Зберігає проміжні зображення у output/ та формує зведену панель 2x3."""
    os.makedirs(output_dir, exist_ok=True)
    cv2.imwrite(os.path.join(output_dir, "1_original.png"), raw_bgr)
    cv2.imwrite(os.path.join(output_dir, "2_enhanced_filtered.png"), filtered_bgr)
    cv2.imwrite(os.path.join(output_dir, "3_segmented_mask.png"), seg_mask)
    cv2.imwrite(os.path.join(output_dir, "4_morph_mask.png"), morph_mask)
    cv2.imwrite(os.path.join(output_dir, "5_detected_buildings.png"), annotated_bgr)

    fig, axes = plt.subplots(2, 3, figsize=(18, 10), dpi=150)
    fig.suptitle(
        f"ЛР №3: Автоматизований підрахунок будівель (Кампус КПІ) — Виявлено об'єктів: {len(buildings)}",
        fontsize=15,
        fontweight="bold",
    )

    axes[0, 0].imshow(cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title("1. Оригінальне зображення")
    axes[0, 0].axis("off")

    hist_before = cv2.calcHist([gray_before], [0], None, [256], [0, 256]).ravel()
    hist_after = cv2.calcHist([gray_after], [0], None, [256], [0, 256]).ravel()
    axes[0, 1].plot(hist_before, color="#7f8c8d", alpha=0.8, label="До корекції (Raw)")
    axes[0, 1].plot(hist_after, color="#2980b9", linewidth=1.8, label="Після CLAHE + Bilateral")
    axes[0, 1].fill_between(range(256), hist_after, color="#2980b9", alpha=0.2)
    axes[0, 1].set_title("2. Гістограми яскравості (до / після)")
    axes[0, 1].set_xlabel("Інтенсивність пікселя [0..255]")
    axes[0, 1].set_ylabel("Кількість пікселів")
    axes[0, 1].legend(loc="upper right", fontsize=9)
    axes[0, 1].grid(alpha=0.3)

    axes[0, 2].imshow(cv2.cvtColor(filtered_bgr, cv2.COLOR_BGR2RGB))
    axes[0, 2].set_title("3. CLAHE + Гамма + Bilateral Filter")
    axes[0, 2].axis("off")

    axes[1, 0].imshow(seg_mask, cmap="gray")
    axes[1, 0].set_title("4. Сегментація (HSV + Otsu + Adaptive)")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(morph_mask, cmap="gray")
    axes[1, 1].set_title("5. Морфологія + Watershed")
    axes[1, 1].axis("off")

    axes[1, 2].imshow(cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB))
    axes[1, 2].set_title(f"6. Векторизація та підрахунок: {len(buildings)} будівель")
    axes[1, 2].axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    panel_path = os.path.join(output_dir, "summary_panel.png")
    plt.savefig(panel_path, bbox_inches="tight")
    plt.close(fig)
    return panel_path
