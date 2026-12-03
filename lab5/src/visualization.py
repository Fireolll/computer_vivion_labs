import os
from typing import Dict, List, Optional, Sequence

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save_matches(img1, kp1, img2, kp2, matches, path, roi=None):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if not matches:
        return

    vis1 = img1.copy()
    vis2 = img2.copy()

    if roi is not None:
        if roi.get("img1"):
            cv2.polylines(vis1, [np.array(roi["img1"], dtype=np.int32)], True, (0, 255, 0), 2)
        if roi.get("img2"):
            cv2.polylines(vis2, [np.array(roi["img2"], dtype=np.int32)], True, (0, 255, 0), 2)

    out = cv2.drawMatches(
        vis1, kp1, vis2, kp2, matches, None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    cv2.imwrite(path, out)


def save_mask_overlay(img_bgr: np.ndarray, mask: np.ndarray, path: str,
                       roi_polygon: Optional[Sequence[Sequence[float]]] = None,
                       title: str = "K-Means mask (building)") -> None:
    """Накладає маску кластера забудови поверх оригіналу."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    overlay = img_bgr.copy()
    color = np.zeros_like(img_bgr)
    color[:, :, 2] = 255
    m = mask > 0
    overlay[m] = cv2.addWeighted(img_bgr[m].reshape(-1, 1, 3), 0.55,
                                 color[m].reshape(-1, 1, 3), 0.45, 0).reshape(-1, 3)

    if roi_polygon is not None and len(roi_polygon) >= 3:
        cv2.polylines(overlay, [np.array(roi_polygon, dtype=np.int32)], True, (0, 255, 0), 2)

    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    ax.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
    ax.set_title(title, fontsize=11)
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(path)
    plt.close(fig)


def save_kmeans_visualization(img_bgr: np.ndarray, seg: Dict[str, object], path: str,
                              roi: Optional[Dict[str, Sequence[Sequence[float]]]] = None,
                              iou: Optional[float] = None) -> None:
    """Карта всіх K кластерів + маска кластера забудови поверх оригіналу."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    k = int(seg["k"])                       # type: ignore[arg-type]
    cluster_map = seg["cluster_map"]        # type: ignore[index]
    mask = seg["mask"]                      # type: ignore[index]
    silhouette = seg["silhouette"]          # type: ignore[index]
    dbi = seg["davies_bouldin"]             # type: ignore[index]
    building_idx = int(seg["building_idx"])  # type: ignore[arg-type]
    profiles = seg["profiles"]              # type: ignore[index]

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.4), dpi=150)

    ax = axes[0]
    ax.imshow(cv2.cvtColor(cluster_map, cv2.COLOR_BGR2RGB))  # type: ignore[arg-type]
    sil_txt = f"{silhouette:.3f}" if silhouette is not None else "n/a"
    dbi_txt = f"{dbi:.3f}" if dbi is not None else "n/a"
    ax.set_title(f"K-Means (K={k})\nSilhouette Score = {sil_txt} | Davies-Bouldin = {dbi_txt}",
                 fontsize=10)
    ax.axis("off")

    ax = axes[1]
    ax.imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    red = np.zeros_like(img_bgr)
    red[:, :, 2] = 255
    m = mask > 0                                        # type: ignore[operator]
    blended = cv2.addWeighted(img_bgr, 0.6, red, 0.4, 0)
    ax.imshow(np.dstack([np.where(m, blended[:, :, c], img_bgr[:, :, c]) for c in range(3)]))
    ratio = float(seg.get("building_mask_ratio", 0.0))
    ax.set_title(f"Кластер забудови #{building_idx} поверх оригіналу\n"
                 f"площа маски = {ratio * 100:.1f}% кадру", fontsize=10)
    ax.axis("off")

    ax = axes[2]
    ax.imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)  # type: ignore[arg-type]
    for c in contours:
        ax.plot(np.append(c[:, 0, 0], c[0, 0, 0]), np.append(c[:, 0, 1], c[0, 0, 1]),
                color="#e74c3c", linewidth=1.2)
    if roi is not None and roi.get("img1"):
        poly = np.array(roi["img1"], dtype=float)
        ax.plot(np.append(poly[:, 0], poly[0, 0]), np.append(poly[:, 1], poly[0, 1]),
                color="#2ecc71", linewidth=1.6, label="ручний ROI (ЛР № 4)")
        ax.legend(loc="lower right", fontsize=8.5)
    iou_txt = f"{iou:.3f}" if iou is not None else "n/a"
    ax.set_title(f"K-Means маска vs ручний ROI\nIoU = {iou_txt}", fontsize=10)
    ax.axis("off")

    lines = []
    for p in profiles:                                   # type: ignore[union-attr]
        lines.append(
            f"#{int(p['cluster'])}: {p['share'] * 100:4.1f}%  "
            f"L={p['mean_L']:5.1f}  Tex={p['mean_texture']:5.1f}  ExG={p['mean_ExG']:+6.1f}"
        )
    fig.text(0.01, 0.01, " | ".join(lines), fontsize=7.8, color="#34495e")

    fig.suptitle("ЛР № 5: K-Means сегментація земного покриву (Landsat)", fontsize=12,
                 fontweight="bold")
    plt.tight_layout(rect=[0, 0.05, 1, 0.93])
    plt.savefig(path)
    plt.close(fig)


def save_lr5_analysis_plot(k_sweep: List[Dict[str, object]],
                           comparison: List[Dict[str, object]],
                           path: str, chosen_k: int,
                           silhouette_threshold: float = 0.4) -> None:
    """Двопанельний графік: Silhouette(K) та порівняння режимів ЛР № 4 / ЛР № 5."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    ks = [int(r["k"]) for r in k_sweep]                        # type: ignore[arg-type]
    sils = [r["silhouette"] if r["silhouette"] is not None else np.nan for r in k_sweep]
    dbis = [r["davies_bouldin"] if r["davies_bouldin"] is not None else np.nan for r in k_sweep]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.6), dpi=150)

    # --- Панель 1: Silhouette(K) та Davies-Bouldin(K)
    ax1.plot(ks, sils, "-o", color="#2980b9", linewidth=2, label="Silhouette Score")
    ax1.axhline(silhouette_threshold, color="#e74c3c", linestyle="--", linewidth=1.3,
                label=f"поріг {silhouette_threshold:.1f}")
    chosen_sil = next((r["silhouette"] for r in k_sweep if int(r["k"]) == chosen_k), None)
    if chosen_sil is not None:
        ax1.plot([chosen_k], [chosen_sil], "o", markersize=11, markerfacecolor="none",
                 markeredgecolor="#27ae60", markeredgewidth=2.4,
                 label=f"обране K={chosen_k}")
    for k, s in zip(ks, sils):
        if np.isfinite(s):
            ax1.annotate(f"{s:.3f}", (k, s), textcoords="offset points", xytext=(0, 9),
                         ha="center", fontsize=8)
    ax1.set_xlabel("Кількість кластерів K")
    ax1.set_ylabel("Silhouette Score")
    ax1.set_xticks(ks)
    ax1.grid(alpha=0.3)
    ax1.set_title("Обґрунтування вибору K: Silhouette(K)")

    ax1b = ax1.twinx()
    ax1b.plot(ks, dbis, "--s", color="#8e44ad", linewidth=1.6, label="Davies-Bouldin Index")
    ax1b.set_ylabel("Davies-Bouldin Index (менше — краще)", color="#8e44ad")
    ax1b.tick_params(axis="y", colors="#8e44ad")

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1b.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=8.2)

    # --- Панель 2: P_id та контрольна похибка за режимами
    labels = [str(r["mode"]) for r in comparison]                # type: ignore[arg-type]
    short = [s.replace("ЛР № 5 (", "").replace(")", "").replace("ЛР № 4 ", "ЛР4 ") for s in labels]
    pids = [float(r["p_id"]) for r in comparison]
    ctrls = [float(r["control_reproj_px"]) if r["control_reproj_px"] is not None else np.nan
             for r in comparison]

    colors = ["#95a5a6", "#2980b9", "#27ae60"][:len(pids)]
    bars = ax2.bar(range(len(pids)), pids, color=colors, width=0.55)
    ax2.set_xticks(range(len(pids)))
    ax2.set_xticklabels(short, fontsize=9)
    ax2.set_ylabel("Ймовірність ідентифікації P_id", color="#2c3e50")
    ax2.set_ylim(0, 1.15)
    ax2.axhline(0.9, color="#e74c3c", linestyle="--", linewidth=1.2, label="поріг P_id = 0.9")
    for b, v in zip(bars, pids):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", fontsize=9)
    ax2.grid(axis="y", alpha=0.3)

    ax2b = ax2.twinx()
    xs = [b.get_x() + b.get_width() / 2 for b in bars]
    ax2b.plot(xs, ctrls, "-o", color="#c0392b", linewidth=1.8, markersize=7,
              label="контрольна похибка")
    ax2b.set_ylabel("Контрольна похибка на data/control_points.json, px", color="#c0392b")
    ax2b.tick_params(axis="y", colors="#c0392b")
    finite_ctrl = [c for c in ctrls if np.isfinite(c)]
    if finite_ctrl:
        ax2b.set_ylim(0, max(finite_ctrl) * 1.35)
    for x, v in zip(xs, ctrls):
        if np.isfinite(v):
            ax2b.annotate(f"{v:.2f} px", (x, v), textcoords="offset points", xytext=(0, 7),
                          ha="center", fontsize=8.2, color="#c0392b")

    h2a, l2a = ax2.get_legend_handles_labels()
    h2b, l2b = ax2b.get_legend_handles_labels()
    ax2.legend(h2a + h2b, l2a + l2b, loc="lower left", fontsize=8.2)
    ax2.set_title("Порівняння режимів ЛР № 4 та ЛР № 5")

    fig.suptitle("ЛР № 5: аналіз ML-сегментації та її впливу на ідентифікацію",
                 fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(path)
    plt.close(fig)
