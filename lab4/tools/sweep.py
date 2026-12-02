"""R&D-дослідження чутливості: перебір фільтрів, ratio (0.70/0.75/0.80), SIFT vs ORB."""
import csv
import os
import sys

import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.config import PipelineConfig
from src.features import build_detector, detect
from src.io_utils import load_image
from src.matching import match_descriptors, ransac_homography
from src.metrics import compute_pid, mean_reprojection_error
from src.preprocess import preprocess
from src.roi_utils import load_roi
from src.validation import independent_reprojection_error


def run_sweep():
    base = PipelineConfig()
    os.makedirs(base.output_dir, exist_ok=True)
    roi = load_roi(base.roi_path)
    if roi is None:
        print(f"Помилка: файл {base.roi_path} не знайдено. Спершу запустіть tools/select_roi.py")
        sys.exit(1)

    img1 = load_image(base.landsat_path, base.max_width)
    img2 = load_image(base.bing_path, base.max_width)

    experiments = [
        ("SIFT | Базовий (ratio=0.80, WB+CLAHE+Blur)", PipelineConfig(detector="SIFT", ratio=0.80)),
        ("SIFT | Без Blur", PipelineConfig(detector="SIFT", use_bing_blur=False)),
        ("SIFT | Без CLAHE", PipelineConfig(detector="SIFT", use_clahe=False)),
        ("SIFT | Без White Balance", PipelineConfig(detector="SIFT", use_white_balance=False)),
        ("SIFT | Без фільтрів", PipelineConfig(detector="SIFT", use_white_balance=False, use_clahe=False, use_bing_blur=False)),
        ("SIFT | ratio=0.70", PipelineConfig(detector="SIFT", ratio=0.70)),
        ("SIFT | ratio=0.75", PipelineConfig(detector="SIFT", ratio=0.75)),
        ("SIFT | ratio=0.80, mutual=False", PipelineConfig(detector="SIFT", ratio=0.80, mutual_check=False)),
        ("SIFT | thr=5.0 px", PipelineConfig(detector="SIFT", ransac_thr=5.0)),
        ("ORB  | Повний (WB+CLAHE+Blur)", PipelineConfig(detector="ORB")),
    ]

    rows = []
    for label, cfg in experiments:
        g1 = preprocess(img1, cfg, is_highres=False)
        g2 = preprocess(img2, cfg, is_highres=True)
        det = build_detector(cfg)
        kp1, des1 = detect(det, g1)
        kp2, des2 = detect(det, g2)
        good = match_descriptors(des1, des2, cfg, kp1=kp1, kp2=kp2)
        H, inliers = ransac_homography(kp1, kp2, good, cfg.ransac_thr)
        pid = compute_pid(kp1, kp2, good, inliers, roi)
        reproj = mean_reprojection_error(kp1, kp2, inliers, H)
        ctrl_err = independent_reprojection_error(cfg.control_points_path, H)

        rows.append({
            "experiment": label,
            "detector": cfg.detector,
            "n_good": len(good),
            "n_inliers": len(inliers),
            "n_good_roi": pid["n_good_roi"],
            "n_inliers_roi": pid["n_inliers_roi"],
            "p_id": pid["p_id"],
            "mean_reproj_px": round(reproj, 3) if reproj is not None else "",
            "control_reproj_px": round(ctrl_err, 3) if ctrl_err is not None else "",
        })

    csv_path = os.path.join(base.output_dir, "sensitivity.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Двопанельний графік чутливості (P_id + контрольна похибка)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5), dpi=150, sharey=True)
    labels = [r["experiment"] for r in rows][::-1]
    pids = [r["p_id"] for r in rows][::-1]
    ctrls = [r["control_reproj_px"] if r["control_reproj_px"] != "" else 0.0 for r in rows][::-1]

    colors1 = ["#2980b9" if p >= 0.9 else "#7f8c8d" for p in pids]
    bars1 = ax1.barh(labels, pids, color=colors1)
    ax1.axvline(0.9, color="#e74c3c", linestyle="--", linewidth=1.5, label="Поріг P_id = 0.9")
    ax1.set_xlim(0, 1.15)
    ax1.set_xlabel("Ймовірність ідентифікації P_id")
    ax1.set_title("Ймовірність ідентифікації (P_id)")
    for bar, val in zip(bars1, pids):
        ax1.text(val + 0.02, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=8.5)
    ax1.legend(loc="lower right", fontsize=8.5)
    ax1.grid(axis="x", alpha=0.3)

    # Логарифмічна шкала або обмеження для наочності похибки (бо без Blur > 200 px)
    colors2 = ["#27ae60" if c <= 5.0 else "#c0392b" for c in ctrls]
    bars2 = ax2.barh(labels, ctrls, color=colors2)
    ax2.set_xscale("log")
    ax2.set_xlim(0.5, 600)
    ax2.set_xlabel("Контрольна похибка, px (лог. шкала)")
    ax2.set_title("Незалежна похибка на контрольних точках")
    for bar, val in zip(bars2, ctrls):
        ax2.text(val * 1.12, bar.get_y() + bar.get_height() / 2, f"{val:.2f} px", va="center", fontsize=8.5)
    ax2.grid(axis="x", alpha=0.3)

    fig.suptitle("Аналіз чутливості параметрів конвеєра (ЛР № 4)", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plot_path = os.path.join(base.output_dir, "sensitivity_plot.png")
    plt.savefig(plot_path)
    plt.close(fig)

    print(f"[OK] Таблицю збережено у {csv_path}")
    print(f"[OK] Графік збережено у {plot_path}")
    for r in rows:
        print(f"{r['experiment']:<44} | good={r['n_good']:2d} | inl={r['n_inliers']:2d} | roi={r['n_inliers_roi']:2d}/{r['n_good_roi']:2d} | P_id={r['p_id']:.3f} | ctrl_err={r['control_reproj_px']}")


if __name__ == "__main__":
    run_sweep()
