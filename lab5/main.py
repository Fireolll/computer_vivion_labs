
import csv
import json
import os
import sys
import cv2
from dataclasses import asdict

from src.config import PipelineConfig
from src.features import build_detector, detect
from src.io_utils import load_image, save_image
from src.matching import dbscan_filter_matches, match_descriptors, ransac_homography
from src.metrics import compute_pid, mean_reprojection_error
from src.preprocess import preprocess, preprocess_color
from src.roi_utils import load_roi
from src.segmentation_ml import (evaluate_k_sweep, filter_matches_by_mask,
                                 mask_iou_with_roi, segment_landcover_kmeans)
from src.validation import independent_reprojection_error
from src.visualization import (save_kmeans_visualization, save_lr5_analysis_plot,
                               save_mask_overlay, save_matches)

COMPARISON_FIELDS = [
    "mode",
    "n_input_matches",
    "n_after_mask",
    "n_after_dbscan",
    "n_inliers",
    "n_good_roi",
    "n_inliers_roi",
    "p_id",
    "mean_reproj_px",
    "control_reproj_px",
]


def _evaluate(label, matches, n_mask, n_dbscan, kp1, kp2, cfg, roi):
    """RANSAC-гомографія та метрики для одного режиму фільтрації збігів."""
    H, inliers = ransac_homography(kp1, kp2, matches, cfg.ransac_thr)
    pid = compute_pid(kp1, kp2, matches, inliers, roi)
    reproj = mean_reprojection_error(kp1, kp2, inliers, H)
    ctrl = independent_reprojection_error(cfg.control_points_path, H)
    return {
        "label": label,
        "matches": matches,
        "H": H,
        "inliers": inliers,
        "row": {
            "mode": label,
            "n_input_matches": len(matches),
            "n_after_mask": n_mask,
            "n_after_dbscan": n_dbscan,
            "n_inliers": len(inliers),
            "n_good_roi": pid["n_good_roi"],
            "n_inliers_roi": pid["n_inliers_roi"],
            "p_id": pid["p_id"],
            "mean_reproj_px": round(reproj, 3) if reproj is not None else None,
            "control_reproj_px": round(ctrl, 3) if ctrl is not None else None,
        },
    }


def run(cfg: PipelineConfig):
    os.makedirs(cfg.output_dir, exist_ok=True)

    roi = load_roi(cfg.roi_path)
    if roi is None:
        print(f"Помилка: файл {cfg.roi_path} не знайдено. Спершу запустіть tools/select_roi.py")
        sys.exit(1)

    print("[1/7] Завантаження зображень")
    img1 = load_image(cfg.landsat_path, cfg.max_width)
    img2 = load_image(cfg.bing_path, cfg.max_width)

    print("[2/7] Препроцесинг та корекція кольору")
    color1 = preprocess_color(img1, cfg)
    g1 = preprocess(img1, cfg, is_highres=False)
    g2 = preprocess(img2, cfg, is_highres=True)
    save_image(os.path.join(cfg.output_dir, "preprocessed_landsat.png"), g1)
    save_image(os.path.join(cfg.output_dir, "preprocessed_bing.png"), g2)

    print("[3/7] Виділення особливих точок (" + cfg.detector + ")")
    det = build_detector(cfg)
    kp1, des1 = detect(det, g1)
    kp2, des2 = detect(det, g2)
    print(f"  Landsat: {len(kp1)} точок | Bing: {len(kp2)} точок")

    print("[4/7] Зіставлення дескрипторів (one-to-one)")
    good = match_descriptors(des1, des2, cfg, kp1=kp1, kp2=kp2)
    print(f"  Якісних матчів: {len(good)}")

    print("[5/7] K-Means сегментація поверхні (ML)")
    k_sweep = evaluate_k_sweep(
        color1,
        k_values=cfg.kmeans_k_sweep,
        attempts=cfg.kmeans_attempts,
        morph_size=cfg.kmeans_morph_size,
        max_pixels_per_cluster=cfg.kmeans_max_pixels_per_cluster,
    )
    for row in k_sweep:
        sil = row["silhouette"]
        dbi = row["davies_bouldin"]
        sil_txt = f"{sil:.3f}" if sil is not None else "n/a"
        dbi_txt = f"{dbi:.3f}" if dbi is not None else "n/a"
        ratio = row["building_mask_ratio"] * 100
        print(f"  K={row['k']}: Silhouette={sil_txt} | Davies-Bouldin={dbi_txt}"
              f" | маска забудови={ratio:.1f}%")

    seg = segment_landcover_kmeans(
        color1,
        k=cfg.kmeans_k,
        attempts=cfg.kmeans_attempts,
        morph_size=cfg.kmeans_morph_size,
        max_pixels_per_cluster=cfg.kmeans_max_pixels_per_cluster,
    )
    building_idx = int(seg["building_idx"])
    mask = seg["mask"]
    iou = mask_iou_with_roi(mask, roi.get("img1"))
    sil_chosen = seg["silhouette"]
    dbi_chosen = seg["davies_bouldin"]
    print(f"  Обране K={cfg.kmeans_k} | кластер забудови #{building_idx}"
          f" | Silhouette={sil_chosen} | Davies-Bouldin={dbi_chosen}")
    print(f"  IoU(K-Means маска, ручний ROI) = {iou}")
    print(f"  Маска забудови = {seg['building_mask_ratio'] * 100:.1f}% кадру")

    print("[6/7] Порівняння режимів ЛР № 4 та ЛР № 5")
    # Режим 1 — базова лінія ЛР № 4 (без ML-фільтрації)
    res_lr4 = _evaluate("ЛР № 4 (ручний ROI)", list(good), None, None, kp1, kp2, cfg, roi)

    # Підготовка маски для відбору збігів (із дилатацією, якщо задано в config.py)
    match_mask = mask
    if getattr(cfg, "kmeans_mask_dilate_px", 0) >= 3:
        d_px = int(cfg.kmeans_mask_dilate_px)
        k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d_px, d_px))
        match_mask = cv2.dilate(mask, k_dil)

    # Режим 2 — K-Means маска кластера забудови
    matches_km = filter_matches_by_mask(good, kp1, kp2, match_mask)
    res_km = _evaluate("ЛР № 5 (K-Means маска)", matches_km,
                       len(matches_km), None, kp1, kp2, cfg, roi)

    # Режим 3 — DBSCAN на всіх якісних збігах ДО фільтрації за маскою -> K-Means маска
    eps_px = cfg.dbscan_eps_factor * float(max(img2.shape[:2]))
    good_db = dbscan_filter_matches(good, kp2, eps_px, cfg.dbscan_min_samples)
    matches_db = filter_matches_by_mask(good_db, kp1, kp2, match_mask)
    res_db = _evaluate("ЛР № 5 (DBSCAN + K-Means)", matches_db,
                       len(matches_db), len(good_db), kp1, kp2, cfg, roi)
    print(f"  DBSCAN (до маски): eps={eps_px:.1f} px ({cfg.dbscan_eps_factor} x max(H, W) Bing),"
          f" min_samples={cfg.dbscan_min_samples},"
          f" відсіяно {len(good) - len(good_db)} збігів із {len(good)}")

    comparison = [res_lr4["row"], res_km["row"], res_db["row"]]

    print("[7/7] Збереження артефактів")
    csv_path = os.path.join(cfg.output_dir, "comparison_lr4_vs_lr5.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COMPARISON_FIELDS)
        writer.writeheader()
        writer.writerows(comparison)

    save_matches(img1, kp1, img2, kp2, res_lr4["matches"],
                 os.path.join(cfg.output_dir, "matches_lr4_baseline.png"), roi=roi)
    save_matches(img1, kp1, img2, kp2, res_km["matches"],
                 os.path.join(cfg.output_dir, "matches_lr5_kmeans.png"), roi=roi)
    save_matches(img1, kp1, img2, kp2, res_db["inliers"],
                 os.path.join(cfg.output_dir, "matches_lr5_kmeans_dbscan_inliers.png"), roi=roi)

    save_mask_overlay(color1, mask, os.path.join(cfg.output_dir, "mask_building_overlay.png"),
                      roi_polygon=roi.get("img1"),
                      title=f"K-Means кластер забудови (K={cfg.kmeans_k}) та ручний ROI")
    save_kmeans_visualization(color1, seg, os.path.join(cfg.output_dir, "kmeans_segmentation.png"),
                              roi=roi, iou=iou)
    save_lr5_analysis_plot(k_sweep, comparison,
                           os.path.join(cfg.output_dir, "lr5_analysis.png"),
                           chosen_k=cfg.kmeans_k)

    report = {
        "config": asdict(cfg),
        "n_kp_landsat": len(kp1),
        "n_kp_bing": len(kp2),
        "kmeans": {
            "k": int(seg["k"]),
            "building_idx": building_idx,
            "silhouette": sil_chosen,
            "davies_bouldin": dbi_chosen,
            "building_mask_ratio": seg["building_mask_ratio"],
            "iou_with_manual_roi": iou,
            "k_sweep": k_sweep,
            "profiles": seg["profiles"],
        },
        "dbscan": {
            "eps_px": round(eps_px, 2),
            "eps_basis": "dbscan_eps_factor * max(висота, ширина) знімка Bing",
            "min_samples": cfg.dbscan_min_samples,
            "n_removed": len(good) - len(good_db),
        },
        "comparison": comparison,
    }
    with open(os.path.join(cfg.output_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n=== РЕЗУЛЬТАТИ (ЛР № 5) ===")
    for row in comparison:
        ctrl = row["control_reproj_px"]
        print(f"  {row['mode']:<28} | матчів={row['n_input_matches']:3d}"
              f" | інлаєрів={row['n_inliers']:3d}"
              f" | P_id={row['p_id']:.3f}"
              f" | ctrl_err={ctrl if ctrl is not None else 'n/a'}")
    print("\n[OK] Результати збережено в " + cfg.output_dir + "/")
    return report


if __name__ == "__main__":
    run(PipelineConfig())
