import json
import os
import sys
from dataclasses import asdict

from src.config import PipelineConfig
from src.features import build_detector, detect
from src.io_utils import load_image, save_image
from src.matching import match_descriptors, ransac_homography
from src.metrics import compute_pid, mean_reprojection_error
from src.preprocess import preprocess
from src.roi_utils import load_roi
from src.validation import independent_reprojection_error
from src.visualization import save_matches


def run(cfg: PipelineConfig):
    os.makedirs(cfg.output_dir, exist_ok=True)

    roi = load_roi(cfg.roi_path)
    if roi is None:
        print(f"Помилка: файл {cfg.roi_path} не знайдено. Спершу запустіть tools/select_roi.py")
        sys.exit(1)

    print("[1/6] Завантаження зображень")
    img1 = load_image(cfg.landsat_path, cfg.max_width)
    img2 = load_image(cfg.bing_path, cfg.max_width)

    print("[2/6] Препроцесинг та корекція кольору")
    g1 = preprocess(img1, cfg, is_highres=False)
    g2 = preprocess(img2, cfg, is_highres=True)
    save_image(os.path.join(cfg.output_dir, "preprocessed_landsat.png"), g1)
    save_image(os.path.join(cfg.output_dir, "preprocessed_bing.png"), g2)

    print("[3/6] Виділення особливих точок (" + cfg.detector + ")")
    det = build_detector(cfg)
    kp1, des1 = detect(det, g1)
    kp2, des2 = detect(det, g2)
    print("  Landsat: " + str(len(kp1)) + " точок | Bing: " + str(len(kp2)) + " точок")

    print("[4/6] Зіставлення дескрипторів (one-to-one)")
    good = match_descriptors(des1, des2, cfg, kp1=kp1, kp2=kp2)
    print("  Якісних матчів: " + str(len(good)))

    print("[5/6] RANSAC-гомографія")
    H, inliers = ransac_homography(kp1, kp2, good, cfg.ransac_thr)
    print("  Інлаєрів: " + str(len(inliers)))

    print("[6/6] Розрахунок метрик та незалежна валідація")
    pid = compute_pid(kp1, kp2, good, inliers, roi)
    err = mean_reprojection_error(kp1, kp2, inliers, H)
    ctrl_err = independent_reprojection_error(cfg.control_points_path, H)

    report = {
        "config": asdict(cfg),
        "n_kp_landsat": len(kp1),
        "n_kp_bing": len(kp2),
        "n_good": len(good),
        "n_inliers": len(inliers),
        "n_good_roi": pid["n_good_roi"],
        "n_inliers_roi": pid["n_inliers_roi"],
        "p_id": pid["p_id"],
        "mean_reproj_px": round(err, 3) if err is not None else None,
        "control_reproj_px": round(ctrl_err, 3) if ctrl_err is not None else None,
        "homography": H.tolist() if H is not None else None,
    }
    with open(os.path.join(cfg.output_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    save_matches(img1, kp1, img2, kp2, good, os.path.join(cfg.output_dir, "matches_all_good.png"), roi=roi)
    save_matches(img1, kp1, img2, kp2, inliers, os.path.join(cfg.output_dir, "matches_inliers.png"), roi=roi)

    print("\n=== РЕЗУЛЬТАТИ ===")
    for k, v in report.items():
        if k not in ("homography", "config"):
            print("  " + k + ": " + str(v))
    print("\n[OK] Результати збережено в " + cfg.output_dir + "/")
    return report


if __name__ == "__main__":
    run(PipelineConfig())
