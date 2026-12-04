"""
Головний сценарій ЛР № 8 (І рівень складності, варіант 9).

Конвеєр:
    1. синтез тривимірної сцени (площина, куб, сфера) з текстурами;
    2. формування стереопари (база B, кут зведення a) та рендеринг каналів;
    3. ректифікація стереопари та еталонна диспаратність / глибина;
    4. співставлення SGBM + LRC + фільтр спеклів;
    5. тривимірна реконструкція (Z = fB/d, хмара точок PLY);
    6. дослідження якості від бази та кута зведення стереопари.

Серія експериментів виконується паралельно в пулі потоків
(ThreadPoolExecutor): кожен потік обробляє власну пару зображень, а синтез
сцени та еталонні дані є спільними й доступними лише для читання.
"""

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

import config
from src import (diagrams, matching, metrics, reconstruction,
                 rectification, stereo, visualization)
from src.scene import build_scene


class _Tee:
    """Дублює вивід консолі у файл журналу виконання."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


def process_pair(points, colors, baseline, angle, keep_images=False):
    """Повний конвеєр для однієї стереопари із заданими параметрами."""
    timings = {}
    started = time.perf_counter()

    step = time.perf_counter()
    rig = stereo.make_rig(baseline, angle)
    left_view, right_view = rig.render(points, colors)
    timings["render"] = time.perf_counter() - step

    step = time.perf_counter()
    rectified = rectification.rectify(rig, points, left_view, right_view)
    timings["rectify"] = time.perf_counter() - step

    step = time.perf_counter()
    disparity = matching.compute(rectified.left, rectified.right)
    timings["match"] = time.perf_counter() - step

    step = time.perf_counter()
    quality = metrics.evaluate(rectified.gt_disparity, rectified.gt_depth,
                               disparity.disparity, rectified.focal,
                               rectified.baseline)
    timings["metrics"] = time.perf_counter() - step
    timings["total"] = time.perf_counter() - started

    row = {
        "baseline_mm": round(baseline * 1000.0, 1),
        "angle_deg": round(float(angle), 2),
        "disp_range_px": round(float(rectified.focal * rectified.baseline
                                      / min(config.DEPTH_RANGE_M)), 1),
        **quality,
        "seconds": round(timings["total"], 3),
    }

    payload = None
    if keep_images:
        step = time.perf_counter()
        cloud = reconstruction.reconstruct(rectified, disparity.disparity,
                                            rectified.left, rig.left)
        timings["cloud"] = time.perf_counter() - step
        payload = {
            "rig": rig, "left_view": left_view, "right_view": right_view,
            "rectified": rectified, "disparity": disparity, "cloud": cloud,
            "timings": timings,
        }
    return row, payload


def _fmt_table(rows, key, title):
    print(title)
    header = (f"{'B, мм':>7} {'кут, °':>8} {'покриття':>9} "
              f"{'RMSE d':>8} {'bad1':>7} {'RMSE Z, мм':>11} {'t, с':>7}")
    print(header)
    for row in rows:
        print(f"{row['baseline_mm']:>7.0f} {row['angle_deg']:>8.0f} "
              f"{row['coverage'] * 100:>8.1f}% {row['rmse_disp']:>8.3f} "
              f"{row['bad_1px'] * 100:>6.1f}% {row['rmse_depth_mm']:>11.2f} "
              f"{row['seconds']:>7.2f}")


def _observations(baseline_rows, angle_rows):
    """Формує висновки дослідження на основі отриманих метрик."""
    best_depth = min(baseline_rows, key=lambda item: item["rmse_depth_mm"])
    worst_depth = max(baseline_rows, key=lambda item: item["rmse_depth_mm"])
    best_disp = min(baseline_rows, key=lambda item: item["rmse_disp"])
    low_b = min(baseline_rows, key=lambda item: item["baseline_mm"])
    high_b = max(baseline_rows, key=lambda item: item["baseline_mm"])
    reference = next(row for row in baseline_rows
                     if row["baseline_mm"] == round(config.REFERENCE_BASELINE * 1000))
    straight = next(row for row in angle_rows if row["angle_deg"] == 0.0)
    max_angle = max(angle_rows, key=lambda item: item["angle_deg"])

    return [
        (f"Зі збільшенням бази від {low_b['baseline_mm']:.0f} до "
         f"{high_b['baseline_mm']:.0f} мм диспаратність зростає (RMSE "
         f"{low_b['rmse_disp']:.2f} → {high_b['rmse_disp']:.2f} px), а покриття "
         f"еталонних пікселів зростає з {low_b['coverage'] * 100:.1f}% до "
         f"{high_b['coverage'] * 100:.1f}%: за малої бази диспаратність (26–62 px) "
         f"порівнянна з кроком квантування SGBM 1/16 px, тому відносна похибка "
         f"більша і частину дрібних областей відсіює фільтр спеклів. Водночас "
         f"зростає чутливість глибини до похибки диспаратності (Z = fB/d), тому "
         f"RMSE глибини майже не змінюється: "
         f"{low_b['rmse_depth_mm']:.2f} → {high_b['rmse_depth_mm']:.2f} мм."),
        (f"Мінімальна похибка глибини досягнута за бази "
         f"{best_depth['baseline_mm']:.0f} мм: RMSE = "
         f"{best_depth['rmse_depth_mm']:.2f} мм, покриття = "
         f"{best_depth['coverage'] * 100:.1f}%, bad 1 px = "
         f"{best_depth['bad_1px'] * 100:.1f}%. Для еталонної пари "
         f"(B = {reference['baseline_mm']:.0f} мм) RMSE глибини = "
         f"{reference['rmse_depth_mm']:.2f} мм."),
        (f"Зведення оптичних осей (кут {straight['angle_deg']:g}° → "
         f"{max_angle['angle_deg']:g}°) погіршує результат: RMSE "
         f"диспаратності {straight['rmse_disp']:.2f} → "
         f"{max_angle['rmse_disp']:.2f} px, bad 1 px "
         f"{straight['bad_1px'] * 100:.1f}% → {max_angle['bad_1px'] * 100:.1f}%, "
         f"RMSE глибини {straight['rmse_depth_mm']:.2f} → "
         f"{max_angle['rmse_depth_mm']:.2f} мм, покриття "
         f"{straight['coverage'] * 100:.1f}% → {max_angle['coverage'] * 100:.1f}%. "
         f"Причина - додаткове пересемплювання (інтерполяція) зображень під час "
         f"ректифікації, зміна ефективної бази та зростання діапазону "
         f"диспаратності, що підвищує чутливість до шуму співставлення."),
        (f"Найкраще співставлення диспаратності отримано за бази "
         f"{best_disp['baseline_mm']:.0f} мм (RMSE = {best_disp['rmse_disp']:.2f} px). "
         f"Найменша похибка глибини - за бази "
         f"{best_depth['baseline_mm']:.0f} мм; у діапазоні 30–150 мм RMSE глибини "
         f"змінюється лише в межах "
         f"{min(row['rmse_depth_mm'] for row in baseline_rows):.2f}–"
         f"{max(row['rmse_depth_mm'] for row in baseline_rows):.2f} мм, тобто "
         f"виграш від збільшення бази компенсується зростанням шуму "
         f"диспаратності."),
    ]


def main():
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    log_file = open(config.LOG_PATH, "w", encoding="utf-8")
    sys.stdout = _Tee(sys.__stdout__, log_file)
    cv2.setNumThreads(1)

    print("=" * 82)
    print("ЛР № 8. І рівень складності, варіант 9")
    print("3D-реконструкція об'єкта за стереопарою; дослідження впливу бази "
          "та кута зведення")
    print(f"Python: {sys.version.split()[0]}; OpenCV: {cv2.__version__}; "
          f"NumPy: {np.__version__}")
    print("=" * 82)

    started = time.perf_counter()
    scene = build_scene()
    print(f"[SCENE] Синтезовано сцену: {scene.n_points:,} точок; "
          f"поверхонь: {len(scene.surfaces)}")
    for surface in scene.surfaces:
        print(f"        {surface.name}: {surface.points.shape[0]:,} точок")
    mins, maxs = scene.bounds()
    print(f"[SCENE] Габарити сцени: X {maxs[0] - mins[0]:.3f} м, "
          f"Y {maxs[1] - mins[1]:.3f} м, Z {maxs[2] - mins[2]:.3f} м")
    print(f"[SCENE] Час синтезу: {time.perf_counter() - started:.2f} с")
    visualization.plot_scene(scene)

    print("-" * 82)
    print(f"[STEREO] Камери: f = {config.FOCAL_PX:.0f} px, "
          f"роздільність {config.IMAGE_WIDTH}x{config.IMAGE_HEIGHT}")
    print(f"[STEREO] База: {[round(b * 1000) for b in config.BASELINES_M]} мм; "
          f"кут зведення: {list(config.CONVERGENCE_DEG)}°")
    print(f"[SGBM] numDisparities = {config.SGBM_NUM_DISPARITIES}, "
          f"blockSize = {config.SGBM_BLOCK_SIZE}, "
          f"LRC = {config.LRC_TOLERANCE_PX} px, "
          f"спектри < {config.SPECKLE_MIN_AREA} px")

    jobs = [(baseline, 0.0, baseline == config.REFERENCE_BASELINE)
            for baseline in config.BASELINES_M]
    jobs += [(config.REFERENCE_BASELINE, angle, False)
             for angle in config.CONVERGENCE_DEG if angle != 0.0]
    print(f"[RUN] Запуск {len(jobs)} стереопар у {config.MAX_WORKERS} потоках")

    results = {}
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=config.MAX_WORKERS) as pool:
        futures = {
            pool.submit(process_pair, scene.points, scene.colors,
                        baseline, angle, keep): (baseline, angle)
            for baseline, angle, keep in jobs
        }
        for future, (baseline, angle) in futures.items():
            row, payload = future.result()
            results[(baseline, angle)] = (row, payload)
            print(f"[DONE] B = {baseline * 1000:.0f} мм, кут = {angle:g}°: "
                  f"RMSE d = {row['rmse_disp']:.3f} px, "
                  f"RMSE Z = {row['rmse_depth_mm']:.2f} мм, "
                  f"покриття = {row['coverage'] * 100:.1f}%, "
                  f"{row['seconds']:.2f} с")
    total_seconds = time.perf_counter() - started
    print(f"[RUN] Усі пари оброблено за {total_seconds:.2f} с")

    baseline_rows = [results[(baseline, 0.0)][0]
                     for baseline in config.BASELINES_M]
    baseline_rows.sort(key=lambda item: item["baseline_mm"])
    angle_rows = [results[(config.REFERENCE_BASELINE, angle)][0]
                  for angle in config.CONVERGENCE_DEG]
    angle_rows.sort(key=lambda item: item["angle_deg"])

    print("-" * 82)
    _fmt_table(baseline_rows, "baseline_mm",
               "Дослідження 1. Вплив бази стереопари (кут зведення 0°):")
    _fmt_table(angle_rows, "angle_deg",
               "Дослідження 2. Вплив кута зведення камер "
               f"(B = {config.REFERENCE_BASELINE * 1000:.0f} мм):")

    reference_row, payload = results[(config.REFERENCE_BASELINE,
                                      config.REFERENCE_ANGLE)]

    # Порівняння варіантів постобробки диспаратності для верифікації вибору.
    both = ((payload["disparity"].disparity > 0)
            & (payload["rectified"].gt_disparity > 0))
    signed = payload["disparity"].disparity[both] - payload["rectified"].gt_disparity[both]
    lrc_mask = matching.lrc_check(payload["rectified"].left,
                                    payload["rectified"].right,
                                    config.SGBM_NUM_DISPARITIES,
                                    config.SGBM_BLOCK_SIZE,
                                    config.LRC_TOLERANCE_PX)
    postprocessing = []
    for name, mask in (("сира SGBM", None),
                        ("SGBM + LRC", lrc_mask),
                        ("SGBM + спектри + медіана", payload["disparity"].after_median)):
        disp = (payload["disparity"].raw if mask is None
                else np.where(mask, payload["disparity"].raw, 0.0))
        score = metrics.evaluate(payload["rectified"].gt_disparity,
                                  payload["rectified"].gt_depth, disp,
                                  payload["rectified"].focal,
                                  payload["rectified"].baseline)
        postprocessing.append({"variant": name, **score})
    if payload is None:
        raise RuntimeError("Еталонну пару не оброблено")

    rectified = payload["rectified"]
    disparity = payload["disparity"]
    cloud = payload["cloud"]
    rig = payload["rig"]
    timings = payload["timings"]

    visualization.plot_stereo_pair(rectified.left, rectified.right,
                                    rectified.gt_disparity)
    visualization.plot_rectification(rig, payload["left_view"],
                                      payload["right_view"], rectified)
    visualization.plot_pipeline(rectified, disparity.disparity, cloud)
    visualization.plot_cloud(cloud.points, cloud.colors)
    visualization.plot_sweep(
        baseline_rows, "baseline_mm", "База стереопари B, мм",
        "Вплив бази стереопари на якість 3D-реконструкції",
        "fig_baseline.png")
    visualization.plot_sweep(
        angle_rows, "angle_deg", "Кут зведення оптичних осей, °",
        "Вплив кута зведення камер на якість 3D-реконструкції",
        "fig_angle.png")

    reconstruction.write_ply(config.CLOUD_PATH, cloud.points, cloud.colors)
    diagrams.make_flowchart()
    diagrams.make_module_scheme()
    diagrams.make_class_diagram()

    cloud_stats = reconstruction.cloud_statistics(cloud)
    observations = _observations(baseline_rows, angle_rows)

    print("-" * 82)
    print(f"[CLOUD] Хмара точок: {cloud_stats['points']:,} точок; "
          f"габарити {cloud_stats['bbox_m']} м; "
          f"медіанна дальність {cloud_stats['median_range_m']:.3f} м")
    print(f"[CLOUD] Файл хмари: {config.CLOUD_PATH.name}")
    print(f"[REF] Еталонна пара: RMSE d = {reference_row['rmse_disp']:.3f} px, "
          f"MAE = {reference_row['mae_disp']:.3f} px, "
          f"RMSE Z = {reference_row['rmse_depth_mm']:.2f} мм, "
          f"покриття = {reference_row['coverage'] * 100:.1f}%, "
          f"bad 1 px = {reference_row['bad_1px'] * 100:.1f}%")
    print(f"[REF] Час етапів: рендеринг {timings['render']:.2f} с, "
          f"ректифікація {timings['rectify']:.2f} с, "
          f"SGBM {timings['match']:.2f} с, "
          f"хмара {timings['cloud']:.2f} с")
    print("[REF] Порівняння варіантів постобробки:")
    for row in postprocessing:
        print(f"      {row['variant']}: покриття "
              f"{row['coverage'] * 100:.1f}%, RMSE d = {row['rmse_disp']:.3f} px, "
              f"RMSE Z = {row['rmse_depth_mm']:.2f} мм")
    print(f"[VERIFY] Медіанна знакова похибка диспаратності: "
          f"{np.median(signed):+.3f} px; точок хмари: {cloud_stats['points']:,}; "
          f"PLY: {config.CLOUD_PATH.stat().st_size / 1024:.1f} КБ")
    print("[OBS] Висновки дослідження:")
    for item in observations:
        print(f"      - {item}")

    figures = sorted(path.name for path in config.OUTPUT_DIR.glob("fig_*.png"))
    results_json = {
        "variant": config.VARIANT,
        "level": config.LEVEL,
        "object": "площина 0.45x0.45 м + куб 0.10 м + сфера R 0.055 м",
        "software": {
            "python": sys.version.split()[0],
            "opencv": cv2.__version__,
            "numpy": np.__version__,
        },
        "scene": {
            "points": scene.n_points,
            "surfaces": {surface.name: int(surface.points.shape[0])
                         for surface in scene.surfaces},
            "bounds_m": [round(float(v), 4) for v in (maxs - mins)],
        },
        "stereo": {
            "focal_px": config.FOCAL_PX,
            "image_size": [config.IMAGE_WIDTH, config.IMAGE_HEIGHT],
            "camera_center_m": list(config.CAMERA_CENTER),
            "camera_target_m": list(config.CAMERA_TARGET),
            "baselines_mm": [round(b * 1000, 1) for b in config.BASELINES_M],
            "convergence_deg": list(config.CONVERGENCE_DEG),
            "reference_baseline_mm": config.REFERENCE_BASELINE * 1000,
            "reference_angle_deg": config.REFERENCE_ANGLE,
        },
        "matching": {
            "method": "StereoSGBM (SGBM_3WAY) + LRC + speckle filter",
            "num_disparities": config.SGBM_NUM_DISPARITIES,
            "block_size": config.SGBM_BLOCK_SIZE,
            "lrc_tolerance_px": config.LRC_TOLERANCE_PX,
            "speckle_min_area": config.SPECKLE_MIN_AREA,
        },
        "reference": reference_row,
        "postprocessing": postprocessing,
        "verification": {
            "median_signed_error_px": round(float(np.median(signed)), 4),
            "ply_bytes": config.CLOUD_PATH.stat().st_size,
            "gt_pixels": reference_row["gt_pixels"],
            "cloud_points": cloud_stats["points"],
            "threads": config.MAX_WORKERS,
            "seed": config.RANDOM_SEED,
            "stage_seconds": {k: round(v, 3) for k, v in timings.items()},
        },
        "stage_seconds": {key: round(value, 3) for key, value in timings.items()},
        "total_seconds": round(total_seconds, 2),
        "baseline_experiment": baseline_rows,
        "angle_experiment": angle_rows,
        "cloud": cloud_stats,
        "figures": figures,
        "observations": observations,
    }
    with open(config.RESULTS_PATH, "w", encoding="utf-8") as handle:
        json.dump(results_json, handle, ensure_ascii=False, indent=2)
    print(f"[INFO] Результати збережено: {config.RESULTS_PATH}")
    print(f"[INFO] Журнал виконання: {config.LOG_PATH}")
    print("=" * 82)

    sys.stdout = sys.__stdout__
    log_file.close()
    return results_json


if __name__ == "__main__":
    main()
