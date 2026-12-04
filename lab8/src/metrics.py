"""
Кількісні метрики якості стереоспівставлення та 3D-реконструкції.

Метрики обчислюються лише там, де є еталонна диспаратність (ground truth),
тобто на поверхнях, видимих в обох камерах. Це стандартний підхід оцінювання
алгоритмів стереоспівставлення (як у Middlebury Stereo Evaluation):
    * покриття (completeness) - частка пікселів із еталоном, для яких отримано
      оцінку диспаратності;
    * RMSE та MAE диспаратності;
    * частка "поганих" пікселів (bad 1.0 / 2.0 / 4.0) - похибка більша за
      поріг або оцінку не отримано;
    * RMSE глибини у міліметрах;
    * точність хмари точок (відновлені 3D-точки проти еталонної глибини).
"""

import numpy as np

import config


def _border_mask(shape, margin):
    mask = np.ones(shape, dtype=bool)
    if margin > 0:
        mask[:margin, :] = False
        mask[-margin:, :] = False
        mask[:, :margin] = False
        mask[:, -margin:] = False
    return mask


def evaluate(gt_disparity, gt_depth, pred_disparity, focal, baseline,
             num_disparities=config.SGBM_NUM_DISPARITIES,
             margin=config.METRIC_MARGIN_PX,
             tolerances=config.BAD_PIXEL_TOLERANCES):
    """Порівнює оцінку диспаратності та глибини з еталоном."""
    gt_valid = (gt_disparity > 0.5) & (gt_disparity < num_disparities - 1)
    gt_valid &= gt_depth > 0.0
    gt_valid &= _border_mask(gt_disparity.shape, margin)
    pred_valid = pred_disparity > 0.0

    n_gt = int(np.count_nonzero(gt_valid))
    if n_gt == 0:
        return {"gt_pixels": 0, "coverage": 0.0, "rmse_disp": 0.0}

    n_pred = int(np.count_nonzero(pred_valid & gt_valid))
    coverage = n_pred / n_gt

    both = gt_valid & pred_valid
    error = np.zeros_like(gt_disparity, dtype=np.float64)
    error[both] = pred_disparity[both] - gt_disparity[both]
    abs_error = np.abs(error)

    metrics = {
        "gt_pixels": n_gt,
        "pred_pixels": n_pred,
        "coverage": round(float(coverage), 4),
        "rmse_disp": round(float(np.sqrt(np.mean(error[both] ** 2))), 4)
        if n_pred else 0.0,
        "mae_disp": round(float(np.mean(abs_error[both])), 4) if n_pred else 0.0,
        "median_abs_disp": round(float(np.median(abs_error[both])), 4)
        if n_pred else 0.0,
    }

    for tol in tolerances:
        bad = np.count_nonzero((~pred_valid | (abs_error > tol)) & gt_valid)
        metrics[f"bad_{tol:g}px"] = round(float(bad / n_gt), 4)

    if n_pred:
        depth_gt = gt_depth[both]
        depth_pred = focal * baseline / pred_disparity[both]
        depth_error = depth_pred - depth_gt
        metrics["rmse_depth_mm"] = round(float(np.sqrt(
            np.mean(depth_error ** 2)) * 1000.0), 3)
        metrics["mae_depth_mm"] = round(float(np.mean(np.abs(depth_error)) * 1000.0), 3)
        metrics["median_depth_mm"] = round(float(np.median(np.abs(depth_error)) * 1000.0), 3)

    metrics["points_ratio"] = round(float(n_pred / (gt_disparity.size)), 4)
    return metrics


def summarize(rows, key, value_keys):
    """Зводить серію експериментів у компактну таблицю для звіту."""
    table = []
    for row in rows:
        entry = {key: row[key]}
        for value_key in value_keys:
            entry[value_key] = row.get(value_key)
        table.append(entry)
    return table
