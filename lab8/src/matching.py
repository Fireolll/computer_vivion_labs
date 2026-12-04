"""
Співставлення стереозображень (stereo matching) та постобробка диспаратності.

Використовується напівглобальне блочне співставлення OpenCV (StereoSGBM,
метод SGBM 3WAY) з піксельною точністю 1/16 px. Після обчислення сирої
диспаратності виконується постобробка:
    * фільтрація спеклів (малих зв'язних областей диспаратності);
    * медіанна фільтрація 3x3 для прибирання ізольованих викидів.

Перевірку ліво-правої узгодженості (LRC) реалізовано, але в цій сцені вона
відсіює близько 20% правильних відповідностей на границях оклюзій та сильно
нахилених ділянок площини, тому в підсумковому конвеєрі не застосовується:
для синтетичної високочастотної текстури точнішою виявилася комбінація
"спеклі + медіана". Порівняння варіантів наведено у звіті.
"""

from dataclasses import dataclass

import cv2
import numpy as np

import config


@dataclass
class DisparityResult:
    """Результат співставлення: диспаратність та маски постобробки."""

    disparity: np.ndarray     # (H, W) float32, 0 - немає оцінки
    raw: np.ndarray           # (H, W) float32, без постобробки
    after_speckle: np.ndarray  # (H, W) bool
    after_median: np.ndarray   # (H, W) bool
    seconds: float


def _create_sgbm(num_disparities, block_size, min_disparity=0):
    p1 = config.SGBM_P1_FACTOR * block_size * block_size
    p2 = config.SGBM_P2_FACTOR * block_size * block_size
    return cv2.StereoSGBM_create(
        minDisparity=min_disparity,
        numDisparities=num_disparities,
        blockSize=block_size,
        P1=p1,
        P2=p2,
        disp12MaxDiff=config.SGBM_DISP12_MAX_DIFF,
        uniquenessRatio=config.SGBM_UNIQUENESS,
        speckleWindowSize=config.SGBM_SPECKLE_WINDOW,
        speckleRange=config.SGBM_SPECKLE_RANGE,
        preFilterCap=config.SGBM_PREFILTER_CAP,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )


def _remove_speckles(disparity, min_area):
    """Прибирає малі зв'язні області валідної диспаратності (спеклі)."""
    valid = (disparity > 0).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(valid, connectivity=8)
    keep = np.zeros(count, dtype=bool)
    for label in range(1, count):
        keep[label] = stats[label, cv2.CC_STAT_AREA] >= min_area
    return keep[labels]


def lrc_check(left, right, num_disparities, block_size, tolerance):
    """
    Перевірка ліво-правої узгодженості (для порівняння у звіті).

    Права диспаратність обчислюється тим самим SGBM із від'ємним діапазоном;
    для пікселя (x, y) лівої камери перевіряється піксель (x - d, y) правої.
    """
    left_gray = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
    right_gray = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)

    left_matcher = _create_sgbm(num_disparities, block_size, min_disparity=0)
    right_matcher = _create_sgbm(num_disparities, block_size,
                                 min_disparity=-num_disparities + 1)
    raw_left = left_matcher.compute(left_gray, right_gray).astype(np.float32) / 16.0
    raw_right = right_matcher.compute(right_gray, left_gray).astype(np.float32) / 16.0
    raw_right = -raw_right

    height, width = left_gray.shape
    ys, xs = np.mgrid[0:height, 0:width]
    sample_x = np.clip(np.round(xs - raw_left).astype(np.int64), 0, width - 1)
    right_at = raw_right[ys, sample_x]
    lrc = ((raw_left > 0) & (right_at > 0)
           & (np.abs(raw_left - right_at) <= tolerance)
           & (xs - raw_left >= 0) & (xs - raw_left < width))
    return lrc


def compute(left, right, num_disparities=config.SGBM_NUM_DISPARITIES,
            block_size=config.SGBM_BLOCK_SIZE):
    """Обчислює диспаратність лівої камери з фільтрацією спеклів і медіаною."""
    left_gray = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
    right_gray = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)

    started = cv2.getTickCount()
    matcher = _create_sgbm(num_disparities, block_size, min_disparity=0)
    raw = matcher.compute(left_gray, right_gray).astype(np.float32) / 16.0

    after_speckle = _remove_speckles(np.where(raw > 0, raw, 0.0),
                                      config.SPECKLE_MIN_AREA)
    disp_speckle = np.where(after_speckle, raw, 0.0).astype(np.float32)

    median = cv2.medianBlur(disp_speckle, 3)
    # Однорідний чорний фон не має текстури: блочне співставлення там
    # неоднозначне, тому фонові пікселі виключаються з результату.
    textured = left_gray > config.MASK_MIN_BRIGHTNESS
    after_median = after_speckle & (median > 0) & textured
    disparity = np.where(after_median, median, 0.0).astype(np.float32)

    seconds = (cv2.getTickCount() - started) / cv2.getTickFrequency()
    return DisparityResult(disparity=disparity, raw=raw.astype(np.float32),
                            after_speckle=after_speckle,
                            after_median=after_median, seconds=seconds)
