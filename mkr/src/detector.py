import cv2
import numpy as np

from config import (
    MIN_CONTOUR_AREA,
    MAX_CONTOUR_AREA_RATIO,
    MIN_CONTOUR_WIDTH,
    MIN_CONTOUR_HEIGHT,
    MIN_ASPECT_RATIO,
    MAX_ASPECT_RATIO,
    MORPH_CLOSE_KERNEL_SIZE,
    MORPH_OPEN_KERNEL_SIZE,
    MOG2_HISTORY,
    MOG2_VAR_THRESHOLD,
    MERGE_IOU_THRESHOLD,
    MERGE_IOA_THRESHOLD,
    MERGE_GAP_PX,
    MERGE_H_OVERLAP,
    MERGE_MAX_V_OVERLAP,
    EDGE_MARGIN,
    EDGE_MIN_WIDTH,
    EDGE_MIN_ASPECT_RATIO,
    MOG2_LEARNING_RATE,
)


class MotionDetector:
    """Виділення рухомих об'єктів: MOG2 -> морфологія -> контури -> фільтрація/злиття рамок."""

    def __init__(self):
        self.bg = cv2.createBackgroundSubtractorMOG2(
            history=MOG2_HISTORY, varThreshold=MOG2_VAR_THRESHOLD, detectShadows=False
        )
        self.close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, MORPH_CLOSE_KERNEL_SIZE)
        self.open_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, MORPH_OPEN_KERNEL_SIZE)

    def apply(self, enhanced_frame):
        """Оновлює модель фону та повертає очищену бінарну маску переднього плану."""
        mask = self.bg.apply(enhanced_frame, learningRate=MOG2_LEARNING_RATE)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.close_kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.open_kernel)
        return mask

    def detect(self, enhanced_frame, return_mask=False):
        mask = self.apply(enhanced_frame)
        boxes = boxes_from_mask(mask, enhanced_frame.shape)
        boxes = merge_boxes(boxes)
        boxes = filter_boxes(boxes, enhanced_frame.shape)
        return (boxes, mask) if return_mask else boxes


def boxes_from_mask(fg_mask, frame_shape):
    """Контури -> рамки (x, y, w, h) з відсіканням за площею та мінімальними розмірами."""
    max_area = frame_shape[0] * frame_shape[1] * MAX_CONTOUR_AREA_RATIO
    contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        # невеликі фрагменти лишаємо для злиття; жорсткий фільтр — після об'єднання
        if w * h <= max_area and w * h >= MIN_CONTOUR_AREA * 0.25:
            boxes.append((x, y, w, h))
    return boxes


def _pair_stats(a, b):
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2, bx2, by2 = ax1 + aw, ay1 + ah, bx1 + bw, by1 + bh
    iw = min(ax2, bx2) - max(ax1, bx1)
    ih = min(ay2, by2) - max(ay1, by1)
    inter = max(0, iw) * max(0, ih)
    union = aw * ah + bw * bh - inter
    iou = inter / union if union > 0 else 0.0
    ioa = inter / max(1, min(aw * ah, bw * bh))
    # вертикальний розрив (від'ємний — є перекриття) та горизонтальне перекриття
    v_gap = max(ay1, by1) - min(ay2, by2)
    h_ov = max(0, iw) / max(1, min(aw, bw))
    return iou, ioa, v_gap, h_ov


def _should_merge(a, b):
    iou, ioa, v_gap, h_ov = _pair_stats(a, b)
    if iou >= MERGE_IOU_THRESHOLD or ioa >= MERGE_IOA_THRESHOLD:
        return True
    # одне авто, розбите по вертикалі (кузов + відблиск/скло): малий розрив + збіг по X
    if h_ov < MERGE_H_OVERLAP:
        return False
    min_h = min(a[3], b[3])
    return v_gap <= MERGE_GAP_PX and (v_gap > 0 or -v_gap <= MERGE_MAX_V_OVERLAP * min_h)


def merge_boxes(boxes):
    """Ітеративно об'єднує перекриті/близькі рамки (NMS-подібне придушення дублікатів)."""
    boxes = [tuple(b) for b in boxes]
    changed = True
    while changed:
        changed = False
        out = []
        used = [False] * len(boxes)
        for i in range(len(boxes)):
            if used[i]:
                continue
            cur = boxes[i]
            for j in range(i + 1, len(boxes)):
                if used[j] or not _should_merge(cur, boxes[j]):
                    continue
                x1 = min(cur[0], boxes[j][0])
                y1 = min(cur[1], boxes[j][1])
                x2 = max(cur[0] + cur[2], boxes[j][0] + boxes[j][2])
                y2 = max(cur[1] + cur[3], boxes[j][1] + boxes[j][3])
                cur = (x1, y1, x2 - x1, y2 - y1)
                used[j] = True
                changed = True
            out.append(cur)
        boxes = out
    return boxes


def filter_boxes(boxes, frame_shape):
    """Остаточна фільтрація: площа, розміри, співвідношення сторін.
    Для рамок, що торкаються лівого/правого краю кадру (авто частково поза кадром),
    мінімальна ширина та співвідношення сторін послаблені."""
    fh, fw = frame_shape[:2]
    max_area = fh * fw * MAX_CONTOUR_AREA_RATIO
    result = []
    for x, y, w, h in boxes:
        area = w * h
        aspect = w / float(h)
        at_edge = x <= EDGE_MARGIN or x + w >= fw - EDGE_MARGIN
        min_w = EDGE_MIN_WIDTH if at_edge else MIN_CONTOUR_WIDTH
        min_asp = EDGE_MIN_ASPECT_RATIO if at_edge else MIN_ASPECT_RATIO
        min_area = MIN_CONTOUR_AREA * (0.5 if at_edge else 1.0)
        if (
            min_area <= area <= max_area
            and w >= min_w
            and h >= MIN_CONTOUR_HEIGHT
            and min_asp <= aspect <= MAX_ASPECT_RATIO
        ):
            result.append((x, y, w, h))
    return result
