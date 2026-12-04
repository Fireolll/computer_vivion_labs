from collections import deque

import numpy as np
from scipy.optimize import linear_sum_assignment

from config import (
    MAX_AGE,
    MIN_TRACK_HITS,
    MIN_IOU_MATCH,
    MAX_CENTROID_DIST,
    COST_IOU_WEIGHT,
    VELOCITY_SMOOTHING,
    HISTORY_LENGTH,
)


def center_of(bbox):
    x, y, w, h = bbox
    return x + w / 2.0, y + h / 2.0


def iou_matrix(boxes_a, boxes_b):
    """Матриця IoU між двома наборами рамок (x, y, w, h)."""
    m = np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    for i, (ax, ay, aw, ah) in enumerate(boxes_a):
        for j, (bx, by, bw, bh) in enumerate(boxes_b):
            iw = min(ax + aw, bx + bw) - max(ax, bx)
            ih = min(ay + ah, by + bh) - max(ay, by)
            if iw <= 0 or ih <= 0:
                continue
            inter = iw * ih
            m[i, j] = inter / float(aw * ah + bw * bh - inter)
    return m


class Track:
    """Один трек транспортного засобу."""

    def __init__(self, track_id, bbox):
        self.track_id = track_id
        self.bbox = tuple(bbox)
        cx, cy = center_of(bbox)
        self.history = deque([(cx, cy)], maxlen=HISTORY_LENGTH)   # історія центру (cx, cy)
        self.hits = 1                 # кількість успішних зіставлень
        self.misses = 0               # кількість пропущених кадрів поспіль
        self.counted = False          # вже пораховано лінією підрахунку
        self.crossed = False          # перетнув лінію (може бути ще непідтвердженим)
        self.direction = None         # "down" / "up" — напрям перетину лінії
        self.vx = 0.0
        self.vy = 0.0

    @property
    def confirmed(self):
        return self.hits >= MIN_TRACK_HITS

    @property
    def center(self):
        return self.history[-1]

    @property
    def prev_center(self):
        return self.history[-2] if len(self.history) > 1 else self.history[-1]

    def predicted_bbox(self):
        """Рамка, зсунута на швидкість треку (з урахуванням пропущених кадрів)."""
        x, y, w, h = self.bbox
        k = self.misses + 1
        return (x + self.vx * k, y + self.vy * k, w, h)

    def update(self, bbox):
        old_cx, old_cy = self.center
        self.bbox = tuple(bbox)
        cx, cy = center_of(bbox)
        steps = self.misses + 1
        a = VELOCITY_SMOOTHING
        self.vx = a * self.vx + (1 - a) * (cx - old_cx) / steps
        self.vy = a * self.vy + (1 - a) * (cy - old_cy) / steps
        self.history.append((cx, cy))
        self.hits += 1
        self.misses = 0

    def mark_missed(self):
        self.misses += 1


class Tracker:
    """Мультиоб'єктний трекер: IoU + відстань центроїдів, угорський алгоритм."""

    def __init__(self):
        self.tracks = []
        self.next_id = 1
        self.total_created = 0

    def _cost_matrix(self, dets):
        pred = [t.predicted_bbox() for t in self.tracks]
        iou = iou_matrix(pred, dets)
        pc = np.array([center_of(b) for b in pred], dtype=np.float32).reshape(-1, 2)
        dc = np.array([center_of(b) for b in dets], dtype=np.float32).reshape(-1, 2)
        dist = np.linalg.norm(pc[:, None, :] - dc[None, :, :], axis=2)
        cost = COST_IOU_WEIGHT * (1.0 - iou) + (1.0 - COST_IOU_WEIGHT) * np.minimum(dist / MAX_CENTROID_DIST, 1.0)
        valid = (iou >= MIN_IOU_MATCH) | (dist <= MAX_CENTROID_DIST)
        return cost, valid

    def update(self, detections):
        """Оновлює треки за детекціями поточного кадру. Повертає список усіх живих треків."""
        dets = [tuple(d) for d in detections]
        matched_t, matched_d = set(), set()

        if self.tracks and dets:
            cost, valid = self._cost_matrix(dets)
            rows, cols = linear_sum_assignment(cost)
            for r, c in zip(rows, cols):
                if not valid[r, c]:
                    continue
                self.tracks[r].update(dets[c])
                matched_t.add(r)
                matched_d.add(c)

        for i, t in enumerate(self.tracks):
            if i not in matched_t:
                t.mark_missed()

        for j, d in enumerate(dets):
            if j not in matched_d:
                self.tracks.append(Track(self.next_id, d))
                self.next_id += 1
                self.total_created += 1

        self.tracks = [t for t in self.tracks if t.misses <= MAX_AGE]
        return self.tracks

    def visible_tracks(self):
        """Підтверджені треки, що мають детекцію на поточному кадрі."""
        return [t for t in self.tracks if t.confirmed and t.misses == 0]
