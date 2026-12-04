from config import MIN_TRACK_HITS, LINE_DEDUP_FRAMES, LINE_DEDUP_DX, FRAGMENT_NEAR_PX


class LineCounter:
    """Віртуальна горизонтальна лінія підрахунку (tripwire) y = line_y."""

    def __init__(self, line_y):
        self.line_y = line_y
        self.total_vehicles = 0
        self.events = []   # (frame_idx, track_id, direction)
        self.suppressed = 0   # перетини-дублікати (одне авто, розбите на кілька треків)
        self._recent = []     # (frame_idx, cx) останніх зарахованих перетинів

    @staticmethod
    def _is_fragment_of_counted(t, tracks):
        """Трек — уламок вже зарахованого авто (відблиск/частина кузова): збігається по X
        з живим зарахованим треком і лежить упритул до його рамки."""
        x, y, w, h = t.bbox
        for c in tracks:
            if c is t or not c.counted or getattr(c, "duplicate", False):
                continue
            cx0, cy0, cw, ch = c.bbox
            h_ov = min(x + w, cx0 + cw) - max(x, cx0)
            v_gap = max(y, cy0) - min(y + h, cy0 + ch)
            if h_ov >= 0.5 * min(w, cw) and v_gap <= FRAGMENT_NEAR_PX:
                return True
        return False

    def update(self, tracks, frame_idx):
        """
        Перевіряє перетин лінії кожним треком. Перетин фіксується, коли prev_cy та curr_cy
        лежать по різні боки від line_y. Авто зараховується, коли трек підтверджений
        (hits >= MIN_TRACK_HITS) і ще counted == False. Якщо перетин стався раніше, ніж трек
        набрав потрібну кількість зіставлень, він запам'ятовується (crossed) і зараховується
        одразу після підтвердження — так не втрачаються авто, що з'явилися біля самої лінії.
        Повертає список треків, зарахованих на цьому кадрі.
        """
        newly_counted = []
        for t in tracks:
            if t.counted or t.misses > 0 or len(t.history) < 2:
                continue
            prev_cy, curr_cy = t.prev_center[1], t.center[1]
            # перетин: prev_cy і curr_cy лежать по різні боки від line_y
            if (prev_cy >= self.line_y) != (curr_cy >= self.line_y):
                t.crossed = True
                came_from_above = t.history[0][1] < self.line_y
                if (t.history[0][1] >= self.line_y) == (curr_cy >= self.line_y):
                    came_from_above = curr_cy > prev_cy   # тремтіння біля лінії: беремо останній крок
                t.direction = "down" if came_from_above else "up"

            if t.crossed and t.hits >= MIN_TRACK_HITS and not t.counted:
                t.counted = True
                cx = t.center[0]
                # рефрактерне вікно: якщо щойно поруч уже було зараховано перетин —
                # це друга частина того самого авто (кузов/відблиск), а не нове авто
                if self._is_fragment_of_counted(t, tracks) or any(
                        frame_idx - f <= LINE_DEDUP_FRAMES and abs(cx - c) <= LINE_DEDUP_DX
                       for f, c in self._recent):
                    t.duplicate = True
                    self.suppressed += 1
                    continue
                self._recent.append((frame_idx, cx))
                self.total_vehicles += 1
                self.events.append((frame_idx, t.track_id, t.direction))
                newly_counted.append(t)
        return newly_counted
