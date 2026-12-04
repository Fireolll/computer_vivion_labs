import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from config import OUTPUT_PLOT_PATH, TRAIL_LENGTH


def _color_for_id(track_id):
    rng = np.random.RandomState(track_id * 9973 % 2**31)
    c = rng.randint(70, 256, 3)
    return int(c[0]), int(c[1]), int(c[2])


def draw_frame(frame, tracks, line_y, total_vehicles, frame_idx, total_frames, flash=False):
    """Малює рамки з ID, траєкторії, лінію підрахунку та лічильник."""
    out = frame.copy()
    h, w = out.shape[:2]

    line_color = (0, 255, 255) if flash else (0, 0, 255)
    cv2.line(out, (0, line_y), (w, line_y), line_color, 3 if flash else 2)
    cv2.putText(out, "COUNT LINE", (10, line_y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, line_color, 1, cv2.LINE_AA)

    for t in tracks:
        color = _color_for_id(t.track_id)
        x, y, bw, bh = [int(v) for v in t.bbox]
        thickness = 3 if t.counted else 2
        cv2.rectangle(out, (x, y), (x + bw, y + bh), color, thickness)

        label = f"ID: {t.track_id}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        ty = y - 6 if y - th - 8 > 0 else y + th + 8
        cv2.rectangle(out, (x, ty - th - 4), (x + tw + 6, ty + 4), color, -1)
        cv2.putText(out, label, (x + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2, cv2.LINE_AA)

        pts = np.array(list(t.history)[-TRAIL_LENGTH:], dtype=np.int32)
        if len(pts) > 1:
            cv2.polylines(out, [pts.reshape(-1, 1, 2)], False, color, 2, cv2.LINE_AA)
        cx, cy = int(t.center[0]), int(t.center[1])
        cv2.circle(out, (cx, cy), 4, (255, 255, 255), -1)

    cv2.rectangle(out, (0, 0), (w, 70), (0, 0, 0), -1)
    cv2.putText(out, f"Total Vehicles: {total_vehicles}", (12, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.putText(out, f"Frame: {frame_idx}/{total_frames}  Active: {len(tracks)}", (12, 58),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def save_research_plots(frame_ids, cumulative_counts, active_tracks, count_events, path=OUTPUT_PLOT_PATH):
    """Підсумковий графік: накопичувальний підрахунок + кількість активних треків."""
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    fig.suptitle("МКР № 9: підрахунок автівок у відеопотоці", fontsize=13)

    axes[0].step(frame_ids, cumulative_counts, where="post", color="tab:green", linewidth=2)
    if count_events:
        ev_x = [e[0] for e in count_events]
        ev_y = list(range(1, len(count_events) + 1))
        axes[0].scatter(ev_x, ev_y, color="tab:red", s=28, zorder=3, label="перетин лінії")
        axes[0].legend(loc="upper left")
    axes[0].set_ylabel("Накопичена кількість авто")
    axes[0].set_title("Накопичувальний графік підрахованих автівок")
    axes[0].yaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0].grid(alpha=0.3)

    axes[1].plot(frame_ids, active_tracks, color="tab:blue", linewidth=1.3)
    axes[1].fill_between(frame_ids, active_tracks, alpha=0.2, color="tab:blue")
    axes[1].set_xlabel("Номер кадру")
    axes[1].set_ylabel("Активних треків")
    axes[1].set_title("Кількість активних (підтверджених) треків у кадрі")
    axes[1].yaxis.set_major_locator(MaxNLocator(integer=True))
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)
