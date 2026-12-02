"""Програма ручної розмітки будівель на аерофотознімку (еталонна розмітка).

Корпуси КПІ мають нестандартну форму (П-, U-, O-подібні, з внутрішніми
дворами), тому розмітка виконується довільними полігонами з будь-якою
кількістю вершин, а для замкнених корпусів підтримуються внутрішні
контури-двори (holes).

Керування:
    ЛКМ              — додати вершину полігона
    Enter / подвійний клік — замкнути полігон (мінімум 3 вершини)
    Backspace        — прибрати останню вершину
    Esc              — скасувати поточний полігон
    ПКМ / СКМ + тяга — панорамування
    Колесо миші      — масштабування відносно курсора
    H                — режим двору: намалювати отвір у вибраному корпусі
    Delete           — видалити вибраний корпус
    Ctrl+Z           — скасувати останню дію
    S                — зберегти JSON
    O                — відкрити JSON
    N                — наступний / попередній об'єкт у списку

Запуск:
    python annotation_tool.py --image data/kpi_campus.png --annotations data/annotations.json
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import tkinter as tk
from PIL import Image, ImageTk
from tkinter import filedialog, messagebox

GREEN = "#39d353"
YELLOW = "#ffd24a"
CYAN = "#4ac9ff"
RED = "#ff5555"


class AnnotationApp:
    """Вікно програми ручної розмітки."""

    def __init__(self, root: tk.Tk, image_path: str, annotations_path: str,
                 canvas_size: tuple = (980, 640)):
        self.root = root
        self.image_path = Path(image_path)
        self.annotations_path = Path(annotations_path)
        self.root.title("ЛР №2 | Ручна розмітка корпусів КПІ (полігони довільної форми)")

        self.image_bgr = cv2.imread(str(self.image_path))
        if self.image_bgr is None:
            raise SystemExit(f"Не вдалось відкрити зображення: {image_path}")
        self.image = cv2.cvtColor(self.image_bgr, cv2.COLOR_BGR2RGB)
        self.h, self.w = self.image.shape[:2]

        self.buildings: List[Dict] = []
        self.current: List[List[float]] = []      # поточний полігон (координати знімка)
        self.selected: Optional[int] = None
        self.zoom = 1.0
        self.offset = [0.0, 0.0]
        self.hole_mode = False
        self.hole_points: List[List[float]] = []
        self.history: List[List[Dict]] = []
        self._photo = None
        self._drag_origin = None

        self.cw, self.ch = canvas_size
        self._build_ui()
        self._fit_to_window()
        self._bind_events()
        if self.annotations_path.exists():
            self.load_annotations(self.annotations_path)
        self.redraw()

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        self.canvas = tk.Canvas(self.root, width=self.cw, height=self.ch,
                                bg="#1b1d21", highlightthickness=0)
        self.canvas.pack(side="left", padx=(8, 4), pady=8)

        panel = tk.Frame(self.root, width=250)
        panel.pack(side="right", fill="y", padx=(4, 8), pady=8)

        tk.Label(panel, text="Розмітка корпусів", font=("Segoe UI", 11, "bold"),
                 anchor="w").pack(fill="x")
        self.info = tk.Label(panel, text="", justify="left", anchor="w",
                             font=("Segoe UI", 9), fg="#333")
        self.info.pack(fill="x", pady=(4, 8))

        self.listbox = tk.Listbox(panel, height=22, width=34, activestyle="dotbox",
                                  exportselection=False)
        self.listbox.pack(fill="both", expand=True)
        self.listbox.bind("<<ListboxSelect>>", self._on_list_select)

        btns = tk.Frame(panel)
        btns.pack(fill="x", pady=6)
        for text, cmd in (("Зберегти (S)", self.save_annotations),
                          ("Відкрити (O)", self.open_annotations),
                          ("Скасувати (Esc)", self.cancel_polygon),
                          ("Видалити (Del)", self.delete_selected),
                          ("Двір (H)", self.toggle_hole_mode),
                          ("Показати (P)", self.preview_render)):
            tk.Button(btns, text=text, command=cmd).pack(fill="x", pady=1)

        self.status = tk.Label(self.root, text="", anchor="w", font=("Consolas", 9),
                               bg="#eceff1")
        self.status.pack(side="bottom", fill="x")

    def _bind_events(self) -> None:
        self.canvas.bind("<Button-1>", self.on_click)
        self.canvas.bind("<Double-Button-1>", self.on_double_click)
        self.canvas.bind("<Motion>", self.on_motion)
        self.canvas.bind("<MouseWheel>", self.on_wheel)
        self.canvas.bind("<Button-2>", self.on_pan_start)
        self.canvas.bind("<B2-Motion>", self.on_pan)
        self.canvas.bind("<Button-3>", self.on_pan_start)
        self.canvas.bind("<B3-Motion>", self.on_pan)
        self.root.bind("<Return>", lambda _e: self.close_polygon())
        self.root.bind("<Escape>", lambda _e: self.cancel_polygon())
        self.root.bind("<BackSpace>", lambda _e: self.undo_point())
        self.root.bind("<Delete>", lambda _e: self.delete_selected())
        self.root.bind("<Control-z>", lambda _e: self.undo())
        self.root.bind("<Control-s>", lambda _e: self.save_annotations())
        self.root.bind("<KeyPress-s>", lambda _e: self.save_annotations())
        self.root.bind("<KeyPress-o>", lambda _e: self.open_annotations())
        self.root.bind("<KeyPress-h>", lambda _e: self.toggle_hole_mode())
        self.root.bind("<KeyPress-p>", lambda _e: self.preview_render())

    # ------------------------------------------------------- координати
    def to_canvas(self, pts: List[List[float]]):
        return [(float(x) * self.zoom + self.offset[0],
                 float(y) * self.zoom + self.offset[1]) for x, y in pts]

    def to_image(self, cx: float, cy: float):
        return [(cx - self.offset[0]) / self.zoom, (cy - self.offset[1]) / self.zoom]

    def _fit_to_window(self) -> None:
        self.zoom = min(self.cw / self.w, self.ch / self.h)
        self.offset = [(self.cw - self.w * self.zoom) / 2.0,
                       (self.ch - self.h * self.zoom) / 2.0]

    # ----------------------------------------------------------- події
    def on_click(self, event) -> None:
        x, y = self.to_image(event.x, event.y)
        if not (0 <= x < self.w and 0 <= y < self.h):
            return
        if self.hole_mode and self.selected is not None:
            self.hole_points.append([round(x, 1), round(y, 1)])
        else:
            self.current.append([round(x, 1), round(y, 1)])
        self.redraw()

    def on_double_click(self, event) -> None:
        if self.hole_mode:
            self.close_hole()
        else:
            self.close_polygon()

    def on_motion(self, event) -> None:
        if not self.current or self.hole_mode:
            return
        self.redraw(preview_cursor=self.to_image(event.x, event.y))

    def on_wheel(self, event) -> None:
        factor = 1.15 if event.delta > 0 else 1 / 1.15
        ix, iy = self.to_image(event.x, event.y)
        new_zoom = max(0.2, min(8.0, self.zoom * factor))
        if abs(new_zoom - self.zoom) < 1e-6:
            return
        self.offset = [event.x - ix * new_zoom, event.y - iy * new_zoom]
        self.zoom = new_zoom
        self.redraw()

    def on_pan_start(self, event) -> None:
        self._drag_origin = (event.x, event.y, self.offset[0], self.offset[1])

    def on_pan(self, event) -> None:
        if not self._drag_origin:
            return
        x0, y0, ox, oy = self._drag_origin
        self.offset = [ox + (event.x - x0), oy + (event.y - y0)]
        self.redraw()

    # ------------------------------------------------------- дії з полігонами
    def _push_history(self) -> None:
        self.history.append(copy.deepcopy(self.buildings))
        self.history = self.history[-50:]

    def close_polygon(self) -> None:
        if len(self.current) < 3:
            self.current.clear()
            self.redraw()
            return
        self._push_history()
        self.buildings.append({
            "id": len(self.buildings) + 1,
            "label": "building",
            "points": self.current.copy(),
            "holes": [],
        })
        self.selected = len(self.buildings) - 1
        self.current.clear()
        self._sync_list()
        self.redraw()

    def cancel_polygon(self) -> None:
        self.current.clear()
        self.hole_points.clear()
        self.hole_mode = False
        self.redraw()

    def undo_point(self) -> None:
        if self.current:
            self.current.pop()
            self.redraw()

    def undo(self) -> None:
        if self.history:
            self.buildings = self.history.pop()
            self.selected = None
            self._sync_list()
            self.redraw()

    def toggle_hole_mode(self) -> None:
        if self.selected is None:
            self.status.config(text="Спершу виділіть корпус, у якому є двір")
            return
        self.hole_mode = not self.hole_mode
        self.hole_points = []
        self.redraw()

    def close_hole(self) -> None:
        if not self.hole_mode or self.selected is None or len(self.hole_points) < 3:
            self.hole_mode = False
            self.hole_points = []
            self.redraw()
            return
        self._push_history()
        self.buildings[self.selected].setdefault("holes", []).append(self.hole_points.copy())
        self.hole_points = []
        self.hole_mode = False
        self.redraw()

    def delete_selected(self) -> None:
        if self.selected is None or not self.buildings:
            return
        self._push_history()
        self.buildings.pop(self.selected)
        for i, b in enumerate(self.buildings, start=1):
            b["id"] = i
        self.selected = None
        self._sync_list()
        self.redraw()

    def _on_list_select(self, _event=None) -> None:
        sel = self.listbox.curselection()
        self.selected = int(sel[0]) if sel else None
        self.redraw()

    def _sync_list(self) -> None:
        self.listbox.delete(0, tk.END)
        for i, b in enumerate(self.buildings):
            holes = len(b.get("holes", []))
            extra = f" + {holes} дв." if holes else ""
            self.listbox.insert(tk.END, f"{i + 1:3d}. полігон, {len(b['points'])} верш.{extra}")
        self.info.config(text=f"Корпусів: {len(self.buildings)}\n"
                              f"Знімок: {self.w}×{self.h}\n"
                              f"Масштаб: {self.zoom * 100:.0f}%")

    # ------------------------------------------------------- відображення
    def redraw(self, preview_cursor=None) -> None:
        self.canvas.delete("all")
        zw, zh = max(1, int(self.w * self.zoom)), max(1, int(self.h * self.zoom))
        interp = cv2.INTER_AREA if self.zoom < 1 else cv2.INTER_LINEAR
        scaled = cv2.resize(self.image, (zw, zh), interpolation=interp)
        self._photo = ImageTk.PhotoImage(Image.fromarray(scaled))
        self.canvas.create_image(self.offset[0], self.offset[1], image=self._photo, anchor="nw")

        for i, b in enumerate(self.buildings):
            color = YELLOW if i == self.selected else GREEN
            self._draw_polygon(b["points"], color, width=2)
            for hole in b.get("holes", []):
                self._draw_polygon(hole, CYAN, width=1)
            cx = sum(p[0] for p in b["points"]) / len(b["points"])
            cy = sum(p[1] for p in b["points"]) / len(b["points"])
            px, py = self.to_canvas([[cx, cy]])[0]
            self.canvas.create_text(px, py, text=str(i + 1), fill="#101010",
                                    font=("Segoe UI", 9, "bold"))

        if self.current:
            self._draw_polygon(self.current, RED, width=2, closed=False)
            pts = self.to_canvas(self.current)
            for px, py in pts:
                self.canvas.create_oval(px - 3, py - 3, px + 3, py + 3,
                                        fill=RED, outline="#ffffff")
            if preview_cursor:
                last = pts[-1]
                cx, cy = self.to_canvas([preview_cursor])[0]
                self.canvas.create_line(last[0], last[1], cx, cy, fill=RED, dash=(3, 3))

        if self.hole_points:
            self._draw_polygon(self.hole_points, CYAN, width=2, closed=False)

        mode = "ДВІР" if self.hole_mode else "КОРПУС"
        self.status.config(text=f"Режим: {mode} | корпусів: {len(self.buildings)} | "
                                f"вершин у поточному: {len(self.current)} | "
                                f"Enter — замкнути, Esc — скасувати, S — зберегти")
        self._sync_list()

    def _draw_polygon(self, points, color, width=2, closed=True) -> None:
        if len(points) < 2:
            return
        flat = [coord for pt in self.to_canvas(points) for coord in pt]
        if closed and len(points) >= 3:
            self.canvas.create_polygon(flat, outline=color, fill="", width=width)
        else:
            self.canvas.create_line(flat, fill=color, width=width)

    # ------------------------------------------------------- файли
    def save_annotations(self) -> None:
        data = {
            "image": self.image_path.name,
            "image_size": [self.w, self.h],
            "count": len(self.buildings),
            "buildings": self.buildings,
        }
        self.annotations_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.annotations_path, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False, indent=1)
        self.status.config(text=f"Збережено: {self.annotations_path} "
                                f"(корпусів: {len(self.buildings)})")

    def load_annotations(self, path: Path) -> None:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        self.buildings = data.get("buildings", [])
        self.annotations_path = Path(path)
        self.selected = None
        self._sync_list()
        self.redraw()

    def open_annotations(self) -> None:
        path = filedialog.askopenfilename(
            title="Відкрити розмітку", filetypes=[("JSON", "*.json"), ("Усі файли", "*.*")])
        if path:
            self.load_annotations(Path(path))

    def preview_render(self) -> None:
        """Зберігає PNG з нанесеною розміткою (для звіту)."""
        out = self.annotations_path.with_name(self.annotations_path.stem + "_render.png")
        vis = self.image_bgr.copy()
        for b in self.buildings:
            pts = np.array(b["points"], np.int32)
            cv2.polylines(vis, [pts], True, (0, 220, 0), 2)
            for hole in b.get("holes", []):
                cv2.polylines(vis, [np.array(hole, np.int32)], True, (255, 200, 0), 1)
            m = np.array(b["points"]).mean(axis=0)
            cv2.putText(vis, str(b["id"]), (int(m[0]) - 6, int(m[1]) + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(vis, str(b["id"]), (int(m[0]) - 6, int(m[1]) + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(str(out), vis)
        self.status.config(text=f"Зображення розмітки збережено: {out}")


def selftest(image_path: str, annotations_path: str) -> int:
    """Перевірка побудови інтерфейсу без показу вікна."""
    root = tk.Tk()
    root.withdraw()
    app = AnnotationApp(root, image_path, annotations_path)
    app.current = [[100, 100], [160, 100], [160, 140], [100, 140]]
    app.on_motion(type("E", (), {"x": 200, "y": 200})())
    app.close_polygon()
    app.redraw()
    total = len(app.buildings)
    root.destroy()
    print(f"Self-test OK: вікно побудовано, полігонів у списку {total}, "
          f"знімок {app.w}x{app.h}")
    return 0


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    parser = argparse.ArgumentParser(description="Ручна розмітка корпусів полігонами")
    parser.add_argument("--image", default="data/kpi_campus.png")
    parser.add_argument("--annotations", default="data/annotations.json")
    parser.add_argument("--selftest", action="store_true",
                        help="перевірити побудову інтерфейсу і вийти")
    args = parser.parse_args()

    if args.selftest:
        return selftest(args.image, args.annotations)

    root = tk.Tk()
    AnnotationApp(root, args.image, args.annotations)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
