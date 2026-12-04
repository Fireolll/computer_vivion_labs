"""Головна точка входу: 3D-сцена конвеєра з шестернями та синтетичний датасет.

Керування:
    R     — старт/пауза запису кадрів датасету
    S     — зберегти один кадр (snapshot)
    ESC   — вихід
    ЛКМ   — обертання камери (орбіта)
    колесо — зумування камери
    стрілки — обертання камери клавіатурою

Автоматичний збір:
    python main.py --frames 100 --headless
    збирає 100 кадрів автоматично (без вікна) і завершується.

Математична модель камери (спостерігач):
    eye = target + d * [cos(pitch) * sin(yaw),
                        sin(pitch),
                        cos(pitch) * cos(yaw)]
    V = lookAt(eye, target, up)        (матриця виду)
    P = perspective(fov, aspect, near, far)   (перспективна проєкція)
    Перетворення: p_clip = P * V * M * p_local, потім перспективний поділ.
"""

from __future__ import annotations

import argparse
import math
import sys
from typing import List, Optional, Sequence, Tuple

import cv2
import glfw
import numpy as np
from OpenGL.GL import (
    GL_AMBIENT,
    GL_BLEND,
    GL_COLOR_BUFFER_BIT,
    GL_DEPTH_BUFFER_BIT,
    GL_DEPTH_TEST,
    GL_DIFFUSE,
    GL_FRONT_AND_BACK,
    GL_LIGHT0,
    GL_LIGHT1,
    GL_LEQUAL,
    GL_LIGHTING,
    GL_LIGHT_MODEL_AMBIENT,
    GL_LIGHT_MODEL_LOCAL_VIEWER,
    GL_LINEAR,
    GL_MULTISAMPLE,
    GL_MODELVIEW,
    GL_NORMALIZE,
    GL_ONE_MINUS_SRC_ALPHA,
    GL_POSITION,
    GL_PROJECTION,
    GL_QUADS,
    GL_REPLACE,
    GL_RGBA,
    GL_SPECULAR,
    GL_SMOOTH,
    GL_SRC_ALPHA,
    GL_TEXTURE_2D,
    GL_TEXTURE_ENV,
    GL_TEXTURE_ENV_MODE,
    GL_TEXTURE_MAG_FILTER,
    GL_TEXTURE_MIN_FILTER,
    GL_UNPACK_ALIGNMENT,
    GL_UNSIGNED_BYTE,
    glBegin,
    glBindTexture,
    glBlendFunc,
    glClear,
    glClearColor,
    glDeleteTextures,
    glDepthFunc,
    glDisable,
    glEnable,
    glEnd,
    glGenTextures,
    glLightModelfv,
    glLightfv,
    glLoadIdentity,
    glLoadMatrixd,
    glMaterialfv,
    glMatrixMode,
    glNormal3f,
    glOrtho,
    glPixelStorei,
    glPopMatrix,
    glPushMatrix,
    glShadeModel,
    glTexCoord2f,
    glTexEnvi,
    glTexImage2D,
    glTexParameteri,
    glVertex3f,
    glViewport,
)

from conveyor import Conveyor
from dataset_exporter import DatasetExporter

TITLE = "3D Computer Vision — Synthetic Gear Conveyor (lab 9)"


# ---------------------------------------------------------------------------
# Математика камери
# ---------------------------------------------------------------------------
def perspective(fovy_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
    """Матриця перспективної проєкції (як gluPerspective).

    f = 1 / tan(fovy/2);  P[0][0] = f/aspect;  P[1][1] = f
    P[2][2] = (far + near) / (near - far)
    P[2][3] = 2 * far * near / (near - far);  P[3][2] = -1
    """
    f = 1.0 / math.tan(math.radians(fovy_deg) / 2.0)
    m = np.zeros((4, 4), dtype=np.float64)
    m[0, 0] = f / max(aspect, 1e-6)
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Матриця виду gluLookAt (права система координат, камера дивиться на -Z)."""
    forward = target - eye
    forward = forward / (np.linalg.norm(forward) or 1.0)
    side = np.cross(forward, up)
    side = side / (np.linalg.norm(side) or 1.0)
    upv = np.cross(side, forward)

    m = np.eye(4, dtype=np.float64)
    m[0, :3] = side
    m[1, :3] = upv
    m[2, :3] = -forward
    m[0, 3] = -float(np.dot(side, eye))
    m[1, 3] = -float(np.dot(upv, eye))
    m[2, 3] = float(np.dot(forward, eye))
    return m


def load_matrix(matrix: np.ndarray) -> None:
    """Завантажити numpy-матрицю в поточний режим OpenGL (column-major)."""
    glLoadMatrixd(np.ascontiguousarray(matrix.T, dtype=np.float64))


# ---------------------------------------------------------------------------
# HUD (2D-накладення поверх 3D-сцени через cv2 -> текстура)
# ---------------------------------------------------------------------------
class HudOverlay:
    """HUD-інтерфейс: FPS, кількість збережених кадрів, статус запису."""

    HEIGHT = 108

    def __init__(self, width: int, height: int) -> None:
        self.width = int(width)
        self.height = int(height)
        self.texture = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, self.texture)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glBindTexture(GL_TEXTURE_2D, 0)
        self._key: Optional[Tuple[str, ...]] = None

    def delete(self) -> None:
        glDeleteTextures(1, [self.texture])

    def update(self, lines: Sequence[Tuple[str, Tuple[int, int, int]]]) -> None:
        """Оновити текстуру HUD, якщо змінився текст."""
        key = tuple(line for line, _ in lines)
        if key == self._key:
            return
        image = np.zeros((self.HEIGHT, self.width, 4), dtype=np.uint8)
        for i, (text, color) in enumerate(lines):
            cv2.putText(
                image, text, (16, 30 + i * 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.66,
                (color[2], color[1], color[0], 255),
                1, cv2.LINE_AA,
            )
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
        glBindTexture(GL_TEXTURE_2D, self.texture)
        glTexImage2D(
            GL_TEXTURE_2D, 0, GL_RGBA, self.width, self.HEIGHT, 0,
            GL_RGBA, GL_UNSIGNED_BYTE, image,
        )
        glBindTexture(GL_TEXTURE_2D, 0)
        self._key = key

    def draw(self) -> None:
        """Намалювати HUD у 2D-ортографічній проєкції."""
        glMatrixMode(GL_PROJECTION)
        glPushMatrix()
        glLoadIdentity()
        # ортографічна проєкція в пікселях вікна: (0,0) — лівий верхній кут
        glOrtho(0.0, float(self.width), float(self.height), 0.0, -1.0, 1.0)
        glMatrixMode(GL_MODELVIEW)
        glPushMatrix()
        glLoadIdentity()

        glDisable(GL_DEPTH_TEST)
        glDisable(GL_LIGHTING)
        glEnable(GL_TEXTURE_2D)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_REPLACE)
        glBindTexture(GL_TEXTURE_2D, self.texture)

        w = float(self.width)
        h = float(self.HEIGHT)
        glBegin(GL_QUADS)
        glTexCoord2f(0.0, 0.0)
        glVertex3f(0.0, 0.0, 0.0)
        glTexCoord2f(1.0, 0.0)
        glVertex3f(w, 0.0, 0.0)
        glTexCoord2f(1.0, 1.0)
        glVertex3f(w, h, 0.0)
        glTexCoord2f(0.0, 1.0)
        glVertex3f(0.0, h, 0.0)
        glEnd()

        glBindTexture(GL_TEXTURE_2D, 0)
        glDisable(GL_TEXTURE_2D)
        glDisable(GL_BLEND)
        glEnable(GL_LIGHTING)
        glEnable(GL_DEPTH_TEST)

        glPopMatrix()
        glMatrixMode(GL_PROJECTION)
        glPopMatrix()
        glMatrixMode(GL_MODELVIEW)


# ---------------------------------------------------------------------------
# Додаток
# ---------------------------------------------------------------------------
class App:
    """Стан сцени, камери, вводу та запису датасету."""

    def __init__(self, window, args: argparse.Namespace) -> None:
        self.window = window
        self.args = args
        self.width = int(args.width)
        self.height = int(args.height)
        self.fov = float(args.fov)

        # камера-спостерігач (фіксована, з інтерактивним обертанням/зумом)
        self.target = np.array([0.0, 0.50, 0.0], dtype=np.float64)
        self.yaw = -16.0
        self.pitch = 13.0
        self.distance = 5.7

        import random

        self.rng = random.Random(args.seed)
        self.conveyor = Conveyor(rng=self.rng)
        self.exporter = DatasetExporter(
            root=args.out,
            width=self.width,
            height=self.height,
        )
        self.hud = HudOverlay(self.width, self.height)

        self.recording = args.frames > 0
        self.pending_snapshot = False
        self.next_capture = 0.0
        self.last_time = glfw.get_time()
        self.start_time = self.last_time
        self.fps = 0.0
        self.auto_limit = int(args.frames)
        self.done = False

        self.mouse_down = False
        self.last_cursor: Tuple[float, float] = (0.0, 0.0)

        glEnable(GL_DEPTH_TEST)
        glDepthFunc(GL_LEQUAL)
        glEnable(GL_MULTISAMPLE)
        glEnable(GL_LIGHTING)
        glEnable(GL_LIGHT0)
        glEnable(GL_LIGHT1)
        # нормалізуємо нормалі після масштабування (потрібно для освітлення)
        glEnable(GL_NORMALIZE)
        glShadeModel(GL_SMOOTH)

        # глобальне фонове світло (ambient) — модель освітлення Фонга
        glLightModelfv(GL_LIGHT_MODEL_AMBIENT, [0.20, 0.21, 0.24, 1.0])
        glLightModelfv(GL_LIGHT_MODEL_LOCAL_VIEWER, 1.0)

        self._bind_callbacks()

    # -- камера -------------------------------------------------------------
    def camera_eye(self) -> np.ndarray:
        cy = math.radians(self.pitch)
        cx = math.radians(self.yaw)
        direction = np.array(
            [math.cos(cy) * math.sin(cx), math.sin(cy), math.cos(cy) * math.cos(cx)],
            dtype=np.float64,
        )
        return self.target + direction * self.distance

    # -- освітлення ---------------------------------------------------------
    def apply_lights(self) -> None:
        """Позиції джерел світла (модель Фонга) у світових координатах."""
        glLightfv(GL_LIGHT0, GL_POSITION, [4.5, 7.0, 5.5, 1.0])
        glLightfv(GL_LIGHT0, GL_DIFFUSE, [0.95, 0.94, 0.90, 1.0])
        glLightfv(GL_LIGHT0, GL_SPECULAR, [1.0, 1.0, 1.0, 1.0])
        glLightfv(GL_LIGHT0, GL_AMBIENT, [0.0, 0.0, 0.0, 1.0])

        glLightfv(GL_LIGHT1, GL_POSITION, [-5.0, 2.5, -4.0, 1.0])
        glLightfv(GL_LIGHT1, GL_DIFFUSE, [0.26, 0.30, 0.38, 1.0])
        glLightfv(GL_LIGHT1, GL_SPECULAR, [0.15, 0.16, 0.18, 1.0])
        glLightfv(GL_LIGHT1, GL_AMBIENT, [0.0, 0.0, 0.0, 1.0])

    # -- підлога ------------------------------------------------------------
    @staticmethod
    def draw_floor() -> None:
        from OpenGL.GL import GL_DIFFUSE, GL_FRONT_AND_BACK, GL_SHININESS, GL_SPECULAR

        glMaterialfv(GL_FRONT_AND_BACK, GL_AMBIENT, [0.03, 0.03, 0.03, 1.0])
        glMaterialfv(GL_FRONT_AND_BACK, GL_DIFFUSE, [0.10, 0.10, 0.12, 1.0])
        glMaterialfv(GL_FRONT_AND_BACK, GL_SPECULAR, [0.05, 0.05, 0.05, 1.0])
        glMaterialfv(GL_FRONT_AND_BACK, GL_SHININESS, [12.0])
        glBegin(GL_QUADS)
        glNormal3f(0.0, 1.0, 0.0)
        glVertex3f(-25.0, -1.0, 25.0)
        glVertex3f(25.0, -1.0, 25.0)
        glVertex3f(25.0, -1.0, -25.0)
        glVertex3f(-25.0, -1.0, -25.0)
        glEnd()

    # -- рендеринг ----------------------------------------------------------
    def render_scene(self) -> None:
        """Намалювати 3D-сцену без HUD (саме цей кадр потрапляє в датасет)."""
        glViewport(0, 0, self.width, self.height)
        glClearColor(0.09, 0.10, 0.12, 1.0)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        aspect = self.width / max(self.height, 1)
        proj = perspective(self.fov, aspect, 0.1, 100.0)
        view = look_at(self.camera_eye(), self.target, np.array([0.0, 1.0, 0.0]))

        glMatrixMode(GL_PROJECTION)
        load_matrix(proj)
        glMatrixMode(GL_MODELVIEW)
        load_matrix(view)

        self.apply_lights()
        self.draw_floor()
        self.conveyor.draw()

    def draw_hud(self) -> None:
        """HUD малюється після знімка, щоб не потрапляти в кадри датасету."""
        self.hud.update(self.hud_lines())
        self.hud.draw()

    def hud_lines(self) -> List[Tuple[str, Tuple[int, int, int]]]:
        rec = "ON" if self.recording else "OFF"
        return [
            (
                f"FPS {self.fps:5.1f}   REC {rec:3s}   SAVED {self.exporter.saved:4d}"
                f"   GEARS {self.conveyor.gear_count():2d}",
                (140, 255, 160),
            ),
            (
                "R record on/off   S snapshot   ESC exit   "
                "LMB drag orbit   wheel zoom",
                (235, 235, 235),
            ),
            (
                "Synthetic dataset: OpenGL frame + gluProject bboxes -> YOLO labels",
                (170, 182, 200),
            ),
        ]

    # -- кадри --------------------------------------------------------------
    def capture(self) -> None:
        self.exporter.capture(self.conveyor.gears, save=True)
        if self.auto_limit > 0 and self.exporter.saved >= self.auto_limit:
            self.done = True

    # -- цикл ---------------------------------------------------------------
    def run(self) -> None:
        swap = (not self.args.headless)
        while not glfw.window_should_close(self.window) and not self.done:
            now = glfw.get_time()
            dt = min(now - self.last_time, 0.1)
            self.last_time = now

            if dt > 1e-4:
                self.fps = 0.9 * self.fps + 0.1 * (1.0 / dt)

            glfw.poll_events()
            self.conveyor.update(dt)
            self.render_scene()

            # знімок робимо ДО малювання HUD, щоб у кадрі була лише 3D-сцена
            if self.pending_snapshot:
                self.pending_snapshot = False
                self.capture()
            elif self.recording and now >= self.next_capture:
                self.capture()
                self.next_capture = now + float(self.args.capture_interval)

            self.draw_hud()

            if swap:
                glfw.swap_buffers(self.window)

        self.conveyor.delete()
        self.hud.delete()
        print(self.exporter.summary())

    # -- ввід ---------------------------------------------------------------
    def _bind_callbacks(self) -> None:
        glfw.set_key_callback(self.window, self.on_key)
        glfw.set_mouse_button_callback(self.window, self.on_mouse_button)
        glfw.set_cursor_pos_callback(self.window, self.on_cursor)
        glfw.set_scroll_callback(self.window, self.on_scroll)
        glfw.set_framebuffer_size_callback(self.window, self.on_resize)

    def on_key(self, window, key, scancode, action, mods) -> None:
        if action != glfw.PRESS and action != glfw.REPEAT:
            return
        if key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(window, True)
        elif key == glfw.KEY_R and action == glfw.PRESS:
            self.recording = not self.recording
            self.next_capture = glfw.get_time()
        elif key == glfw.KEY_S and action == glfw.PRESS:
            # знімок виконується в циклі після рендерингу сцени (без HUD)
            self.pending_snapshot = True
        elif key in (glfw.KEY_LEFT, glfw.KEY_RIGHT, glfw.KEY_UP, glfw.KEY_DOWN):
            step = 2.5
            if key == glfw.KEY_LEFT:
                self.yaw -= step
            elif key == glfw.KEY_RIGHT:
                self.yaw += step
            elif key == glfw.KEY_UP:
                self.pitch = min(78.0, self.pitch + step)
            else:
                self.pitch = max(-8.0, self.pitch - step)

    def on_mouse_button(self, window, button, action, mods) -> None:
        if button != glfw.MOUSE_BUTTON_LEFT:
            return
        if action == glfw.PRESS:
            self.mouse_down = True
            self.last_cursor = glfw.get_cursor_pos(window)
        elif action == glfw.RELEASE:
            self.mouse_down = False

    def on_cursor(self, window, xpos, ypos) -> None:
        if not self.mouse_down:
            self.last_cursor = (xpos, ypos)
            return
        dx = xpos - self.last_cursor[0]
        dy = ypos - self.last_cursor[1]
        self.last_cursor = (xpos, ypos)
        self.yaw += dx * 0.28
        self.pitch = max(-8.0, min(78.0, self.pitch + dy * 0.22))

    def on_scroll(self, window, xoffset, yoffset) -> None:
        self.distance = max(2.5, min(16.0, self.distance * math.exp(-yoffset * 0.10)))

    def on_resize(self, window, width, height) -> None:
        if width <= 0 or height <= 0:
            return
        self.width = int(width)
        self.height = int(height)
        self.exporter.resize(self.width, self.height)
        # перестворюємо HUD-текстуру під новий розмір
        self.hud.delete()
        self.hud = HudOverlay(self.width, self.height)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="3D Computer Vision: синтетичний датасет шестерень на конвеєрі",
    )
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--out", type=str, default="dataset",
                        help="корінь датасету (dataset/)")
    parser.add_argument("--frames", type=int, default=0,
                        help="автоматично зібрати N кадрів і вийти (0 — вимкнено)")
    parser.add_argument("--capture-interval", type=float, default=0.4,
                        help="інтервал між кадрами, с")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fov", type=float, default=50.0)
    parser.add_argument("--headless", action="store_true",
                        help="приховане вікно (без видимого GLFW-вікна)")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    # Windows-консоль за замовчуванням у cp1252 — перемикаємо на UTF-8,
    # щоб українські повідомлення не спричиняли UnicodeEncodeError.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    args = parse_args(argv)

    if not glfw.init():
        raise SystemExit("Не вдалося ініціалізувати GLFW")

    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 2)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 1)
    glfw.window_hint(glfw.SAMPLES, 4)
    glfw.window_hint(glfw.VISIBLE, glfw.FALSE if args.headless else glfw.TRUE)

    window = glfw.create_window(args.width, args.height, TITLE, None, None)
    if not window:
        glfw.terminate()
        raise SystemExit("Не вдалося створити вікно OpenGL")

    glfw.make_context_current(window)
    # у headless-режимі vsync не потрібен — генерація датасету йде швидше
    glfw.swap_interval(0 if args.headless else 1)

    app = App(window, args)
    try:
        app.run()
    finally:
        glfw.destroy_window(window)
        glfw.terminate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
