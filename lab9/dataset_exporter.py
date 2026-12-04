"""Автоматична генерація синтетичного датасету (YOLO) з OpenGL-сцени.

Пайплайн:
    1. glReadPixels — зчитуємо кадр із буфера OpenGL (RGB, початок координат
       у нижньому лівому куті) та перевертаємо у звичний порядок рядків;
    2. cv2.cvtColor — конвертуємо RGB -> BGR для OpenCV;
    3. для кожної шестерні проєктуємо її 3D-силует на площину екрана через
       gluProject і знаходимо 2D bounding box у пікселях;
    4. зберігаємо кадр у dataset/images, YOLO-анотацію в dataset/labels
       та візуальну перевірку (рамки через cv2.rectangle) у dataset/preview.

Математична модель проєкції 3D -> 2D (конвеєр перетворень):

    p_local --(M_gear)--> p_world --(V)--> p_view --(P)--> p_clip
    p_ndc = p_clip.xyz / p_clip.w
    x_px = (p_ndc.x + 1) / 2 * W + viewport.x
    y_px = (p_ndc.y + 1) / 2 * H + viewport.y        (початок — лівий нижній кут)
    y_img = H - y_px                                   (перехід до координат зображення)

де M_gear = T(position) * Rz(spin) — матриця моделі шестерні,
V — матриця виду (gluLookAt), P — матриця перспективної проєкції.

YOLO-анотація:
    class_id  x_center/W  y_center/H  width/W  height/H   (усі значення в [0, 1])
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from OpenGL.GL import (
    GL_MODELVIEW_MATRIX,
    GL_PACK_ALIGNMENT,
    GL_PROJECTION_MATRIX,
    GL_RGB,
    GL_UNSIGNED_BYTE,
    GL_VIEWPORT,
    glGetDoublev,
    glGetIntegerv,
    glPixelStorei,
    glReadPixels,
)

try:  # GLU може бути недоступна у деяких системах — тоді працює numpy-фолбек
    from OpenGL.GLU import gluProject as _glu_project

    _GLU_AVAILABLE = True
except Exception:  # pragma: no cover - залежить від системної libGLU
    _glu_project = None
    _GLU_AVAILABLE = False


def _matrix_from_gl(enum: int) -> np.ndarray:
    """Прочитати 4x4 матрицю OpenGL (column-major) як звичайну numpy-матрицю."""
    raw = np.array(glGetDoublev(enum), dtype=np.float64).reshape(4, 4)
    # glGetDoublev повертає column-major масив, reshape дає транспоновану матрицю
    return raw.T


def projection_matrix(
    points: np.ndarray,
    model: np.ndarray,
    proj: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Numpy-фолбек проєкції: повертає пікселі в NDC та w (для перевірки)."""
    ones = np.ones((len(points), 1), dtype=np.float64)
    local = np.hstack([points, ones])
    clip = (proj @ (model @ local.T)).T  # (N, 4)
    w = clip[:, 3]
    safe_w = np.where(np.abs(w) < 1e-9, 1e-9, w)
    ndc = clip[:, :3] / safe_w[:, None]
    return ndc, w


class DatasetExporter:
    """Зчитування кадрів OpenGL, YOLO-розмітка та збереження датасету."""

    def __init__(
        self,
        root: str | Path = "dataset",
        width: int = 1280,
        height: int = 720,
        class_names: Sequence[str] = ("gear",),
        jpeg_quality: int = 95,
    ) -> None:
        self.root = Path(root)
        self.width = int(width)
        self.height = int(height)
        self.class_names = tuple(class_names)
        self.jpeg_quality = int(jpeg_quality)
        self.saved = 0

        self.images_dir = self.root / "images"
        self.labels_dir = self.root / "labels"
        self.preview_dir = self.root / "preview"
        for directory in (self.images_dir, self.labels_dir, self.preview_dir):
            directory.mkdir(parents=True, exist_ok=True)

        # класи датасету (один клас — gear)
        (self.root / "classes.txt").write_text(
            "\n".join(self.class_names) + "\n", encoding="utf-8"
        )

    # -- зчитування кадру ---------------------------------------------------
    def grab_frame(self) -> np.ndarray:
        """Зчитати кадр із буфера OpenGL та повернути його у BGR (OpenCV)."""
        glPixelStorei(GL_PACK_ALIGNMENT, 1)
        raw = glReadPixels(
            0, 0, self.width, self.height,
            GL_RGB, GL_UNSIGNED_BYTE,
        )
        frame = np.frombuffer(raw, dtype=np.uint8).reshape(self.height, self.width, 3)
        # OpenGL віддає кадр знизу вгору — перевертаємо
        frame = frame[::-1]
        return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    # -- проєкція 3D -> 2D --------------------------------------------------
    def _project_points(
        self,
        points: np.ndarray,
        model: np.ndarray,
        proj: np.ndarray,
        viewport: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Спроєктувати точки через gluProject (з numpy-фолбеком).

        Повертає (піксельні координати Nx2 у системі зображення, маска видимості).
        """
        n = len(points)
        pixels = np.zeros((n, 2), dtype=np.float64)
        visible = np.zeros(n, dtype=bool)

        # Перевірка w > 0 та глибини в NDC (точки за камерою -> невидимі)
        ndc, w = projection_matrix(points, model, proj)
        in_front = w > 1e-6
        depth_ok = in_front & (ndc[:, 2] >= -1.0) & (ndc[:, 2] <= 1.0)

        if _GLU_AVAILABLE and _glu_project is not None:
            # gluProject очікує column-major масиви
            model_col = np.ascontiguousarray(model.T, dtype=np.float64)
            proj_col = np.ascontiguousarray(proj.T, dtype=np.float64)
            viewport_f = np.asarray(viewport, dtype=np.float64)
            for i in range(n):
                if not depth_ok[i]:
                    continue
                try:
                    wx, wy, wz = _glu_project(
                        float(points[i, 0]),
                        float(points[i, 1]),
                        float(points[i, 2]),
                        model_col,
                        proj_col,
                        viewport_f,
                    )
                except Exception:  # GLU відсутня в рантаймі — переходимо на numpy
                    return self._project_points_numpy(points, ndc, depth_ok, viewport)
                # glReadPixels дає зображення з початком у лівому нижньому куті
                pixels[i, 0] = viewport[0] + wx
                pixels[i, 1] = viewport[1] + wy
                visible[i] = depth_ok[i] and (0.0 <= wz <= 1.0)
            return pixels, visible

        return self._project_points_numpy(points, ndc, depth_ok, viewport)

    def _project_points_numpy(
        self,
        points: np.ndarray,
        ndc: np.ndarray,
        mask: np.ndarray,
        viewport: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Numpy-фолбек: переносимо NDC у пікселі wiewport-а."""
        pixels = np.zeros((len(points), 2), dtype=np.float64)
        vx, vy, vw, vh = [float(v) for v in viewport]
        pixels[:, 0] = vx + (ndc[:, 0] + 1.0) * 0.5 * vw
        pixels[:, 1] = vy + (ndc[:, 1] + 1.0) * 0.5 * vh
        return pixels, mask

    def _gear_bbox(
        self,
        gear,
        viewport: np.ndarray,
        modelview: np.ndarray,
        proj: np.ndarray,
    ) -> Optional[Tuple[float, float, float, float]]:
        """Знайти 2D bounding box шестерні (x_min, y_min, x_max, y_max) у пікселях."""
        # силует шестерні: усі точки профілю на обох торцях — максимальна точність
        points = gear.silhouette

        world_model = modelview @ gear.model_matrix()
        pixels, visible = self._project_points(points, world_model, proj, viewport)

        if not visible.any():
            return None

        xs = pixels[visible, 0]
        ys = pixels[visible, 1]

        x_min = float(np.clip(xs.min(), 0.0, self.width))
        x_max = float(np.clip(xs.max(), 0.0, self.width))
        # GL-координата Y напрямлена вгору, зображення — вниз
        y_min = float(np.clip(self.height - ys.max(), 0.0, self.height))
        y_max = float(np.clip(self.height - ys.min(), 0.0, self.height))

        if x_max - x_min < 3.0 or y_max - y_min < 3.0:
            return None
        return x_min, y_min, x_max, y_max

    # -- захоплення ---------------------------------------------------------
    def capture(
        self,
        gears: Iterable,
        save: bool = True,
    ) -> Tuple[np.ndarray, List[Tuple[int, float, float, float, float]]]:
        """Зчитати кадр, обчислити bbox-и та (за потреби) зберегти датасет.

        Повертає (BGR-кадр, список анотацій (class_id, x, y, w, h) у пікселях).
        """
        viewport = np.array(glGetIntegerv(GL_VIEWPORT), dtype=np.float64)
        modelview = _matrix_from_gl(GL_MODELVIEW_MATRIX)
        proj = _matrix_from_gl(GL_PROJECTION_MATRIX)

        frame = self.grab_frame()

        detections: List[Tuple[int, float, float, float, float]] = []
        for gear in gears:
            box = self._gear_bbox(gear, viewport, modelview, proj)
            if box is None:
                continue
            x_min, y_min, x_max, y_max = box
            detections.append((0, x_min, y_min, x_max, y_max))

        if save:
            self._save(frame, detections)

        return frame, detections

    def _save(
        self,
        frame: np.ndarray,
        detections: List[Tuple[int, float, float, float, float]],
    ) -> None:
        """Зберегти кадр, YOLO-анотацію та preview із намальованими рамками."""
        index = self.saved
        stem = f"frame_{index:06d}"

        image_path = self.images_dir / f"{stem}.jpg"
        cv2.imwrite(
            str(image_path),
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality],
        )

        # YOLO: class x_center y_center w h (нормалізовано 0..1)
        lines: List[str] = []
        preview = frame.copy()
        for class_id, x_min, y_min, x_max, y_max in detections:
            bw = x_max - x_min
            bh = y_max - y_min
            cx = x_min + bw * 0.5
            cy = y_min + bh * 0.5
            lines.append(
                f"{class_id} "
                f"{cx / self.width:.6f} {cy / self.height:.6f} "
                f"{bw / self.width:.6f} {bh / self.height:.6f}"
            )
            cv2.rectangle(
                preview,
                (int(round(x_min)), int(round(y_min))),
                (int(round(x_max)), int(round(y_max))),
                (0, 255, 0),
                2,
            )
            cv2.putText(
                preview,
                f"{self.class_names[class_id]} {len(lines) - 1}",
                (int(round(x_min)), int(round(y_min)) - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
                cv2.LINE_AA,
            )

        (self.labels_dir / f"{stem}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
        )
        cv2.imwrite(
            str(self.preview_dir / f"{stem}.jpg"),
            preview,
            [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality],
        )

        self.saved = index + 1

    # -- допоміжне ----------------------------------------------------------
    def resize(self, width: int, height: int) -> None:
        """Оновити розмір кадру після зміни розмірів вікна."""
        self.width = int(width)
        self.height = int(height)

    def output_size(self) -> Tuple[int, int]:
        return self.width, self.height

    def summary(self) -> str:
        return (
            f"Датасет: {self.root.resolve()} | кадрів: {self.saved} | "
            f"класів: {', '.join(self.class_names)}"
        )
