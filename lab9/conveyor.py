"""Конвеєрна лінія з рухомою текстурованою стрічкою та чергою шестерень.

Геометрія стрічки:
    - стрічка — видовжений паралелепіпед уздовж осі X: топ на y = 0,
      товщина 0.12 (y від -0.12 до 0);
    - текстура стрічки прокручується через матрицю текстурних координат
      (glMatrixMode(GL_TEXTURE) + glTranslatef) — візуально демонструє
      лінійний рух поверхні;
    - поперечні планки (cleats) рухаються разом зі стрічкою.

Черга шестерень:
    - шестерні з'являються на початку стрічки (x = -length/2) із випадковими
      параметрами (Domain Randomization);
    - рухаються вздовж осі X зі швидкістю стрічки та легко обертаються
      навколо власної осі (Z);
    - після виходу за межі стрічки шестерня видаляється разом із display list.
"""

from __future__ import annotations

import math
import random
from typing import List, Optional

import numpy as np
from OpenGL.GL import (
    GL_LINEAR,
    GL_LINEAR_MIPMAP_LINEAR,
    GL_MODELVIEW,
    GL_MODULATE,
    GL_QUADS,
    GL_REPEAT,
    GL_RGB,
    GL_TEXTURE,
    GL_TEXTURE_2D,
    GL_TEXTURE_ENV,
    GL_TEXTURE_ENV_MODE,
    GL_TEXTURE_MAG_FILTER,
    GL_TEXTURE_MIN_FILTER,
    GL_TEXTURE_WRAP_S,
    GL_TEXTURE_WRAP_T,
    GL_UNPACK_ALIGNMENT,
    GL_UNSIGNED_BYTE,
    glBegin,
    glBindTexture,
    glDeleteTextures,
    glDisable,
    glEnable,
    glEnd,
    glGenTextures,
    glGenerateMipmap,
    glMatrixMode,
    glLoadIdentity,
    glNormal3f,
    glPixelStorei,
    glTexCoord2f,
    glTexEnvi,
    glTexImage2D,
    glTexParameteri,
    glTranslatef,
    glVertex3f,
)

from gear_generator import Gear, Material, random_gear_params

# Матеріал гумової стрічки
BELT_MATERIAL = Material(
    "rubber",
    ambient=(0.04, 0.04, 0.04, 1.0),
    diffuse=(0.85, 0.85, 0.85, 1.0),
    specular=(0.06, 0.06, 0.06, 1.0),
    shininess=10.0,
)

# Матеріал металевої рами та роликів
FRAME_MATERIAL = Material(
    "frame_steel",
    ambient=(0.08, 0.09, 0.10, 1.0),
    diffuse=(0.30, 0.32, 0.35, 1.0),
    specular=(0.60, 0.62, 0.66, 1.0),
    shininess=48.0,
)


class Conveyor:
    """Конвеєр: стрічка, рама, ролики та керування чергою шестерень."""

    TOP_Y = 0.0  # рівень верхньої поверхні стрічки

    def __init__(
        self,
        rng: Optional[random.Random] = None,
        length: float = 6.0,
        width: float = 1.25,
        speed: float = 0.55,
        thickness: float = 0.12,
    ) -> None:
        self.rng = rng if rng is not None else random.Random(2024)
        self.length = float(length)
        self.width = float(width)
        self.speed = float(speed)
        self.thickness = float(thickness)

        self.start_x = -self.length / 2.0
        self.end_x = self.length / 2.0

        # накопичений зсув стрічки (для анімації текстури та планок)
        self.belt_offset = 0.0
        self.roller_radius = 0.10

        self.gears: List[Gear] = []
        self._texture_id = self._create_belt_texture()
        self._last_spawn_x = self.start_x

        # початкове наповнення конвеєра, щоб сцена не була порожньою
        x = self.start_x + 0.8
        while x < self.end_x - 0.6:
            params = random_gear_params(self.rng)
            radius = params.module * params.teeth / 2.0 + params.module
            if x + radius > self.end_x:
                break
            self.gears.append(
                Gear(params, position=(x, radius + self.TOP_Y, params.lateral))
            )
            x += 2.0 * radius + 0.35

    # -- текстура стрічки ---------------------------------------------------
    def _create_belt_texture(self, size: int = 256) -> int:
        """Процедурна текстура гуми з поперечними планками (numpy -> GL)."""
        rng = np.random.default_rng(11)
        base = np.full((size, size, 3), 58.0, dtype=np.float64)
        # дрібний шум гуми
        base += rng.normal(0.0, 5.0, (size, size, 1))

        # поперечні планки: варіюються вздовж довжини (стовпці, u)
        cols = np.arange(size)
        bars = (cols % 64) < 12
        base[:, bars, :] = 100.0

        # поздовжні канавки по краях стрічки (рядки, v)
        rows = np.arange(size)
        groove = (rows < 10) | (rows >= size - 10)
        base[groove, :, :] *= 0.62

        image = np.clip(base, 0.0, 255.0).astype(np.uint8)

        glPixelStorei(GL_UNPACK_ALIGNMENT, 1)
        tex = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, tex)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glTexImage2D(
            GL_TEXTURE_2D, 0, GL_RGB, size, size, 0,
            GL_RGB, GL_UNSIGNED_BYTE, image,
        )
        glGenerateMipmap(GL_TEXTURE_2D)
        glBindTexture(GL_TEXTURE_2D, 0)
        return tex

    def delete(self) -> None:
        """Звільнити текстуру та display lists усіх шестерень."""
        glDeleteTextures(1, [self._texture_id])
        for gear in self.gears:
            gear.delete()
        self.gears.clear()

    # -- оновлення сцени ----------------------------------------------------
    def update(self, dt: float) -> None:
        """Просунути стрічку вперед, шестерні — вздовж конвеєра."""
        self.belt_offset += self.speed * dt
        super_end = self.end_x

        alive: List[Gear] = []
        for gear in self.gears:
            gear.position[0] += self.speed * dt
            gear.update(dt)
            # шестерня повністю вийшла за межі стрічки — видаляємо
            if gear.position[0] - gear.radius <= super_end:
                alive.append(gear)
            else:
                gear.delete()
        self.gears = alive

        self._maybe_spawn()

    def _maybe_spawn(self) -> None:
        """Згенерувати нову шестерню на початку стрічки, якщо є місце."""
        params = random_gear_params(self.rng)
        radius = params.module * params.teeth / 2.0 + params.module

        if self.gears:
            last = self.gears[-1]
            # мінімальний зазор між шестернями, щоб вони не перекривались
            if last.position[0] - last.radius - radius < 0.22:
                return

        self.gears.append(
            Gear(params, position=(self.start_x, radius + self.TOP_Y, params.lateral))
        )

    def gear_count(self) -> int:
        return len(self.gears)

    # -- рендеринг ----------------------------------------------------------
    def draw(self) -> None:
        """Намалювати раму, ролики, стрічку, планки та шестерні."""
        self._draw_frame()
        self._draw_belt()
        self._draw_cleats()
        for gear in self.gears:
            gear.draw()

    def _draw_box(
        self,
        x0: float, x1: float,
        y0: float, y1: float,
        z0: float, z1: float,
    ) -> None:
        """Допоміжний паралелепіпед із плоскими нормалями граней."""
        glBegin(GL_QUADS)
        # +Y (верх)
        glNormal3f(0.0, 1.0, 0.0)
        glVertex3f(x0, y1, z0)
        glVertex3f(x1, y1, z0)
        glVertex3f(x1, y1, z1)
        glVertex3f(x0, y1, z1)
        # -Y (низ)
        glNormal3f(0.0, -1.0, 0.0)
        glVertex3f(x0, y0, z1)
        glVertex3f(x1, y0, z1)
        glVertex3f(x1, y0, z0)
        glVertex3f(x0, y0, z0)
        # +Z
        glNormal3f(0.0, 0.0, 1.0)
        glVertex3f(x0, y0, z1)
        glVertex3f(x1, y0, z1)
        glVertex3f(x1, y1, z1)
        glVertex3f(x0, y1, z1)
        # -Z
        glNormal3f(0.0, 0.0, -1.0)
        glVertex3f(x1, y0, z0)
        glVertex3f(x0, y0, z0)
        glVertex3f(x0, y1, z0)
        glVertex3f(x1, y1, z0)
        # +X
        glNormal3f(1.0, 0.0, 0.0)
        glVertex3f(x1, y0, z1)
        glVertex3f(x1, y0, z0)
        glVertex3f(x1, y1, z0)
        glVertex3f(x1, y1, z1)
        # -X
        glNormal3f(-1.0, 0.0, 0.0)
        glVertex3f(x0, y0, z0)
        glVertex3f(x0, y0, z1)
        glVertex3f(x0, y1, z1)
        glVertex3f(x0, y1, z0)
        glEnd()

    def _draw_cylinder_z(
        self,
        center_x: float,
        center_y: float,
        radius: float,
        z0: float,
        z1: float,
        segments: int = 32,
    ) -> None:
        """Циліндр з віссю вздовж Z (ролик конвеєра)."""
        glBegin(GL_QUADS)
        for i in range(segments):
            a0 = 2.0 * math.pi * i / segments
            a1 = 2.0 * math.pi * (i + 1) / segments
            c0, s0 = math.cos(a0), math.sin(a0)
            c1, s1 = math.cos(a1), math.sin(a1)
            glNormal3f(c0, s0, 0.0)
            glVertex3f(center_x + radius * c0, center_y + radius * s0, z0)
            glNormal3f(c1, s1, 0.0)
            glVertex3f(center_x + radius * c1, center_y + radius * s1, z0)
            glVertex3f(center_x + radius * c1, center_y + radius * s1, z1)
            glNormal3f(c0, s0, 0.0)
            glVertex3f(center_x + radius * c0, center_y + radius * s0, z1)
        glEnd()

    def _draw_frame(self) -> None:
        """Рама: бічні рейки, ролики на кінцях, ніжки."""
        FRAME_MATERIAL.apply()
        rail_z = self.width / 2.0 + 0.07
        rail_half = 0.05

        # бічні рейки
        self._draw_box(self.start_x, self.end_x, -0.30, -0.06,
                       rail_z - rail_half, rail_z + rail_half)
        self._draw_box(self.start_x, self.end_x, -0.30, -0.06,
                       -rail_z - rail_half, -rail_z + rail_half)

        # ролики на кінцях стрічки
        for sign in (-1.0, 1.0):
            cx = sign * (self.length / 2.0 - 0.04)
            self._draw_cylinder_z(cx, -0.12, self.roller_radius,
                                  -self.width / 2.0 - 0.04,
                                  self.width / 2.0 + 0.04)

        # ніжки до підлоги
        leg_half = 0.045
        for sx in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                cx = sx * (self.length / 2.0 - 0.35)
                cz = sz * rail_z
                self._draw_box(
                    cx - leg_half, cx + leg_half,
                    -1.0, -0.30,
                    cz - leg_half, cz + leg_half,
                )

    def _draw_belt(self) -> None:
        """Стрічка з прокручуваною текстурою (зсув текстурних координат)."""
        BELT_MATERIAL.apply()
        glEnable(GL_TEXTURE_2D)
        glBindTexture(GL_TEXTURE_2D, self._texture_id)
        glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_MODULATE)

        # зсув текстурних координат уздовж довжини стрічки
        glMatrixMode(GL_TEXTURE)
        glLoadIdentity()
        tex_scale = 0.60
        glTranslatef((self.belt_offset / tex_scale) % 1.0, 0.0, 0.0)
        glMatrixMode(GL_MODELVIEW)

        x0, x1 = self.start_x, self.end_x
        y0, y1 = -self.thickness, 0.0
        z0, z1 = -self.width / 2.0, self.width / 2.0
        u_repeat = self.length / tex_scale
        v_repeat = self.width / tex_scale

        glBegin(GL_QUADS)
        # верхня поверхня (текстура)
        glNormal3f(0.0, 1.0, 0.0)
        glTexCoord2f(0.0, 0.0)
        glVertex3f(x0, y1, z0)
        glTexCoord2f(u_repeat, 0.0)
        glVertex3f(x1, y1, z0)
        glTexCoord2f(u_repeat, v_repeat)
        glVertex3f(x1, y1, z1)
        glTexCoord2f(0.0, v_repeat)
        glVertex3f(x0, y1, z1)
        # бічні грані
        glNormal3f(0.0, 0.0, 1.0)
        glTexCoord2f(0.0, 0.0)
        glVertex3f(x0, y0, z1)
        glTexCoord2f(u_repeat, 0.0)
        glVertex3f(x1, y0, z1)
        glTexCoord2f(u_repeat, 0.2)
        glVertex3f(x1, y1, z1)
        glTexCoord2f(0.0, 0.2)
        glVertex3f(x0, y1, z1)

        glNormal3f(0.0, 0.0, -1.0)
        glTexCoord2f(0.0, 0.0)
        glVertex3f(x1, y0, z0)
        glTexCoord2f(u_repeat, 0.0)
        glVertex3f(x0, y0, z0)
        glTexCoord2f(u_repeat, 0.2)
        glVertex3f(x0, y1, z0)
        glTexCoord2f(0.0, 0.2)
        glVertex3f(x1, y1, z0)

        # нижня грань
        glNormal3f(0.0, -1.0, 0.0)
        glTexCoord2f(0.0, 0.0)
        glVertex3f(x0, y0, z1)
        glTexCoord2f(u_repeat, 0.0)
        glVertex3f(x1, y0, z1)
        glTexCoord2f(u_repeat, v_repeat)
        glVertex3f(x1, y0, z0)
        glTexCoord2f(0.0, v_repeat)
        glVertex3f(x0, y0, z0)

        # торці
        glNormal3f(1.0, 0.0, 0.0)
        glTexCoord2f(0.0, 0.0)
        glVertex3f(x1, y0, z1)
        glTexCoord2f(v_repeat, 0.0)
        glVertex3f(x1, y0, z0)
        glTexCoord2f(v_repeat, 0.2)
        glVertex3f(x1, y1, z0)
        glTexCoord2f(0.0, 0.2)
        glVertex3f(x1, y1, z1)

        glNormal3f(-1.0, 0.0, 0.0)
        glTexCoord2f(0.0, 0.0)
        glVertex3f(x0, y0, z0)
        glTexCoord2f(v_repeat, 0.0)
        glVertex3f(x0, y0, z1)
        glTexCoord2f(v_repeat, 0.2)
        glVertex3f(x0, y1, z1)
        glTexCoord2f(0.0, 0.2)
        glVertex3f(x0, y1, z0)
        glEnd()

        glBindTexture(GL_TEXTURE_2D, 0)
        glDisable(GL_TEXTURE_2D)

        # повертаємо ідентичність матриці текстур, щоб не впливати на інші об'єкти
        glMatrixMode(GL_TEXTURE)
        glLoadIdentity()
        glMatrixMode(GL_MODELVIEW)

    def _draw_cleats(self) -> None:
        """Поперечні планки, що рухаються разом зі стрічкою."""
        FRAME_MATERIAL.apply()
        period = 0.9
        count = int(self.length / period) + 2
        z0, z1 = -self.width / 2.0 + 0.02, self.width / 2.0 - 0.02
        for k in range(count):
            x = self.start_x + ((k * period + self.belt_offset) % (self.length + period))
            if x > self.end_x:
                continue
            self._draw_box(x - 0.03, x + 0.03, 0.0, 0.025, z0, z1)
