"""Процедурна генерація 3D-моделі циліндричної прямозубої шестерні.

Математична модель побудови профілю зубця
=========================================
Прямозуба (spur) шестерня описується модулем m, кількістю зубців z та
стандартним кутом тиску alpha = 20° (ISO 53 / DIN 867):

    ділильний радіус      r_p = m * z / 2
    основний радіус       r_b = r_p * cos(alpha)
    радіус вершин         r_a = r_p + m            (addendum = 1.0 * m)
    радіус западин        r_f = r_p - 1.25 * m      (dedendum = 1.25 * m)

Бічна поверхня зубця — евольвента основного кола.  Параметрично:

    x(t) = r_b * (cos t + t * sin t)
    y(t) = r_b * (sin t - t * cos t)
    r(t) = r_b * sqrt(1 + t^2)

Полярний кут точки евольвенти (функція евольвенти, involute function):

    inv(t) = t - atan(t)

Кут фланця зубця, що відповідає радіусу r (t(r) = sqrt((r/r_b)^2 - 1)):

    theta(r) = theta_p + inv(t_p) - inv(t(r)),   t_p = t(r_p)

де theta_p = pi / (2 z) — половина кутової товщини зубця по ділильному колу.
Тоді зуб, центр якого має кут phi0, має правий/лівий фланці під кутами
phi0 - theta(r) та phi0 + theta(r), а дуга вершини — ± theta(r_a).

Перехід від основного кола до западин (r < r_b) моделюється радіальною
ділянкою фланця (кут не змінюється) — наближення галтелі (філе) зубця.

Об'ємне тіло утворюється обертанням/видавлюванням (revolve) вздовж осі Z:
    - центральний отвір (ступиця)   — циліндр із нормалями всередину;
    - полотно (web)                — тонкий диск між ступицею та вінцем;
    - вінець (rim) з зубцями       — профіль зубчастого колеса;
    - торці (caps)                 — плоскі кільця/зіркоподібні грані.

Нормалі обчислюються аналітично (analytic normals):
    - циліндри   — радіальна нормаль у кожній вершині (гладке затенення);
    - бічні стінки зубців — нормаль ребра профілю (dy, -dx, 0) (фасетне
      затенення, що підкреслює метал на зубцях);
    - плоскі торці — нормаль (0, 0, ±1).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from OpenGL.GL import (
    GL_AMBIENT,
    GL_COMPILE,
    GL_DIFFUSE,
    GL_QUADS,
    GL_SHININESS,
    GL_SPECULAR,
    glBegin,
    glCallList,
    glDeleteLists,
    glEnd,
    glEndList,
    glGenLists,
    glMaterialfv,
    glMultMatrixd,
    glNewList,
    glNormal3f,
    glPopMatrix,
    glPushMatrix,
    glVertex3f,
)


# ---------------------------------------------------------------------------
# Матеріали (модель освітлення Фонга: ambient / diffuse / specular / shininess)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Material:
    """Параметри матеріалу для glMaterialfv (модель Фонга)."""

    name: str
    ambient: Tuple[float, float, float, float]
    diffuse: Tuple[float, float, float, float]
    specular: Tuple[float, float, float, float]
    shininess: float

    def apply(self) -> None:
        """Застосувати матеріал до передньої та задньої граней."""
        from OpenGL.GL import GL_FRONT_AND_BACK

        glMaterialfv(GL_FRONT_AND_BACK, GL_AMBIENT, self.ambient)
        glMaterialfv(GL_FRONT_AND_BACK, GL_DIFFUSE, self.diffuse)
        glMaterialfv(GL_FRONT_AND_BACK, GL_SPECULAR, self.specular)
        glMaterialfv(GL_FRONT_AND_BACK, GL_SHININESS, [self.shininess])


MATERIALS: Dict[str, Material] = {
    "steel": Material(
        "steel",
        ambient=(0.11, 0.12, 0.14, 1.0),
        diffuse=(0.55, 0.58, 0.62, 1.0),
        specular=(0.95, 0.96, 1.00, 1.0),
        shininess=96.0,  # полірована сталь — вузький та яскравий блік
    ),
    "brass": Material(
        "brass",
        ambient=(0.18, 0.13, 0.05, 1.0),
        diffuse=(0.72, 0.56, 0.20, 1.0),
        specular=(0.95, 0.85, 0.55, 1.0),
        shininess=72.0,
    ),
    "cast_iron": Material(
        "cast_iron",
        ambient=(0.09, 0.09, 0.09, 1.0),
        diffuse=(0.32, 0.31, 0.30, 1.0),
        specular=(0.45, 0.45, 0.45, 1.0),
        shininess=28.0,  # чавун — матовий, широкий блік
    ),
}

MATERIAL_NAMES: Tuple[str, ...] = tuple(MATERIALS.keys())


# ---------------------------------------------------------------------------
# Процедурні параметри шестерні (Domain Randomization)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GearParams:
    """Випадкові параметри шестерні для синтетичного датасету."""

    teeth: int
    module: float
    width: float
    material: str
    spin_speed: float  # град/с — легке обертання навколо власної осі
    lateral: float     # зсув уздовж осі стрічки (Z), у межах ширини стрічки


def random_gear_params(rng: random.Random) -> GearParams:
    """Згенерувати випадкові геометричні/матеріальні параметри шестерні.

    Domain Randomization: різний радіус, кількість зубців, висота, матеріал металу
    та випадковий початковий кут повороту (кут задається окремо, у Gear).
    """
    return GearParams(
        teeth=int(rng.randint(9, 18)),
        module=float(rng.uniform(0.055, 0.080)),
        width=float(rng.uniform(0.14, 0.22)),
        material=rng.choice(MATERIAL_NAMES),
        spin_speed=float(rng.uniform(-28.0, 28.0)),
        lateral=float(rng.uniform(-0.34, 0.34)),
    )


# ---------------------------------------------------------------------------
# Допоміжні математичні функції профілю
# ---------------------------------------------------------------------------
def involute(t: float) -> float:
    """Функція евольвенти: inv(t) = t - atan(t)."""
    return t - math.atan(t)


def build_tooth_profile(
    teeth: int,
    module: float,
    alpha_deg: float = 20.0,
    flank_samples: int = 6,
    arc_samples: int = 4,
) -> Tuple[np.ndarray, float, float, float]:
    """Побудувати 2D-профіль зубчастого вінця (замкнений багатокутник).

    Повертає (profile Nx2, r_f, r_p, r_a).  Точки впорядковані проти
    годинникової стрілки, полярні кути монотонно зростають.
    """
    alpha = math.radians(alpha_deg)
    r_p = module * teeth / 2.0
    r_b = r_p * math.cos(alpha)
    r_a = r_p + module  # addendum
    r_f = max(r_p - 1.25 * module, 0.0)  # dedendum

    # t_p — параметр евольвенти на ділильному колі
    t_p = math.sqrt(max((r_p / r_b) ** 2 - 1.0, 0.0))
    inv_p = involute(t_p)
    psi = math.pi / (2.0 * teeth)  # половина кутової товщини зубця
    t_a = math.sqrt(max((r_a / r_b) ** 2 - 1.0, 0.0))

    def theta(r: float) -> float:
        """Кут фланця зубця для радіуса r: theta(r) = psi + inv(t_p) - inv(t(r))."""
        if r <= r_b:
            # нижче основного кола — радіальна (пряма) ділянка фланця
            return psi + inv_p
        t = math.sqrt((r / r_b) ** 2 - 1.0)
        return psi + inv_p - involute(t)

    # Радіуси семплювання фланця: від кореня (r_f) до вершини (r_a).
    # Ділянка r < r_b — пряма; вище — власне евольвента, тому семплюємо
    # рівномірно за параметром t для кращої геометрії біля основи.
    r_lo = max(r_f, r_b)
    t_lo = math.sqrt(max((r_lo / r_b) ** 2 - 1.0, 0.0))
    flank_radii: List[float] = []
    if r_f < r_b - 1e-9:
        flank_radii.append(r_f)
    for k in range(flank_samples + 1):
        tt = t_lo + (t_a - t_lo) * (k / flank_samples)
        flank_radii.append(r_b * math.sqrt(1.0 + tt * tt))

    points: List[Tuple[float, float]] = []

    def push(radius: float, angle: float) -> None:
        x = radius * math.cos(angle)
        y = radius * math.sin(angle)
        if points:
            px, py = points[-1]
            if (x - px) ** 2 + (y - py) ** 2 < 1e-12:
                return  # пропускаємо дублікати вершин
        points.append((x, y))

    pitch_step = 2.0 * math.pi / teeth
    theta_f = theta(r_f)
    theta_a = theta(r_a)

    for i in range(teeth):
        phi0 = i * pitch_step
        # 1) дуга западини: від середини западини до правого фланця
        a0 = phi0 - pitch_step / 2.0
        a1 = phi0 - theta_f
        for k in range(arc_samples + 1):
            push(r_f, a0 + (a1 - a0) * (k / arc_samples))
        # 2) правий фланець: від кореня до вершини
        for r in flank_radii:
            push(r, phi0 - theta(r))
        # 3) дуга вершини: від -theta_a до +theta_a
        for k in range(1, arc_samples + 1):
            push(r_a, phi0 - theta_a + 2.0 * theta_a * (k / arc_samples))
        # 4) лівий фланець: від вершини назад до кореня
        for r in reversed(flank_radii):
            push(r, phi0 + theta(r))
        # 5) дуга западини: від лівого фланця до наступної середини западини
        a2 = phi0 + pitch_step / 2.0
        for k in range(1, arc_samples + 1):
            push(r_f, a1 + (a2 - a1) * (k / arc_samples))

    return np.asarray(points, dtype=np.float64), r_f, r_p, r_a


# ---------------------------------------------------------------------------
# 3D-шестерня
# ---------------------------------------------------------------------------
class Gear:
    """3D-модель шестерні: геометрія, матеріал, положення та display list."""

    CYLINDER_SEGMENTS = 48

    def __init__(self, params: GearParams, position: Sequence[float],
                 spin_deg: Optional[float] = None) -> None:
        self.params = params
        self.material: Material = MATERIALS[params.material]
        self.position = np.asarray(position, dtype=np.float64)
        # випадковий кут повороту навколо власної осі (Domain Randomization)
        self.spin_deg = float(spin_deg if spin_deg is not None
                              else random.uniform(0.0, 360.0))

        self.profile, self.r_f, self.r_p, self.r_a = build_tooth_profile(
            params.teeth, params.module)

        self._list_id: Optional[int] = None
        # габаритний контейнер у локальних 3D-координатах (для проєкції 3D->2D)
        half = self.r_a
        w2 = params.width / 2.0
        self.bbox_corners = np.array(
            [[sx * half, sy * half, sz * w2]
             for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)],
            dtype=np.float64)

        # геометрія реберних (фасетних) нормалей обчислюється один раз
        self._wall_normals = self._profile_edge_normals()

        # частково проріджений силует (точки профілю на обох торцях) —
        # використовується експортером для проєкції bbox через gluProject
        step = 1 if len(self.profile) <= 220 else 2
        sub = self.profile[::step]
        z0 = -w2
        z1 = w2
        lower = np.column_stack([sub[:, 0], sub[:, 1],
                                 np.full(len(sub), z0)])
        upper = np.column_stack([sub[:, 0], sub[:, 1],
                                 np.full(len(sub), z1)])
        self.silhouette = np.vstack([lower, upper])

        # радіуси внутрішніх частин: центральний отвір, ступиця, полотно
        self.r_bore = 0.16 * self.r_p
        self.r_hub = 0.42 * self.r_p
        self.r_rim_in = max(self.r_f - 0.25 * self.r_p, self.r_hub + 0.06 * self.r_p)
        self.web_thickness = 0.24 * params.width

    # -- габарити -----------------------------------------------------------
    @property
    def radius(self) -> float:
        """Максимальний радіус шестерні (радіус вершин зубців)."""
        return self.r_a

    # -- матриця моделі -----------------------------------------------------
    def model_matrix(self) -> np.ndarray:
        """Матриця 4x4: перенос у позицію + обертання навколо власної осі Z.

        M = T(position) * Rz(spin)  (перетворення в однорідних координатах)
        """
        angle = math.radians(self.spin_deg)
        c, s = math.cos(angle), math.sin(angle)
        m = np.eye(4, dtype=np.float64)
        m[0, 0], m[0, 1] = c, -s
        m[1, 0], m[1, 1] = s, c
        m[0, 3], m[1, 3], m[2, 3] = self.position
        return m

    # -- нормалі ------------------------------------------------------------
    def _profile_edge_normals(self) -> np.ndarray:
        """Одиничні нормалі ребер профілю: для ребра (dx, dy) — (dy, -dx)."""
        n = len(self.profile)
        normals = np.empty((n, 2), dtype=np.float64)
        for i in range(n):
            a = self.profile[i]
            b = self.profile[(i + 1) % n]
            dx, dy = b[0] - a[0], b[1] - a[1]
            length = math.hypot(dx, dy)
            if length < 1e-12:
                normals[i] = (0.0, 0.0)
            else:
                normals[i] = (dy / length, -dx / length)
        return normals

    # -- рендеринг ----------------------------------------------------------
    def draw(self) -> None:
        """Намалювати шестерню у світових координатах (display list)."""
        self._ensure_display_list()
        assert self._list_id is not None
        glPushMatrix()
        # OpenGL читає 16 чисел у column-major порядку, тому передаємо M^T
        glMultMatrixd(np.ascontiguousarray(self.model_matrix().T, dtype=np.float64))
        self.material.apply()
        glCallList(self._list_id)
        glPopMatrix()

    def _ensure_display_list(self) -> None:
        if self._list_id is not None:
            return
        self._list_id = glGenLists(1)
        glNewList(self._list_id, GL_COMPILE)
        self._emit_geometry()
        glEndList()

    def _emit_geometry(self) -> None:
        w0 = -self.params.width / 2.0
        w1 = self.params.width / 2.0
        z_web0 = -self.web_thickness / 2.0
        z_web1 = self.web_thickness / 2.0

        # 1) центральний отвір — циліндр із нормалями всередину
        self._emit_cylinder(self.r_bore, w0, w1, outward=False)

        # 2) ступиця (hub): зовнішня стінка + верхнє/нижнє кільця
        self._emit_cylinder(self.r_hub, w0, w1, outward=True)
        self._emit_annulus(self.r_bore, self.r_hub, w0, -1.0)
        self._emit_annulus(self.r_bore, self.r_hub, w1, 1.0)

        # 3) полотно (web): тонкий диск між ступицею та вінцем.
        #    Краї трохи перекривають сусідні тіла, щоб не було z-fighting.
        web_in = self.r_hub - 0.001
        web_out = self.r_rim_in + 0.001
        self._emit_annulus(web_in, web_out, z_web0, -1.0)
        self._emit_annulus(web_in, web_out, z_web1, 1.0)

        # 4) вінець: внутрішня стінка, торці (зіркоподібні кільця), зубці
        self._emit_cylinder(self.r_rim_in, w0, w1, outward=False)
        self._emit_star_cap(self.r_rim_in, w0, up=False)
        self._emit_star_cap(self.r_rim_in, w1, up=True)
        self._emit_profile_wall(w0, w1)

    # -- примітиви ----------------------------------------------------------
    def _emit_cylinder(self, radius: float, z0: float, z1: float,
                       outward: bool, segments: Optional[int] = None) -> None:
        """Циліндр із гладкими (радіальними) нормалями у кожній вершині."""
        seg = segments or self.CYLINDER_SEGMENTS
        glBegin(GL_QUADS)
        for i in range(seg):
            a0 = 2.0 * math.pi * i / seg
            a1 = 2.0 * math.pi * (i + 1) / seg
            c0, s0 = math.cos(a0), math.sin(a0)
            c1, s1 = math.cos(a1), math.sin(a1)
            if outward:
                glNormal3f(c0, s0, 0.0)
                glVertex3f(radius * c0, radius * s0, z0)
                glNormal3f(c1, s1, 0.0)
                glVertex3f(radius * c1, radius * s1, z0)
                glVertex3f(radius * c1, radius * s1, z1)
                glNormal3f(c0, s0, 0.0)
                glVertex3f(radius * c0, radius * s0, z1)
            else:
                glNormal3f(-c0, -s0, 0.0)
                glVertex3f(radius * c0, radius * s0, z0)
                glNormal3f(-c1, -s1, 0.0)
                glVertex3f(radius * c1, radius * s1, z0)
                glVertex3f(radius * c1, radius * s1, z1)
                glNormal3f(-c0, -s0, 0.0)
                glVertex3f(radius * c0, radius * s0, z1)
        glEnd()

    def _emit_annulus(self, r_inner: float, r_outer: float, z: float,
                      normal_sign: float, segments: int = 64) -> None:
        """Плоске кільце (торцева грань) із нормаллю (0, 0, ±1)."""
        glBegin(GL_QUADS)
        glNormal3f(0.0, 0.0, normal_sign)
        for i in range(segments):
            a0 = 2.0 * math.pi * i / segments
            a1 = 2.0 * math.pi * (i + 1) / segments
            c0, s0 = math.cos(a0), math.sin(a0)
            c1, s1 = math.cos(a1), math.sin(a1)
            glVertex3f(r_inner * c0, r_inner * s0, z)
            glVertex3f(r_outer * c0, r_outer * s0, z)
            glVertex3f(r_outer * c1, r_outer * s1, z)
            glVertex3f(r_inner * c1, r_inner * s1, z)
        glEnd()

    def _emit_profile_wall(self, z0: float, z1: float) -> None:
        """Бічна поверхня зубчастого вінця: екструзія профілю.

        Для кожного ребра профілю (dx, dy) нормаль (dy, -dx) є зовнішньою,
        оскільки профіль обходиться проти годинникової стрілки.
        """
        n = len(self.profile)
        glBegin(GL_QUADS)
        for i in range(n):
            a = self.profile[i]
            b = self.profile[(i + 1) % n]
            nx, ny = self._wall_normals[i]
            glNormal3f(nx, ny, 0.0)
            glVertex3f(a[0], a[1], z0)
            glVertex3f(b[0], b[1], z0)
            glVertex3f(b[0], b[1], z1)
            glVertex3f(a[0], a[1], z1)
        glEnd()

    def _emit_star_cap(self, r_inner: float, z: float, up: bool) -> None:
        """Торець вінця: кільце між колом r_inner і зіркоподібним профілем.

        Оскільки профіль зіркоподібний відносно центра (полярний кут
        монотонно зростає), достатньо з'єднати кожну точку профілю з точкою
        внутрішнього кола на тому ж полярному куті — це дає валідну
        тріангуляцію кільця без перекриттів.
        """
        n = len(self.profile)
        nz = 1.0 if up else -1.0
        glBegin(GL_QUADS)
        glNormal3f(0.0, 0.0, nz)
        for i in range(n):
            a = self.profile[i]
            b = self.profile[(i + 1) % n]
            la = math.hypot(a[0], a[1]) or 1.0
            lb = math.hypot(b[0], b[1]) or 1.0
            ai = (a[0] * r_inner / la, a[1] * r_inner / la)
            bi = (b[0] * r_inner / lb, b[1] * r_inner / lb)
            glVertex3f(ai[0], ai[1], z)
            glVertex3f(bi[0], bi[1], z)
            glVertex3f(b[0], b[1], z)
            glVertex3f(a[0], a[1], z)
        glEnd()

    # -- життєвий цикл -----------------------------------------------------
    def update(self, dt: float) -> None:
        """Оновити власне обертання шестерні (легке провертання)."""
        self.spin_deg += self.params.spin_speed * dt
        self.spin_deg %= 360.0

    def delete(self) -> None:
        """Звільнити display list OpenGL."""
        if self._list_id is not None:
            glDeleteLists(self._list_id, 1)
            self._list_id = None
