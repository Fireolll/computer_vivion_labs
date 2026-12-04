"""
Синтез тривимірної сцени "предмет на текстурованій поверхні" (варіант 9).

Сцена складається з трьох текстурованих поверхонь:
    * площина-підлога Z = 0 (0.45 x 0.45 м);
    * куб із ребром 0.10 м, що стоїть на площині;
    * сфера радіуса 0.055 м, що дотикається площини.

Кожна поверхня дискретизується рівномірною сіткою з кроком близько 0.5 мм
та отримує колір із власної високочастотної текстури. Така сцена має багату
дрібну текстуру (необхідну для block matching) та виражену геометрію
(площина, грані куба, сферичні поверхні), що дає змогу оцінити якість
3D-реконструкції за різних параметрів стереопари.
"""

from dataclasses import dataclass

import numpy as np

import config
from src.texture import Texture, colorize


@dataclass
class Surface:
    """Одна текстурована поверхня сцени."""

    name: str
    points: np.ndarray   # (N, 3) float32
    colors: np.ndarray   # (N, 3) uint8


@dataclass
class Scene:
    """Сцена як хмара точок з кольорами та переліком поверхонь."""

    points: np.ndarray
    colors: np.ndarray
    surfaces: list

    @property
    def n_points(self):
        return int(self.points.shape[0])

    def bounds(self):
        mins = self.points.min(axis=0)
        maxs = self.points.max(axis=0)
        return mins, maxs


def _texture(seed):
    return Texture(seed, config.TEXTURE_SIZE, config.TEXTURE_BLUR)


def _tex_coords(u, v, length_u, length_v):
    """Фізично однорідна частота текстури для поверхні будь-якого розміру."""
    return (u * length_u / config.TEXTURE_COVERAGE_M,
            v * length_v / config.TEXTURE_COVERAGE_M)


def _sample_face(name, origin, du, dv, step, texture, base_color, seed):
    """Дискретизує плоску грань, задану початком та двома ребрами."""
    origin = np.asarray(origin, dtype=np.float64)
    du = np.asarray(du, dtype=np.float64)
    dv = np.asarray(dv, dtype=np.float64)
    length_u = float(np.linalg.norm(du))
    length_v = float(np.linalg.norm(dv))

    nu = max(2, int(round(length_u / step)) + 1)
    nv = max(2, int(round(length_v / step)) + 1)
    grid_u, grid_v = np.meshgrid(np.linspace(0.0, 1.0, nu),
                                 np.linspace(0.0, 1.0, nv))
    grid_u = grid_u.ravel()
    grid_v = grid_v.ravel()

    rng = np.random.default_rng(seed)
    jitter = rng.uniform(-config.JITTER, config.JITTER, size=(grid_u.size, 3))
    points = (origin[None, :]
              + grid_u[:, None] * du[None, :]
              + grid_v[:, None] * dv[None, :]
              + jitter * step)

    tex_u, tex_v = _tex_coords(grid_u, grid_v, length_u, length_v)
    colors = colorize(texture.sample(tex_u, tex_v), base_color)
    return Surface(name=name, points=points.astype(np.float32), colors=colors)


def _build_plane():
    size = config.PLANE_SIZE
    origin = (-size / 2.0, -size / 2.0, 0.0)
    return _sample_face(
        "площина", origin, (size, 0.0, 0.0), (0.0, size, 0.0),
        config.PLANE_STEP, _texture(config.RANDOM_SEED + 1),
        config.PLANE_COLOR, config.RANDOM_SEED + 101)


def _build_box():
    a = config.BOX_SIDE
    x0, y0 = config.BOX_CENTER
    faces = {
        "куб: верхня грань": ((x0 - a / 2, y0 - a / 2, a), (a, 0.0, 0.0), (0.0, a, 0.0)),
        "куб: передня грань": ((x0 - a / 2, y0 - a / 2, 0.0), (a, 0.0, 0.0), (0.0, 0.0, a)),
        "куб: задня грань": ((x0 + a / 2, y0 + a / 2, 0.0), (-a, 0.0, 0.0), (0.0, 0.0, a)),
        "куб: ліва грань": ((x0 - a / 2, y0 + a / 2, 0.0), (0.0, -a, 0.0), (0.0, 0.0, a)),
        "куб: права грань": ((x0 + a / 2, y0 - a / 2, 0.0), (0.0, a, 0.0), (0.0, 0.0, a)),
    }
    texture = _texture(config.RANDOM_SEED + 2)
    surfaces = []
    for idx, (name, (origin, du, dv)) in enumerate(faces.items()):
        surfaces.append(_sample_face(name, origin, du, dv, config.PLANE_STEP,
                                     texture, config.BOX_COLOR,
                                     config.RANDOM_SEED + 200 + idx))
    return surfaces


def _build_sphere():
    radius = config.SPHERE_RADIUS
    cx, cy, cz = config.SPHERE_CENTER
    step = config.PLANE_STEP
    n_theta = max(8, int(round(np.pi * radius / step)))
    n_phi = max(16, int(round(2.0 * np.pi * radius / step)))

    theta, phi = np.meshgrid(np.linspace(0.0, np.pi, n_theta),
                             np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False))
    theta = theta.ravel()
    phi = phi.ravel()

    points = np.column_stack([
        cx + radius * np.sin(theta) * np.cos(phi),
        cy + radius * np.sin(theta) * np.sin(phi),
        cz + radius * np.cos(theta),
    ])
    tex_u = phi / (2.0 * np.pi) * (2.0 * np.pi * radius) / config.TEXTURE_COVERAGE_M
    tex_v = theta / np.pi * (np.pi * radius) / config.TEXTURE_COVERAGE_M
    colors = colorize(_texture(config.RANDOM_SEED + 3).sample(tex_u, tex_v),
                      config.SPHERE_COLOR)
    return Surface(name="сфера", points=points.astype(np.float32), colors=colors)


def build_scene():
    """Будує сцену: площина + куб + сфера, зведені в одну хмару точок."""
    surfaces = [_build_plane(), *_build_box(), _build_sphere()]
    points = np.concatenate([s.points for s in surfaces], axis=0)
    colors = np.concatenate([s.colors for s in surfaces], axis=0)
    return Scene(points=points, colors=colors, surfaces=surfaces)
