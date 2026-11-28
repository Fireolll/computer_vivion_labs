import math
import numpy as np
import tkinter as tk


class Parallelepiped3DApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("ЛР №1 | Варіант 24 (Рівень ІІ) — 3D Паралелепіпед")
        self.root.resizable(False, False)

        # Параметри графічного вікна та кольорової гами
        self.width = 900
        self.height = 650
        self.bg_rgb = (24, 26, 32)  # Темний фон (#181a20)
        self.bg_hex = self.rgb_to_hex(self.bg_rgb)

        self.canvas = tk.Canvas(
            self.root,
            width=self.width,
            height=self.height,
            bg=self.bg_hex,
            highlightthickness=0
        )
        self.canvas.pack()

        # Палітра базових кольорів заливки (RGB) для циклічної зміни
        self.fill_palette = [
            (52, 152, 219),   # Синій
            (46, 204, 113),   # Смарагдовий
            (155, 89, 182),   # Фіолетовий
            (230, 126, 34),   # Помаранчевий
            (231, 76, 60),    # Кораловий
            (26, 188, 156),   # Бірюзовий
        ]
        self.outline_rgb = (236, 240, 241)

        # Розміри паралелепіпеда (ширина, висота, глибина)
        a, b, c = 180.0, 120.0, 100.0
        hx, hy, hz = a / 2.0, b / 2.0, c / 2.0

        # Вхідна РОЗШИРЕНА матриця координат вершин (8x4) в однорідних координатах [x, y, z, 1]
        # Початковий центр розташовано в (30, -20, 15) для демонстрації переносу до внутрішньої осі
        cx, cy, cz = 30.0, -20.0, 15.0
        self.vertices = np.array([
            [cx - hx, cy - hy, cz - hz, 1.0],  # 0: задня-нижня-ліва
            [cx + hx, cy - hy, cz - hz, 1.0],  # 1: задня-нижня-права
            [cx + hx, cy + hy, cz - hz, 1.0],  # 2: задня-верхня-права
            [cx - hx, cy + hy, cz - hz, 1.0],  # 3: задня-верхня-ліва
            [cx - hx, cy - hy, cz + hz, 1.0],  # 4: передня-нижня-ліва
            [cx + hx, cy - hy, cz + hz, 1.0],  # 5: передня-нижня-права
            [cx + hx, cy + hy, cz + hz, 1.0],  # 6: передня-верхня-права
            [cx - hx, cy + hy, cz + hz, 1.0],  # 7: передня-верхня-ліва
        ], dtype=float)

        # Опис 6 граней паралелепіпеда (індекси вершин та коефіцієнт освітлення грані)
        self.faces = [
            ([0, 1, 2, 3], 0.75),  # Задня грань
            ([4, 5, 6, 7], 1.00),  # Передня грань
            ([0, 4, 7, 3], 0.82),  # Ліва грань
            ([1, 5, 6, 2], 0.90),  # Права грань
            ([3, 2, 6, 7], 0.95),  # Верхня грань
            ([0, 1, 5, 4], 0.68),  # Нижня грань
        ]

        # Параметри анімації
        self.angle = 0.0                # Поточний кут обертання навколо внутрішньої осі (радіани)
        self.angular_speed = 0.03       # Швидкість обертання (рад/кадр)
        self.phase = 0.0                # Фаза циклу появи та згасання [0 .. 2*pi]
        self.fade_speed = 0.04          # Швидкість появи/згасання
        self.color_index = 0            # Індекс поточного кольору заливки
        self.prev_sin_val = 0.0

        self.animate()

    @staticmethod
    def rgb_to_hex(rgb: tuple[int, int, int]) -> str:
        return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"

    @staticmethod
    def blend_color(fg: tuple[int, int, int], bg: tuple[int, int, int], alpha: float) -> str:
        """Лінійна інтерполяція кольору для ефекту плавної появи та згасання (alpha in [0, 1])."""
        alpha = max(0.0, min(1.0, alpha))
        r = int(bg[0] + (fg[0] - bg[0]) * alpha)
        g = int(bg[1] + (fg[1] - bg[1]) * alpha)
        b = int(bg[2] + (fg[2] - bg[2]) * alpha)
        return f"#{r:02x}{g:02x}{b:02x}"

    @staticmethod
    def translation_matrix(dx: float, dy: float, dz: float) -> np.ndarray:
        """Матриця паралельного перенесення 4x4."""
        return np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [dx,  dy,  dz,  1.0]
        ], dtype=float)

    @staticmethod
    def rotation_y_matrix(theta: float) -> np.ndarray:
        """Матриця обертання навколо осі Y на кут theta (4x4)."""
        c, s = math.cos(theta), math.sin(theta)
        return np.array([
            [c,   0.0, -s,  0.0],
            [0.0, 1.0, 0.0, 0.0],
            [s,   0.0,  c,  0.0],
            [0.0, 0.0, 0.0, 1.0]
        ], dtype=float)

    @staticmethod
    def rotation_x_matrix(phi: float) -> np.ndarray:
        """Матриця обертання навколо осі X на кут phi (4x4)."""
        c, s = math.cos(phi), math.sin(phi)
        return np.array([
            [1.0, 0.0, 0.0, 0.0],
            [0.0,  c,   s,  0.0],
            [0.0, -s,   c,  0.0],
            [0.0, 0.0, 0.0, 1.0]
        ], dtype=float)

    def isometric_projection_matrix(self) -> np.ndarray:
        """
        Матриця ізометричної аксонометричної проєкції (4x4).
        Поворот на 45° навколо Y та ~35.264° навколо X з ортографічним проєктуванням на XY.
        Третій стовпець зберігає глибину Z для сортування граней (Painter's algorithm).
        """
        psi = math.radians(45.0)
        phi = math.asin(math.tan(math.radians(30.0)))
        r_y = self.rotation_y_matrix(psi)
        r_x = self.rotation_x_matrix(phi)
        return r_y @ r_x

    def transform_and_project(self) -> np.ndarray:
        """Виконує матричні перетворення та проєктування вершин на екран."""
        # 1. Обчислення геометричного центру фігури (точка проходження внутрішньої осі)
        center = np.mean(self.vertices[:, :3], axis=0)
        cx, cy, cz = center

        # 2. Композиційна матриця обертання навколо внутрішньої вертикальної осі:
        #    T(-C) -> Ry(angle) -> T(+C)
        t_to_origin = self.translation_matrix(-cx, -cy, -cz)
        rot_internal = self.rotation_y_matrix(self.angle)
        t_back = self.translation_matrix(cx, cy, cz)
        model_transform = t_to_origin @ rot_internal @ t_back

        # 3. Аксонометрична (ізометрична) проєкція
        proj_matrix = self.isometric_projection_matrix()

        # 4. Перенесення у центр графічного вікна (екранна СК, вісь Y спрямована вниз)
        screen_scale_flip = np.array([
            [1.0,  0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0,  0.0, 1.0, 0.0],
            [self.width / 2.0, self.height / 2.0, 0.0, 1.0]
        ], dtype=float)

        # Повна композиційна матриця перетворення
        full_matrix = model_transform @ proj_matrix @ screen_scale_flip
        return self.vertices @ full_matrix

    def render(self, alpha: float):
        self.canvas.delete("all")

        # Отримання екранних координат [x_screen, y_screen, z_depth, 1]
        projected = self.transform_and_project()

        # Визначення поточного базового кольору заливки
        base_color = self.fill_palette[self.color_index]

        # Сортування граней за середньою глибиною Z (від далеких до ближніх — алгоритм художника)
        sorted_faces = sorted(
            self.faces,
            key=lambda item: np.mean(projected[item[0], 2])
        )

        # Колір контуру з урахуванням згасання
        outline_color = self.blend_color(self.outline_rgb, self.bg_rgb, alpha)

        # Відмальовування граней паралелепіпеда (без відображення траєкторії обертання)
        if alpha > 0.01:
            for vertex_indices, shade in sorted_faces:
                pts = []
                for idx in vertex_indices:
                    pts.extend([projected[idx, 0], projected[idx, 1]])

                # Відтінок грані залежно від її орієнтації
                shaded_rgb = (
                    int(base_color[0] * shade),
                    int(base_color[1] * shade),
                    int(base_color[2] * shade),
                )
                fill_color = self.blend_color(shaded_rgb, self.bg_rgb, alpha)

                self.canvas.create_polygon(
                    pts,
                    fill=fill_color,
                    outline=outline_color,
                    width=1.8
                )

        # Інформаційна панель у кутку вікна
        deg = math.degrees(self.angle) % 360
        hex_base = self.rgb_to_hex(base_color)
        info_text = (
            f"Варіант 24 (Рівень ІІ) | Аксонометрія: Ізометрична\n"
            f"Кут навколо внутрішньої осі: {deg:6.1f}° | Яскравість: {alpha * 100:5.1f}% | Колір заливки: {hex_base}"
        )
        self.canvas.create_text(
            18, 18,
            anchor="nw",
            text=info_text,
            fill="#95a5a6",
            font=("Consolas", 10)
        )

    def animate(self):
        # Оновлення кута циклічного обертання навколо внутрішньої осі
        self.angle = (self.angle + self.angular_speed) % (2.0 * math.pi)

        # Обчислення коефіцієнта появи та згасання: alpha = (1 - cos(phase)) / 2 in [0, 1]
        self.phase += self.fade_speed
        alpha = 0.5 * (1.0 - math.cos(self.phase))

        # У момент повного згасання (мінімум alpha) змінюємо колір заливки на наступний з палітри
        if self.phase >= 2.0 * math.pi:
            self.phase -= 2.0 * math.pi
            self.color_index = (self.color_index + 1) % len(self.fill_palette)

        self.render(alpha)
        self.root.after(20, self.animate)  # ~50 FPS


if __name__ == "__main__":
    main_window = tk.Tk()
    app = Parallelepiped3DApp(main_window)
    main_window.mainloop()