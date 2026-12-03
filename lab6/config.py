import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VIDEO_PATH = os.path.join(BASE_DIR, "data", "378100.mp4")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
OUTPUT_PLOT_PATH = os.path.join(OUTPUT_DIR, "lab6_research_results.png")

# Масштабування вхідного 4K-кадру перед обробкою (зберігає пропорції)
PROCESS_WIDTH = 720

# Параметри покращення якості зображення (CLAHE + Gaussian Blur)
GAUSSIAN_KERNEL = (5, 5)
CLAHE_CLIP_LIMIT = 2.5
CLAHE_TILE_GRID_SIZE = (8, 8)

# Параметри виділення рухомих об'єктів (MOG2 + морфологічна фільтрація)
MOG2_HISTORY = 120
MOG2_VAR_THRESHOLD = 65
MORPH_CLOSE_KERNEL_SIZE = (13, 13)  # Об'єднує фари, скло та кузов одного авто в єдиний контур
MORPH_OPEN_KERNEL_SIZE = (5, 5)     # Прибирає дрібні шумові викиди

# Фільтрація контурів (налаштовано для ширини кадру 720 px)
MIN_CONTOUR_AREA = 3500
MAX_CONTOUR_AREA_RATIO = 0.25       # Відсікання глобальних змін освітлення
MIN_CONTOUR_WIDTH = 45
MIN_CONTOUR_HEIGHT = 45

# Розділення відеопотоку на навчальну та тестову вибірки (по часу)
TRAIN_SPLIT_RATIO = 0.65

# Параметри ієрархічної кластеризації та класифікації
HIERARCHY_METHOD = "ward"
NUM_CLUSTERS = 2
KNN_NEIGHBORS = 5

# Налаштування візуалізації та збереження результатів
SAMPLE_FRAME_INDEX = 40
MAX_SAVED_TEST_FRAMES = 4
SHOW_PREVIEW_WINDOW = True