"""
Підготовка даних: перетворення бітмап-шаблонів у бінарні матриці растра,
аугментація (зсув + інверсія пікселів) та стратифікований поділ на Train/Test.
"""

import numpy as np

import config


def bitmap_to_array(bitmap):
    """Перетворює список рядків растру у бінарну матрицю float64 (0.0 / 1.0)."""
    if len(bitmap) != config.RASTER_HEIGHT:
        raise ValueError("Невірна висота растру шаблону")
    rows = []
    for row in bitmap:
        if len(row) != config.RASTER_WIDTH:
            raise ValueError(f"Невірна ширина рядка растру: {row!r}")
        rows.append([1.0 if ch == "#" else 0.0 for ch in row])
    return np.array(rows, dtype=np.float64)


def _shift(arr, dy, dx):
    """Зсув зображення у межах того самого растру (втрачені пікселі = 0)."""
    out = np.zeros_like(arr)
    h, w = arr.shape
    y0, y1 = max(0, -dy), min(h, h - dy)
    x0, x1 = max(0, -dx), min(w, w - dx)
    if y1 <= y0 or x1 <= x0:
        return out
    out[y0 + dy:y1 + dy, x0 + dx:x1 + dx] = arr[y0:y1, x0:x1]
    return out


def _invert_random_pixels(arr, rng, n_pixels):
    """Інвертує рівно n_pixels випадкових пікселів (імітація шуму сенсора)."""
    out = arr.copy()
    flat = out.reshape(-1)
    if n_pixels > 0:
        idx = rng.choice(flat.size, size=n_pixels, replace=False)
        flat[idx] = 1.0 - flat[idx]
    return out


def generate_variants(prototype, rng, count, max_shift, max_noise):
    """Генерує count унікальних спотворених копій шаблону (еталон + варіації)."""
    variants = [prototype.copy()]
    seen = {prototype.tobytes()}
    attempts = 0
    while len(variants) < count and attempts < count * 200:
        attempts += 1
        dy = int(rng.integers(-max_shift, max_shift + 1))
        dx = int(rng.integers(-max_shift, max_shift + 1))
        n_pixels = int(rng.integers(0, max_noise + 1))
        candidate = _invert_random_pixels(_shift(prototype, dy, dx), rng, n_pixels)
        key = candidate.tobytes()
        if key in seen:
            continue
        seen.add(key)
        variants.append(candidate)
    return variants


def one_hot(labels, n_classes):
    """One-hot кодування вектору міток класів."""
    encoded = np.zeros((len(labels), n_classes), dtype=np.float64)
    encoded[np.arange(len(labels)), np.asarray(labels, dtype=int)] = 1.0
    return encoded


def get_prototypes():
    """Еталонні бінарні растри класів (7 x 7 x 9)."""
    return {name: bitmap_to_array(bitmap) for name, bitmap in config.CLASS_BITMAPS.items()}


def build_dataset(seed=config.RANDOM_SEED, verbose=True):
    """
    Формує навчальну і тестову вибірки.
    Кожен клас дає VARIANTS_PER_CLASS варіантів, які стратифіковано діляться
    у пропорції TRAIN_RATIO / (1 - TRAIN_RATIO).
    """
    rng = np.random.default_rng(seed)
    prototypes = get_prototypes()

    x_train, y_train, x_test, y_test = [], [], [], []
    per_class_total = {}

    for class_idx, name in enumerate(config.CLASS_NAMES):
        variants = generate_variants(
            prototypes[name],
            rng,
            config.VARIANTS_PER_CLASS,
            config.MAX_SHIFT,
            config.MAX_NOISE_PIXELS,
        )
        per_class_total[name] = len(variants)
        order = rng.permutation(len(variants))
        n_train = int(round(len(variants) * config.TRAIN_RATIO))
        for pos in order[:n_train]:
            x_train.append(variants[pos].reshape(-1))
            y_train.append(class_idx)
        for pos in order[n_train:]:
            x_test.append(variants[pos].reshape(-1))
            y_test.append(class_idx)

    x_train, y_train = np.array(x_train), np.array(y_train)
    x_test, y_test = np.array(x_test), np.array(y_test)

    shuffle = rng.permutation(len(x_train))
    x_train, y_train = x_train[shuffle], y_train[shuffle]

    if verbose:
        print(f"[DATA] Растр: {config.RASTER_HEIGHT}x{config.RASTER_WIDTH} = "
              f"{config.N_INPUTS} входів, класів: {config.N_CLASSES}")
        print(f"[DATA] Варіантів на клас: {config.VARIANTS_PER_CLASS} "
              f"(всього {sum(per_class_total.values())})")
        print(f"[DATA] Train: {x_train.shape[0]} зразків, Test: {x_test.shape[0]} зразків "
              f"(поділ {int(config.TRAIN_RATIO * 100)}/{100 - int(config.TRAIN_RATIO * 100)})")

    return x_train, y_train, x_test, y_test, prototypes


def build_noise_probe(level, per_class=config.ROBUSTNESS_PER_CLASS, seed=config.RANDOM_SEED + 1):
    """
    Формує контрольну вибірку із фіксованим рівнем шуму (level інвертованих
    пікселів) для дослідження стійкості навченої мережі.
    """
    rng = np.random.default_rng(seed + 100 * level)
    prototypes = get_prototypes()
    xs, ys = [], []
    for class_idx, name in enumerate(config.CLASS_NAMES):
        variants = set()
        attempts = 0
        while len(variants) < per_class and attempts < per_class * 200:
            attempts += 1
            dy = int(rng.integers(-config.MAX_SHIFT, config.MAX_SHIFT + 1))
            dx = int(rng.integers(-config.MAX_SHIFT, config.MAX_SHIFT + 1))
            candidate = _invert_random_pixels(_shift(prototypes[name], dy, dx), rng, level)
            variants.add(candidate.tobytes())
        for blob in variants:
            xs.append(np.frombuffer(blob, dtype=np.float64).reshape(-1))
            ys.append(class_idx)
    return np.array(xs), np.array(ys)


def load_demo_samples():
    """Зразки 'з боку' для демонстрації розпізнавання нових зображень."""
    names, images, expected = [], [], []
    for title, (bitmap, label) in config.DEMO_SAMPLES.items():
        names.append(title)
        images.append(bitmap_to_array(bitmap).reshape(-1))
        expected.append(config.CLASS_NAMES.index(label))
    return names, np.array(images), np.array(expected)
