"""
Головний сценарій ЛР № 7: підготовка даних, синтез, навчання, застосування
та верифікація "сирої" нейромережі ідентифікації бінарних зображень символів.
"""

import json
import sys
import time

import numpy as np

# коректний вивід кирилиці у консоль Windows (CP1252 за замовчуванням)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import config
from src import dataset, diagrams, metrics, visualization
from src.network import RawNeuralNetwork


def count_epochs_to(history, threshold):
    """Номер епохи, на якій точність уперше перевищила поріг."""
    for epoch, acc in enumerate(history["train_acc"], start=1):
        if acc >= threshold:
            return epoch
    return -1


def run_hidden_experiment(x_train, y_train_onehot, x_test, y_test, sizes):
    """Дослідження впливу розміру прихованого шару на точність і час навчання."""
    results = []
    for hidden in sizes:
        net = RawNeuralNetwork(
            n_inputs=config.N_INPUTS,
            n_hidden=hidden,
            n_outputs=config.N_CLASSES,
            learning_rate=config.LEARNING_RATE,
            momentum=config.MOMENTUM,
            l2=config.L2_REG,
            seed=config.RANDOM_SEED,
        )
        started = time.perf_counter()
        history = net.train(x_train, y_train_onehot, config.EPOCHS, report_every=0)
        elapsed = time.perf_counter() - started
        train_acc = float(np.mean(net.predict(x_train) == np.argmax(y_train_onehot, axis=1)))
        test_acc = metrics.accuracy(y_test, net.predict(x_test))
        results.append({
            "hidden": hidden,
            "train_acc": train_acc,
            "test_acc": test_acc,
            "seconds": elapsed,
        })
        print(f"[EXP] Прихований шар {hidden:>2} нейронів: "
              f"train = {train_acc * 100:.2f}%, test = {test_acc * 100:.2f}%, "
              f"час навчання = {elapsed:.2f} с")
    return results


def main():
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("ЛР № 7. І рівень складності: ідентифікація бінарних зображень символів")
    print(f"Класи: {', '.join(config.CLASS_NAMES)}; растр "
          f"{config.RASTER_HEIGHT}×{config.RASTER_WIDTH} = {config.N_INPUTS} входів")
    print("=" * 78)

    # ------------------------------------------------------------------ дані
    x_train, y_train, x_test, y_test, prototypes = dataset.build_dataset()
    y_train_onehot = dataset.one_hot(y_train, config.N_CLASSES)
    y_test_onehot = dataset.one_hot(y_test, config.N_CLASSES)
    visualization.plot_templates(prototypes)

    # базовий (наївний) метод порівняння — найближчий еталон за Хеммінгом
    baseline_acc, _ = metrics.hamming_baseline_accuracy(x_test, y_test, prototypes)
    print(f"[BASE] Базовий метод (відстань Хеммінга до еталона): {baseline_acc * 100:.2f}%")

    # -------------------------------------------------- синтез і навчання
    print("-" * 78)
    print(f"[NET] Архітектура: {config.N_INPUTS} → {config.N_HIDDEN} → {config.N_CLASSES}; "
          f"eta = {config.LEARNING_RATE}, mu = {config.MOMENTUM}, "
          f"lambda = {config.L2_REG}, епох: {config.EPOCHS}")
    net = RawNeuralNetwork(
        n_inputs=config.N_INPUTS,
        n_hidden=config.N_HIDDEN,
        n_outputs=config.N_CLASSES,
        learning_rate=config.LEARNING_RATE,
        momentum=config.MOMENTUM,
        l2=config.L2_REG,
        seed=config.RANDOM_SEED,
    )
    started = time.perf_counter()
    history = net.train(x_train, y_train_onehot, config.EPOCHS,
                        x_val=x_test, y_val=y_test)
    train_seconds = time.perf_counter() - started

    # ------------------------------------------------------- верифікація
    train_pred = net.predict(x_train)
    test_pred = net.predict(x_test)
    train_acc = metrics.accuracy(y_train, train_pred)
    test_acc = metrics.accuracy(y_test, test_pred)
    cm = metrics.confusion_matrix(y_test, test_pred, config.N_CLASSES)
    report = metrics.per_class_report(y_test, test_pred, config.N_CLASSES)

    # швидкодія етапу застосування (розпізнавання)
    started = time.perf_counter()
    for _ in range(20):
        net.predict(x_test)
    infer_ms = (time.perf_counter() - started) / 20 / len(x_test) * 1000

    epochs_to_95 = count_epochs_to(history, 0.95)
    final_loss = history["loss"][-1]

    print("-" * 78)
    print(f"[RESULT] Train accuracy: {train_acc * 100:.2f}% "
          f"({np.sum(train_pred == y_train)}/{len(y_train)})")
    print(f"[RESULT] Test  accuracy: {test_acc * 100:.2f}% "
          f"({np.sum(test_pred == y_test)}/{len(y_test)})")
    print(f"[RESULT] Базовий метод: {baseline_acc * 100:.2f}% "
          f"(приріст мережі: +{(test_acc - baseline_acc) * 100:.2f} в.п.)")
    print(f"[RESULT] Фінальний loss: {final_loss:.5f}; "
          f"епоха досягнення 95% точності: {epochs_to_95}")
    print(f"[RESULT] Час навчання: {train_seconds:.2f} с; "
          f"розпізнавання: {infer_ms:.4f} мс / зображення")
    print("[RESULT] Точність за класами:")
    for row in report:
        print(f"         «{config.CLASS_NAMES[row['class']]}»: "
              f"precision = {row['precision'] * 100:5.2f}%, "
              f"recall = {row['recall'] * 100:5.2f}%, "
              f"F1 = {row['f1'] * 100:5.2f}% (n = {row['support']})")
    print("[RESULT] Матриця помилок (рядок — істинний клас):")
    header = "         " + " ".join(f"{name:>4}" for name in config.CLASS_NAMES)
    print(header)
    for idx, name in enumerate(config.CLASS_NAMES):
        print("         " + f"{name:>4} " + " ".join(f"{value:>4}" for value in cm[idx]))

    visualization.plot_training_curves(history)
    visualization.plot_confusion(cm, config.CLASS_NAMES)

    # ---------------------------------------- стійкість до шуму тестових даних
    print("-" * 78)
    robustness = []
    for level in config.ROBUSTNESS_LEVELS:
        x_probe, y_probe = dataset.build_noise_probe(level)
        acc = metrics.accuracy(y_probe, net.predict(x_probe))
        robustness.append({"level": level, "accuracy": acc, "samples": len(y_probe)})
        print(f"[EXP] Шум {level} інвертованих пікселів: accuracy = {acc * 100:.2f}% "
              f"(n = {len(y_probe)})")
    visualization.plot_robustness(config.ROBUSTNESS_LEVELS,
                                  [item["accuracy"] for item in robustness])

    # --------------------------------- пошук конфігурації прихованого шару
    print("-" * 78)
    hidden_results = run_hidden_experiment(x_train, y_train_onehot, x_test, y_test,
                                           config.HIDDEN_EXPERIMENT)
    visualization.plot_hidden_experiment(config.HIDDEN_EXPERIMENT,
                                         [item["test_acc"] for item in hidden_results])

    # ----------------------------------- розпізнавання нових зразків "з боку"
    print("-" * 78)
    names, demo_images, demo_expected = dataset.load_demo_samples()
    demo_proba = net.predict_proba(demo_images)
    demo_pred = np.argmax(demo_proba, axis=1)
    demo_rows = []
    for idx, name in enumerate(names):
        proba = float(demo_proba[idx, demo_pred[idx]])
        demo_rows.append({
            "name": name,
            "expected": config.CLASS_NAMES[demo_expected[idx]],
            "predicted": config.CLASS_NAMES[demo_pred[idx]],
            "confidence": proba,
            "correct": bool(demo_pred[idx] == demo_expected[idx]),
        })
        print(f"[DEMO] {name}: розпізнано «{config.CLASS_NAMES[demo_pred[idx]]}» "
              f"(p = {proba * 100:.2f}%), еталон «{config.CLASS_NAMES[demo_expected[idx]]}» "
              f"— {'вірно' if demo_rows[-1]['correct'] else 'помилка'}")
    visualization.plot_demo(names, demo_images, demo_expected, demo_pred,
                            demo_proba[np.arange(len(demo_pred)), demo_pred],
                            config.CLASS_NAMES)

    # ---------------------------------------------------- рисунки для звіту
    visualization.plot_architecture()
    diagrams.make_flowchart()
    diagrams.make_module_scheme()

    # ------------------------------------------------------- результати
    results = {
        "variant": "9 (6 спеціальних знаків, табл. 1 методички)",
        "raster": [config.RASTER_HEIGHT, config.RASTER_WIDTH],
        "n_inputs": config.N_INPUTS,
        "class_names": config.CLASS_NAMES,
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "variants_per_class": config.VARIANTS_PER_CLASS,
        "train_ratio": config.TRAIN_RATIO,
        "max_shift": config.MAX_SHIFT,
        "max_noise_pixels": config.MAX_NOISE_PIXELS,
        "hidden": config.N_HIDDEN,
        "epochs": config.EPOCHS,
        "learning_rate": config.LEARNING_RATE,
        "momentum": config.MOMENTUM,
        "l2": config.L2_REG,
        "initial_loss": history["loss"][0],
        "final_loss": final_loss,
        "train_acc": train_acc,
        "test_acc": test_acc,
        "baseline_acc": baseline_acc,
        "epochs_to_95": epochs_to_95,
        "train_seconds": train_seconds,
        "infer_ms": infer_ms,
        "confusion_matrix": cm.tolist(),
        "per_class": report,
        "robustness": robustness,
        "hidden_experiment": hidden_results,
        "demo": demo_rows,
    }
    with open(config.RESULTS_PATH, "w", encoding="utf-8") as handle:
        json.dump(results, handle, ensure_ascii=False, indent=2)

    print("-" * 78)
    print(f"[INFO] Результати збережено: {config.RESULTS_PATH}")
    print("=" * 78)
    return results


if __name__ == "__main__":
    main()
