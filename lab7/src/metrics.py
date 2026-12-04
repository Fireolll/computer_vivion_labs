"""
Метрики якості ідентифікації: accuracy, матриця помилок, precision/recall/F1
та базовий метод порівняння (найближчий еталон за відстанню Хеммінга).
"""

import numpy as np


def accuracy(y_true, y_pred):
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def confusion_matrix(y_true, y_pred, n_classes):
    """Матриця помилок: рядок - істинний клас, стовпець - розпізнаний."""
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for true, pred in zip(y_true, y_pred):
        cm[int(true), int(pred)] += 1
    return cm


def per_class_report(y_true, y_pred, n_classes):
    """Precision / Recall / F1 для кожного класу."""
    cm = confusion_matrix(y_true, y_pred, n_classes)
    report = []
    for cls in range(n_classes):
        tp = cm[cls, cls]
        fp = cm[:, cls].sum() - tp
        fn = cm[cls, :].sum() - tp
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        report.append({
            "class": cls,
            "support": int(cm[cls, :].sum()),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
        })
    return report


def hamming_baseline_accuracy(x_test, y_test, prototypes):
    """
    Базовий (наївний) метод: клас визначається за мінімальною відстанню
    Хеммінга між бінарним растром і еталонними шаблонами. Використовується
    для доведення ефективності синтезованої нейромережі.
    """
    names = list(prototypes.keys())
    templates = np.array([prototypes[name].reshape(-1) for name in names])
    distances = np.abs(x_test[:, None, :] - templates[None, :, :]).sum(axis=2)
    predictions = np.argmin(distances, axis=1)
    return accuracy(y_test, predictions), predictions
