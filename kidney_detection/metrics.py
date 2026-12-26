"""Evaluation metrics: accuracy, confusion matrix, per-class scores."""

from __future__ import annotations

import numpy as np


def accuracy(y_true, y_pred) -> float:
    return float((np.asarray(y_true) == np.asarray(y_pred)).mean())


def confusion_matrix(y_true, y_pred, n_classes: int) -> np.ndarray:
    """Rows = true class, columns = predicted class."""
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def per_class_scores(y_true, y_pred, class_names):
    """Return list of dicts with precision/recall/F1/support per class."""
    cm = confusion_matrix(y_true, y_pred, len(class_names))
    rows = []
    for i, name in enumerate(class_names):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if precision + recall else 0.0)
        rows.append({"class": name, "precision": float(precision),
                     "recall": float(recall), "f1": float(f1),
                     "support": int(cm[i, :].sum())})
    return rows


def format_report(y_true, y_pred, class_names) -> str:
    cm = confusion_matrix(y_true, y_pred, len(class_names))
    lines = [f"Accuracy: {accuracy(y_true, y_pred):.3f} "
             f"({int((np.asarray(y_true) == np.asarray(y_pred)).sum())}"
             f"/{len(y_true)})", "", "Confusion matrix "
             "(rows=true, cols=predicted):",
             "            " + " ".join(f"{n:>7}" for n in class_names)]
    for name, row in zip(class_names, cm):
        lines.append(f"{name:>11} " + " ".join(f"{v:7d}" for v in row))
    lines += ["", f"{'class':<10}{'precision':>10}{'recall':>9}"
              f"{'f1':>8}{'support':>9}"]
    for r in per_class_scores(y_true, y_pred, class_names):
        lines.append(f"{r['class']:<10}{r['precision']:>10.3f}"
                     f"{r['recall']:>9.3f}{r['f1']:>8.3f}"
                     f"{r['support']:>9d}")
    return "\n".join(lines)
