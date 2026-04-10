from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report as sk_classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)


def compute_basic_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "micro_precision": float(precision_score(y_true, y_pred, average="micro", zero_division=0)),
        "micro_recall": float(recall_score(y_true, y_pred, average="micro", zero_division=0)),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
    }


def compute_per_class_report(y_true: Sequence[int], y_pred: Sequence[int], target_names: Sequence[str]) -> Dict[str, Dict[str, float]]:
    report_strict = sk_classification_report(y_true, y_pred, target_names=target_names, output_dict=True, zero_division=0)
    per_class = {k: v for k, v in report_strict.items() if k in target_names}
    return per_class


def compute_confusion_matrix(y_true: Sequence[int], y_pred: Sequence[int], normalize: bool = True) -> np.ndarray:
    cm = confusion_matrix(y_true, y_pred)
    if normalize:
        with np.errstate(all="ignore"):
            cm = cm.astype(np.float64)
            cm = cm / cm.sum(axis=1, keepdims=True)
            cm = np.nan_to_num(cm)
    return cm