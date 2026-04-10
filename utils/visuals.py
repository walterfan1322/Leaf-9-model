from __future__ import annotations

from typing import Dict, List, Sequence

import matplotlib
# Prefer Chinese-capable fonts on Windows and common alternatives
matplotlib.rcParams["font.sans-serif"] = [
    "Microsoft JhengHei",  # Windows
    "SimHei",               # Common Chinese font
    "Noto Sans CJK TC",     # Noto CJK Traditional Chinese
    "Arial Unicode MS",     # Wide Unicode coverage
    "DejaVu Sans"           # Fallback
]
matplotlib.rcParams["axes.unicode_minus"] = False

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import auc, precision_recall_curve, roc_curve


def plot_confusion_matrix(cm: np.ndarray, labels: Sequence[str], save_path: str) -> None:
    plt.figure(figsize=(1.2 * len(labels), 1.0 * len(labels)))
    sns.heatmap(cm, annot=True, cmap="Blues", xticklabels=labels, yticklabels=labels, fmt=".2f")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix (normalized)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def plot_roc_pr(y_true_one_hot: np.ndarray, y_prob: np.ndarray, labels: Sequence[str], save_dir: str, points: int = 200) -> None:
    # ROC per class
    n_classes = y_true_one_hot.shape[1]
    fig, axes = plt.subplots(nrows=n_classes, ncols=1, figsize=(6, 3 * n_classes))
    if n_classes == 1:
        axes = [axes]
    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_true_one_hot[:, i], y_prob[:, i])
        axes[i].plot(fpr, tpr, label=f"{labels[i]} (AUC={auc(fpr, tpr):.3f})")
        axes[i].plot([0, 1], [0, 1], "k--", alpha=0.3)
        axes[i].set_xlabel("FPR")
        axes[i].set_ylabel("TPR")
        axes[i].legend(loc="lower right")
        axes[i].set_title(f"ROC - {labels[i]}")
    plt.tight_layout()
    roc_path = f"{save_dir}/roc_curves.png"
    plt.savefig(roc_path, dpi=200)
    plt.close()

    # PR per class
    fig, axes = plt.subplots(nrows=n_classes, ncols=1, figsize=(6, 3 * n_classes))
    if n_classes == 1:
        axes = [axes]
    for i in range(n_classes):
        precision, recall, _ = precision_recall_curve(y_true_one_hot[:, i], y_prob[:, i])
        axes[i].plot(recall, precision, label=f"{labels[i]}")
        axes[i].set_xlabel("Recall")
        axes[i].set_ylabel("Precision")
        axes[i].legend(loc="lower left")
        axes[i].set_title(f"PR - {labels[i]}")
    plt.tight_layout()
    pr_path = f"{save_dir}/pr_curves.png"
    plt.savefig(pr_path, dpi=200)
    plt.close()


def plot_learning_curves(history: Dict[str, List[float]], save_path: str) -> None:
    plt.figure(figsize=(8, 5))
    for k, v in history.items():
        plt.plot(v, label=k)
    plt.xlabel("Epoch")
    plt.ylabel("Metric")
    plt.legend()
    plt.title("Learning Curves")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()