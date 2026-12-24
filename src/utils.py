"""Shared utilities for reproducibility, device selection, and evaluation metrics."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def set_seed(seed: int = 42) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducible splits and runs."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Select accelerator in priority order: CUDA -> Apple MPS -> CPU.

    Viva note: Allowing automatic fallback ensures the exact same training command
    runs unmodified on a CPU laptop, an Apple Silicon Mac, or a single consumer GPU.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def compute_binary_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
) -> dict[str, float]:
    """Compute binary classification metrics with class 1 ('damaged') as the positive class.

    Viva note: Accuracy alone can be misleading when classes are imbalanced; F1 balances
    precision (avoiding false repair dispatches) and recall (not missing dangerous potholes).
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)
    return {
        "accuracy": float(accuracy_score(y_true_arr, y_pred_arr)),
        "precision": float(precision_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0)),
    }


def save_confusion_matrix_artifacts(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    output_dir: str | Path,
    prefix: str = "val",
    class_names: Sequence[str] = ("undamaged", "damaged"),
) -> tuple[Path, Path]:
    """Save confusion matrix as both PNG image and JSON file for MLflow artifact logging."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(x) for x in cm.ravel())

    json_path = out_dir / f"{prefix}_confusion_matrix.json"
    payload = {
        "labels": list(class_names),
        "matrix": cm.tolist(),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    png_path = out_dir / f"{prefix}_confusion_matrix.png"
    fig, ax = plt.subplots(figsize=(5, 4), dpi=140)
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=list(class_names),
        yticklabels=list(class_names),
        ylabel="True Label",
        xlabel="Predicted Label",
        title=f"Confusion Matrix ({prefix})",
    )

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                format(int(cm[i, j]), "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=12,
                fontweight="bold",
            )

    fig.tight_layout()
    fig.savefig(png_path)
    plt.close(fig)
    return png_path, json_path

