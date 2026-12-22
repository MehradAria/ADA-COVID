"""Evaluation metrics (aligned with paper Section 4.2) and single-image inference."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .data import NormalizationStats, pil_loader

DEFAULT_CLASS_NAMES = ("Non-COVID-19", "COVID-19")
_RESAMPLE_LANCZOS = getattr(Image, "Resampling", Image).LANCZOS


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred_probs: np.ndarray,
    num_classes: int | None = None,
) -> dict[str, Any]:
    """Compute binary positive-class (paper Eqs. 5-9), macro, weighted, and ROC-AUC metrics."""
    y_true_arr = np.asarray(y_true, dtype=np.int32).ravel()
    probs = np.asarray(y_pred_probs, dtype=np.float32)
    if num_classes is None:
        num_classes = probs.shape[1]
    y_pred = probs.argmax(axis=1)

    labels = list(range(num_classes))
    cm = confusion_matrix(y_true_arr, y_pred, labels=labels)
    acc = float(accuracy_score(y_true_arr, y_pred))

    prec_macro = float(precision_score(y_true_arr, y_pred, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_true_arr, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_true_arr, y_pred, average="macro", zero_division=0))
    prec_weighted = float(precision_score(y_true_arr, y_pred, average="weighted", zero_division=0))
    rec_weighted = float(recall_score(y_true_arr, y_pred, average="weighted", zero_division=0))
    f1_weighted = float(f1_score(y_true_arr, y_pred, average="weighted", zero_division=0))

    if num_classes == 2:
        # Paper Section 4.2 Eqs. (5)-(9): positive class is COVID-19 (label=1)
        prec = float(precision_score(y_true_arr, y_pred, pos_label=1, zero_division=0))
        rec = float(recall_score(y_true_arr, y_pred, pos_label=1, zero_division=0))
        f1 = float(f1_score(y_true_arr, y_pred, pos_label=1, zero_division=0))
        tn, fp, fn, tp = cm.ravel()
        spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        if len(np.unique(y_true_arr)) == 2:
            auc = float(roc_auc_score(y_true_arr, probs[:, 1]))
        else:
            auc = float("nan")
    else:
        prec = prec_macro
        rec = rec_macro
        f1 = f1_macro
        spec = float("nan")
        if len(np.unique(y_true_arr)) == num_classes:
            auc = float(roc_auc_score(y_true_arr, probs, multi_class="ovr"))
        else:
            auc = float("nan")

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "specificity": spec,
        "roc_auc": auc,
        "precision_macro": prec_macro,
        "recall_macro": rec_macro,
        "f1_macro": f1_macro,
        "precision_weighted": prec_weighted,
        "recall_weighted": rec_weighted,
        "f1_weighted": f1_weighted,
        "confusion_matrix": cm.tolist(),
        "num_samples": int(len(y_true_arr)),
    }


def evaluate_model(
    model: tf.keras.Model,
    X: np.ndarray,
    y_true_onehot: np.ndarray,
    dataset_name: str = "Dataset",
    batch_size: int = 64,
) -> dict[str, Any]:
    """Run model inference on ``X`` and print/return paper-aligned evaluation metrics."""
    y_true = np.asarray(y_true_onehot).argmax(axis=1)
    y_pred_probs = model.predict(X, batch_size=batch_size, verbose=0)
    metrics = compute_classification_metrics(
        y_true=y_true,
        y_pred_probs=y_pred_probs,
        num_classes=y_true_onehot.shape[1],
    )
    cm = np.asarray(metrics["confusion_matrix"])

    print(f"\nEvaluation: {dataset_name} (n={metrics['num_samples']})")
    print(f"  Accuracy    : {metrics['accuracy'] * 100:.2f}%")
    print(f"  Precision   : {metrics['precision'] * 100:.2f}%")
    print(f"  Recall/Sens : {metrics['recall'] * 100:.2f}%")
    print(f"  F1 Score    : {metrics['f1'] * 100:.2f}%")
    if not np.isnan(metrics["specificity"]):
        print(f"  Specificity : {metrics['specificity'] * 100:.2f}%")
    if not np.isnan(metrics["roc_auc"]):
        print(f"  ROC-AUC     : {metrics['roc_auc'] * 100:.2f}%")
    print(f"  Confusion Matrix:\n{cm}")
    return metrics


def predict_single_image(
    model: tf.keras.Model,
    image_path: str | Path,
    norm_stats: NormalizationStats | None = None,
    inp_dims: tuple[int, int, int] = (224, 224, 3),
    class_names: tuple[str, ...] | list[str] = DEFAULT_CLASS_NAMES,
) -> dict[str, Any]:
    """Predict COVID-19 probability for a single CT scan image.

    Always pass the ``norm_stats`` saved during training (``norm_stats.json``) to avoid
    train/inference distribution skew.
    """
    height, width = int(inp_dims[0]), int(inp_dims[1])
    img = pil_loader(image_path)
    if img.size != (width, height):
        img = img.resize((width, height), _RESAMPLE_LANCZOS)
    arr = np.asarray(img, dtype=np.float32)

    if norm_stats is not None:
        arr = norm_stats.apply(arr)
    else:
        arr = (arr - arr.mean()) / (arr.std() + 1e-10)

    arr = np.expand_dims(arr, axis=0)
    probs = model.predict(arr, verbose=0)[0]
    pred_class = int(probs.argmax())
    names = list(class_names)
    pred_label = names[pred_class] if pred_class < len(names) else f"class_{pred_class}"

    result: dict[str, Any] = {
        "prediction": pred_label,
        "predicted_class": pred_class,
        "confidence": float(probs[pred_class]),
        "probabilities": {
            (names[i] if i < len(names) else f"class_{i}"): float(p)
            for i, p in enumerate(probs)
        },
        "used_saved_norm_stats": norm_stats is not None,
    }
    if len(probs) >= 2:
        result["covid_probability"] = float(probs[1])
    return result
