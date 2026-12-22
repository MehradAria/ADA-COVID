"""Headless-safe training curves, confusion matrix, and embedding visualizations."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def plot_training_history(
    history: dict[str, list[float]],
    output_path: str | Path = "ada_covid_training.png",
) -> Path | None:
    """Save a 2x2 diagnostic plot of accuracy, domain confusion, losses, and GRL schedule."""
    if not history.get("iter"):
        return None

    iters = history["iter"]
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    with plt.rc_context({"figure.dpi": 120, "axes.grid": True, "grid.alpha": 0.3}):
        fig, axes = plt.subplots(2, 2, figsize=(13, 9))

        # Classification accuracy
        ax = axes[0, 0]
        if history.get("src_acc"):
            ax.plot(iters, history["src_acc"], label="Source Train", linewidth=2)
        if history.get("src_val_acc"):
            ax.plot(iters, history["src_val_acc"], label="Source Val", linewidth=2, linestyle="-.")
        if history.get("tgt_acc") and not all(np.isnan(history["tgt_acc"])):
            ax.plot(iters, history["tgt_acc"], label="Target (diag)", linewidth=2, linestyle="--")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Accuracy (%)")
        ax.set_title("Nearest-Centroid Classification Accuracy")
        ax.legend()

        # Domain discriminator accuracy
        ax = axes[0, 1]
        if history.get("dis_acc"):
            ax.plot(iters, history["dis_acc"], color="#d62728", linewidth=2, label="Domain Avg")
        ax.axhline(y=50, color="gray", linestyle=":", label="Random (50%)")
        ax.set_ylim(0, 105)
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Domain Accuracy (%)")
        ax.set_title("Domain Discriminator Accuracy\n(ideal: ~50% domain confusion)")
        ax.legend()

        # Losses
        ax = axes[1, 0]
        if history.get("total_loss"):
            ax.plot(iters, history["total_loss"], label="Total", linewidth=2)
        if history.get("triplet_loss"):
            ax.plot(iters, history["triplet_loss"], label="Triplet", linewidth=1.8, linestyle="--")
        if history.get("domain_loss"):
            ax.plot(iters, history["domain_loss"], label="Domain BCE", linewidth=1.8, linestyle=":")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Loss")
        ax.set_title("Training Losses")
        ax.legend()

        # GRL lambda schedule
        ax = axes[1, 1]
        if history.get("grl_lambda"):
            ax.plot(iters, history["grl_lambda"], color="#2ca02c", linewidth=2)
        ax.set_xlabel("Iteration")
        ax.set_ylabel("GRL λ")
        ax.set_title("Gradient Reversal Schedule")

        fig.suptitle("ADA-COVID Adversarial Training Diagnostics", fontsize=14, fontweight="bold")
        fig.tight_layout()
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)

    print(f"Training plot saved to {out}")
    return out


def plot_confusion_matrix(
    cm: np.ndarray | list[list[int]],
    class_names: Sequence[str] = ("Non-COVID-19", "COVID-19"),
    output_path: str | Path = "confusion_matrix.png",
    title: str = "Confusion Matrix",
) -> Path:
    """Save a clean annotated confusion matrix heatmap."""
    matrix = np.asarray(cm, dtype=int)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    with plt.rc_context({"figure.dpi": 120}):
        fig, ax = plt.subplots(figsize=(5.5, 4.8))
        im = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        ticks = np.arange(len(class_names))
        ax.set_xticks(ticks, labels=class_names)
        ax.set_yticks(ticks, labels=class_names)
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        ax.set_title(title, fontweight="bold")

        threshold = matrix.max() / 2.0 if matrix.size > 0 else 0.0
        for row in range(matrix.shape[0]):
            for col in range(matrix.shape[1]):
                color = "white" if matrix[row, col] > threshold else "black"
                ax.text(
                    col,
                    row,
                    f"{matrix[row, col]}",
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=12,
                    fontweight="bold",
                )

        fig.tight_layout()
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)

    return out
