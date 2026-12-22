"""Reproducibility, JSON I/O, run-directory, and environment utilities."""

from __future__ import annotations

import json
import os
import platform
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf

from .config import SEED


def set_seed(seed: int = SEED, deterministic: bool = True) -> None:
    """Seed Python, NumPy, and TensorFlow/Keras RNGs for reproducible runs."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)

    if deterministic:
        os.environ["TF_DETERMINISTIC_OPS"] = "1"
        try:
            tf.config.experimental.enable_op_determinism()
        except Exception:
            # Older TF builds or certain platforms may not expose/allow op determinism
            pass


def get_environment_info() -> dict[str, Any]:
    """Collect runtime software and hardware metadata."""
    gpus = [gpu.name for gpu in tf.config.list_physical_devices("GPU")]
    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "tensorflow_version": tf.__version__,
        "keras_version": getattr(tf.keras, "__version__", "unknown"),
        "numpy_version": np.__version__,
        "gpus": gpus,
        "eager_execution": bool(tf.executing_eagerly()),
    }


def print_environment_info() -> dict[str, Any]:
    """Print and return runtime environment diagnostics."""
    info = get_environment_info()
    print(f"Python version     : {info['python_version']}")
    print(f"TensorFlow version : {info['tensorflow_version']} (Keras {info['keras_version']})")
    print(f"NumPy version      : {info['numpy_version']}")
    print(f"GPUs available     : {info['gpus'] or 'None (CPU)'}")
    print(f"Eager execution    : {info['eager_execution']}")
    return info


def create_run_dir(output_dir: str | Path, run_name: str | None = None) -> Path:
    """Create and return an isolated run directory for logs, plots, and checkpoints."""
    base = Path(output_dir)
    if run_name:
        run_dir = base / run_name
    else:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        run_dir = base / f"run_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def save_json(data: Any, path: str | Path) -> Path:
    """Serialize a JSON-compatible object to disk."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=_json_default)
    return target


def load_json(path: str | Path) -> Any:
    """Load JSON data from disk."""
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")
