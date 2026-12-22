"""Data loading, normalization, augmentation, splitting, and batching utilities."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf
from PIL import Image
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical

from .config import ADAConfig

DEFAULT_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
_RESAMPLE_LANCZOS = getattr(Image, "Resampling", Image).LANCZOS


def pil_loader(path: str | Path) -> Image.Image:
    """Load an image file and convert it safely to 3-channel RGB."""
    with open(path, "rb") as f:
        with Image.open(f) as img:
            return img.convert("RGB")


def load_image_records(filepath: str | Path) -> list[tuple[str, int]]:
    """Parse a manifest file containing ``<path> <integer_label>`` per line.

    Uses ``rsplit(maxsplit=1)`` so file paths containing spaces are preserved.
    Skips blank lines and lines starting with ``#``.
    """
    manifest = Path(filepath)
    if not manifest.is_file():
        raise FileNotFoundError(f"Dataset manifest file not found: {manifest}")

    records: list[tuple[str, int]] = []
    with manifest.open("r", encoding="utf-8") as fp:
        for line_no, raw_line in enumerate(fp, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.rsplit(maxsplit=1)
            if len(parts) != 2:
                raise ValueError(
                    f"Malformed manifest entry in {manifest}:{line_no}: {raw_line!r} "
                    "(expected '<image_path> <int_label>')"
                )
            img_path, label_str = parts
            try:
                label = int(label_str)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid integer label in {manifest}:{line_no}: {label_str!r}"
                ) from exc
            if not os.path.isfile(img_path):
                raise FileNotFoundError(
                    f"Image referenced in {manifest}:{line_no} does not exist: {img_path}"
                )
            records.append((img_path, label))

    if not records:
        raise ValueError(f"Dataset manifest is empty: {manifest}")
    return records


def load_images_from_records(
    records: list[tuple[str, int]],
    inp_dims: tuple[int, int, int] = (224, 224, 3),
    dtype: np.dtype | type = np.uint8,
) -> tuple[np.ndarray, np.ndarray]:
    """Load and resize images to ``(H, W, C)`` matching ``inp_dims``.

    Note: PIL ``resize`` expects ``(width, height)`` == ``(inp_dims[1], inp_dims[0])``.
    """
    height, width = int(inp_dims[0]), int(inp_dims[1])
    imgs: list[np.ndarray] = []
    labels: list[int] = []
    for path, label in records:
        img = pil_loader(path)
        if img.size != (width, height):
            img = img.resize((width, height), _RESAMPLE_LANCZOS)
        imgs.append(np.asarray(img, dtype=dtype))
        labels.append(label)
    return np.stack(imgs, axis=0), np.asarray(labels, dtype=np.int32)


def data_loader(
    filepath: str | Path,
    inp_dims: tuple[int, int, int] = (224, 224, 3),
    dtype: np.dtype | type = np.float32,
) -> tuple[np.ndarray, np.ndarray]:
    """Load images and integer labels from a manifest file (backward-compatible)."""
    records = load_image_records(filepath)
    return load_images_from_records(records, inp_dims=inp_dims, dtype=dtype)


def _imagenet_preprocess(imgs: np.ndarray, network_name: str) -> np.ndarray:
    """Apply backbone-native ImageNet preprocessing to float32 RGB arrays in [0, 255]."""
    name = network_name.lower()
    arr = imgs.astype(np.float32, copy=True)
    if name in ("resnet50", "resnet101"):
        return tf.keras.applications.resnet50.preprocess_input(arr)
    if name == "densenet121":
        return tf.keras.applications.densenet.preprocess_input(arr)
    if name == "vgg16":
        return tf.keras.applications.vgg16.preprocess_input(arr)
    if name == "mobilenetv2":
        return tf.keras.applications.mobilenet_v2.preprocess_input(arr)
    if name == "efficientnetb0":
        return tf.keras.applications.efficientnet.preprocess_input(arr)
    # Generic fallback for TinyCNN or unknown backbones: scale to [0, 1]
    return arr / 255.0


@dataclass
class NormalizationStats:
    """Serializable preprocessing statistics fitted strictly on source training data."""

    mode: str = "zscore"
    mean: float = 0.0
    std: float = 1.0
    eps: float = 1e-10
    network_name: str = "ResNet50"

    @classmethod
    def fit(
        cls,
        imgs: np.ndarray,
        mode: str = "zscore",
        network_name: str = "ResNet50",
        eps: float = 1e-10,
    ) -> NormalizationStats:
        if mode == "zscore":
            arr = np.asarray(imgs, dtype=np.float32)
            return cls(
                mode="zscore",
                mean=float(arr.mean()),
                std=float(arr.std()),
                eps=float(eps),
                network_name=network_name,
            )
        if mode == "imagenet":
            return cls(
                mode="imagenet",
                mean=0.0,
                std=1.0,
                eps=float(eps),
                network_name=network_name,
            )
        raise ValueError(f"Unsupported normalization mode: {mode!r}")

    def apply(self, imgs: np.ndarray) -> np.ndarray:
        """Transform RGB images in ``[0, 255]`` using these statistics."""
        arr = np.asarray(imgs, dtype=np.float32)
        if self.mode == "zscore":
            return (arr - self.mean) / (self.std + self.eps)
        if self.mode == "imagenet":
            return _imagenet_preprocess(arr, self.network_name)
        raise ValueError(f"Unsupported normalization mode: {self.mode!r}")

    def save_json(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2)
        return target

    @classmethod
    def load_json(cls, path: str | Path) -> NormalizationStats:
        with Path(path).open("r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(**data)


def normalize_data(imgs: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    """Global z-score normalize an array (matches paper Eq. 1)."""
    stats = NormalizationStats.fit(imgs, mode="zscore", eps=eps)
    return stats.apply(imgs)


def one_hot_encoding(
    source_label: np.ndarray,
    target_label: np.ndarray | None = None,
    num_classes: int | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """One-hot encode integer class labels consistently across domains."""
    if num_classes is None:
        all_labels = (
            source_label if target_label is None else np.concatenate([source_label, target_label])
        )
        num_classes = int(np.max(all_labels)) + 1
    s = to_categorical(source_label, num_classes=num_classes).astype(np.float32)
    t = (
        None
        if target_label is None
        else to_categorical(target_label, num_classes=num_classes).astype(np.float32)
    )
    return s, t


def _rotate_single_image(img: tf.Tensor, max_angle_deg: float = 20.0) -> tf.Tensor:
    """Pure-TF bilinear rotation of a single ``[H, W, C]`` float32 image."""
    angle = tf.random.uniform([], -max_angle_deg, max_angle_deg, dtype=tf.float32) * (
        np.pi / 180.0
    )
    shape = tf.shape(img)
    h = tf.cast(shape[0], tf.float32)
    w = tf.cast(shape[1], tf.float32)
    cy = (h - 1.0) / 2.0
    cx = (w - 1.0) / 2.0

    cos_a = tf.cos(angle)
    sin_a = tf.sin(angle)

    ys, xs = tf.meshgrid(
        tf.range(shape[0], dtype=tf.float32),
        tf.range(shape[1], dtype=tf.float32),
        indexing="ij",
    )
    dy = ys - cy
    dx = xs - cx

    # Inverse mapping
    src_y = cos_a * dy + sin_a * dx + cy
    src_x = -sin_a * dy + cos_a * dx + cx

    # Clamp to valid image border (nearest-border fill)
    src_y = tf.clip_by_value(src_y, 0.0, h - 1.0)
    src_x = tf.clip_by_value(src_x, 0.0, w - 1.0)

    y0 = tf.cast(tf.floor(src_y), tf.int32)
    x0 = tf.cast(tf.floor(src_x), tf.int32)
    y1 = tf.minimum(y0 + 1, shape[0] - 1)
    x1 = tf.minimum(x0 + 1, shape[1] - 1)

    wy = tf.expand_dims(src_y - tf.cast(y0, tf.float32), axis=-1)
    wx = tf.expand_dims(src_x - tf.cast(x0, tf.float32), axis=-1)

    ia = tf.gather_nd(img, tf.stack([y0, x0], axis=-1))
    ib = tf.gather_nd(img, tf.stack([y0, x1], axis=-1))
    ic = tf.gather_nd(img, tf.stack([y1, x0], axis=-1))
    id_ = tf.gather_nd(img, tf.stack([y1, x1], axis=-1))

    top = ia * (1.0 - wx) + ib * wx
    bottom = ic * (1.0 - wx) + id_ * wx
    return top * (1.0 - wy) + bottom * wy


def augment_image(img_0_255: tf.Tensor) -> tf.Tensor:
    """Apply the 5 paper-specified CT augmentations (Table 1) to a single image.

    Expects a 3D float32/uint8 tensor in ``[0, 255]`` and returns float32 in ``[0, 255]``.
    Transformations:
    - Horizontal flip
    - Rotation in [-20, +20] degrees
    - Brightness delta in [-10%, +10%]
    - Contrast factor in [0.90, 1.10]
    - JPEG quality in [50, 100]
    """
    x = tf.cast(img_0_255, tf.float32) / 255.0
    x = tf.image.random_flip_left_right(x)
    x = _rotate_single_image(x, max_angle_deg=20.0)
    x = tf.image.random_brightness(x, max_delta=0.10)
    x = tf.image.random_contrast(x, lower=0.90, upper=1.10)
    x = tf.clip_by_value(x, 0.0, 1.0)

    x_u8 = tf.cast(tf.round(x * 255.0), tf.uint8)
    jpeg_quality = tf.random.uniform([], 50, 100, dtype=tf.int32)
    x_jpeg = tf.image.adjust_jpeg_quality(x_u8, jpeg_quality=jpeg_quality)
    return tf.cast(x_jpeg, tf.float32)


def augment_batch(imgs_0_255: np.ndarray | tf.Tensor) -> np.ndarray:
    """Augment a 4D batch of RGB images in ``[0, 255]`` safely per image."""
    tensor = tf.convert_to_tensor(imgs_0_255, dtype=tf.float32)
    out = tf.map_fn(
        augment_image,
        tensor,
        fn_output_signature=tf.TensorSpec(tensor.shape[1:], tf.float32),
    )
    return out.numpy()


def build_augmentation_pipeline() -> tf.keras.Sequential:
    """Build a batch-safe Keras augmentation layer sequence operating on ``[0, 255]`` inputs."""

    def _apply_batch_jpeg(batch: tf.Tensor) -> tf.Tensor:
        return tf.map_fn(
            lambda img: tf.cast(
                tf.image.adjust_jpeg_quality(
                    tf.cast(tf.round(tf.clip_by_value(img, 0.0, 255.0)), tf.uint8),
                    jpeg_quality=tf.random.uniform([], 50, 100, dtype=tf.int32),
                ),
                tf.float32,
            ),
            batch,
        )

    return tf.keras.Sequential(
        [
            tf.keras.layers.Rescaling(1.0 / 255.0),
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(20.0 / 360.0),
            tf.keras.layers.RandomContrast(0.10, value_range=(0.0, 1.0)),
            tf.keras.layers.RandomBrightness(0.10, value_range=(0.0, 1.0)),
            tf.keras.layers.Rescaling(255.0),
            tf.keras.layers.Lambda(
                _apply_batch_jpeg,
                output_shape=lambda s: s,
                name="random_jpeg_noise",
            ),
        ],
        name="augmentation",
    )


def _safe_stratified_split(
    indices: np.ndarray,
    labels: np.ndarray,
    test_size: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Stratified split that gracefully falls back if a class has fewer than 2 samples."""
    _, counts = np.unique(labels[indices], return_counts=True)
    n_classes = len(counts)
    n_test = max(n_classes, int(round(len(indices) * test_size)))
    can_stratify = (
        int(np.min(counts)) >= 2
        and n_test >= n_classes
        and (len(indices) - n_test) >= n_classes
    )
    stratify = labels[indices] if can_stratify else None
    train_idx, test_idx = train_test_split(
        indices,
        test_size=test_size,
        random_state=seed,
        stratify=stratify,
    )
    return np.asarray(train_idx), np.asarray(test_idx)


def split_source_dataset(
    labels: np.ndarray,
    test_size: float = 0.2,
    val_fraction: float = 0.15,
    seed: int = 27,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split source indices into stratified ``(train_idx, val_idx, test_idx)``."""
    all_idx = np.arange(len(labels))
    if test_size > 0.0:
        train_val_idx, test_idx = _safe_stratified_split(all_idx, labels, test_size, seed)
    else:
        train_val_idx, test_idx = all_idx, np.array([], dtype=np.int64)

    train_idx, val_idx = _safe_stratified_split(train_val_idx, labels, val_fraction, seed + 1)
    return train_idx, val_idx, test_idx


class BatchSampler:
    """Seeded mini-batch sampler with optional class-balanced (PK) sampling for triplet loss."""

    def __init__(
        self,
        num_samples: int,
        batch_size: int,
        labels: np.ndarray | None = None,
        balanced: bool = True,
        seed: int = 27,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        self.num_samples = num_samples
        self.batch_size = batch_size
        self.balanced = bool(balanced and labels is not None)
        self.rng = np.random.default_rng(seed)

        self.class_indices: dict[int, np.ndarray] = {}
        if self.balanced and labels is not None:
            for c in np.unique(labels):
                self.class_indices[int(c)] = np.where(labels == c)[0]
            if len(self.class_indices) < 2:
                self.balanced = False

    def next_indices(self) -> np.ndarray:
        """Return an array of ``batch_size`` sample indices."""
        if not self.balanced:
            replace = self.batch_size > self.num_samples
            return self.rng.choice(self.num_samples, size=self.batch_size, replace=replace)

        classes = sorted(self.class_indices.keys())
        n_classes = len(classes)
        per_class = self.batch_size // n_classes
        remainder = self.batch_size - per_class * n_classes

        chosen: list[np.ndarray] = []
        for idx, c in enumerate(classes):
            pool = self.class_indices[c]
            k = per_class + (1 if idx < remainder else 0)
            replace = k > len(pool)
            chosen.append(self.rng.choice(pool, size=k, replace=replace))
        combined = np.concatenate(chosen, axis=0)
        self.rng.shuffle(combined)
        return combined


def batch_generator(
    data: list[np.ndarray],
    batch_size: int,
    seed: int | None = None,
) -> Iterator[list[np.ndarray]]:
    """Infinite seeded batch generator handling ``batch_size > len(data)`` safely."""
    n = len(data[0])
    sampler = BatchSampler(num_samples=n, batch_size=batch_size, balanced=False, seed=seed or 0)
    if seed is None:
        sampler.rng = np.random.default_rng()
    while True:
        idx = sampler.next_indices()
        yield [arr[idx] for arr in data]


def load_and_preprocess_datasets(config: ADAConfig | dict[str, Any]) -> dict[str, Any]:
    """Load source and target datasets with zero-leakage train/val/test splitting.

    - Source is split into stratified ``train / val / test`` (test_size=0.2 by default).
    - Normalization statistics are fitted strictly on **source train** (never val/test).
    - Target normalization defaults to ``source_stats`` (single-image deployable).
    """
    cfg = config if isinstance(config, ADAConfig) else ADAConfig.from_dict(config)

    src_records = load_image_records(cfg.source_path)
    tgt_records = load_image_records(cfg.target_path)

    Xs_raw, ys_raw = load_images_from_records(src_records, cfg.inp_dims, dtype=np.uint8)
    Xt_raw, yt_raw = load_images_from_records(tgt_records, cfg.inp_dims, dtype=np.uint8)

    all_classes = np.concatenate([ys_raw, yt_raw])
    num_classes = max(int(np.max(all_classes)) + 1, 2)

    train_idx, val_idx, test_idx = split_source_dataset(
        ys_raw,
        test_size=cfg.test_size,
        val_fraction=cfg.val_fraction,
        seed=cfg.seed,
    )

    norm_stats = NormalizationStats.fit(
        Xs_raw[train_idx],
        mode=cfg.normalization,
        network_name=cfg.network_name,
    )
    if cfg.target_normalization == "target_stats" and cfg.normalization == "zscore":
        tgt_norm_stats = NormalizationStats.fit(
            Xt_raw,
            mode="zscore",
            network_name=cfg.network_name,
        )
    else:
        tgt_norm_stats = norm_stats

    Xs_train = norm_stats.apply(Xs_raw[train_idx])
    Xs_val = norm_stats.apply(Xs_raw[val_idx])
    Xs_test = (
        norm_stats.apply(Xs_raw[test_idx])
        if len(test_idx) > 0
        else np.empty((0, *cfg.inp_dims), dtype=np.float32)
    )
    Xt = tgt_norm_stats.apply(Xt_raw)

    ys_onehot, yt_onehot = one_hot_encoding(ys_raw, yt_raw, num_classes=num_classes)
    assert yt_onehot is not None

    return {
        # Raw uint8 training slices (used when augmentation is enabled before normalization)
        "source_train_raw": Xs_raw[train_idx],
        "target_raw": Xt_raw,
        # Normalized splits (zero leakage)
        "source_train_data": Xs_train,
        "source_train_label": ys_onehot[train_idx],
        "source_train_int": ys_raw[train_idx],
        "source_val_data": Xs_val,
        "source_val_label": ys_onehot[val_idx],
        "source_val_int": ys_raw[val_idx],
        "source_test_data": Xs_test,
        "source_test_label": ys_onehot[test_idx],
        "source_test_int": ys_raw[test_idx],
        "target_data": Xt,
        "target_label": yt_onehot,
        "target_int": yt_raw,
        # Convenience full normalized views for reporting/diagnostics
        "source_data": norm_stats.apply(Xs_raw),
        "source_label": ys_onehot,
        "source_int": ys_raw,
        "source_domain_label": np.zeros(len(Xs_raw), dtype=np.float32),
        "target_domain_label": np.ones(len(Xt_raw), dtype=np.float32),
        # Metadata
        "train_indices": train_idx,
        "val_indices": val_idx,
        "test_indices": test_idx,
        "norm_stats": norm_stats,
        "target_norm_stats": tgt_norm_stats,
        "num_classes": num_classes,
    }


def create_dataset_txt(
    root_dir: str | Path,
    output_file: str | Path,
    covid_subdir: str = "COVID",
    noncovid_subdir: str = "non-COVID",
    extensions: tuple[str, ...] = DEFAULT_EXTENSIONS,
    recursive: bool = False,
) -> int:
    """Create a ``<image_path> <label>`` manifest from ``COVID/`` and ``non-COVID/`` folders.

    Label ``1`` = COVID-19 positive, label ``0`` = non-COVID-19.
    Returns the total number of entries written.
    """
    root = Path(root_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root directory not found: {root}")

    ext_lower = {e.lower() for e in extensions}
    lines: list[str] = []

    for label, subdir in [(1, covid_subdir), (0, noncovid_subdir)]:
        folder = root / subdir
        if not folder.is_dir():
            print(f"Warning: directory not found: {folder}")
            continue
        iterator = folder.rglob("*") if recursive else folder.iterdir()
        for entry in sorted(iterator):
            if entry.is_file() and entry.suffix.lower() in ext_lower:
                lines.append(f"{entry.resolve()} {label}")

    out_path = Path(output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    print(f"Written {len(lines)} entries to {out_path}")
    return len(lines)
