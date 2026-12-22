"""Tests for data loading, resizing, zero-leakage normalization, augmentation, and batching."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ada_covid.config import ADAConfig
from ada_covid.data import (
    BatchSampler,
    NormalizationStats,
    augment_batch,
    build_augmentation_pipeline,
    load_and_preprocess_datasets,
    load_image_records,
    load_images_from_records,
)


def test_manifest_parses_paths_with_spaces(synthetic_manifests: dict[str, Path]) -> None:
    records = load_image_records(synthetic_manifests["source"])
    assert len(records) == 24
    assert any("ct scan " in path for path, _ in records)


def test_nonsquare_resize_order_hw_to_wh(tmp_path: Path) -> None:
    img_path = tmp_path / "rect.png"
    Image.fromarray(np.zeros((20, 40, 3), dtype=np.uint8)).save(img_path)
    arr, labels = load_images_from_records([(str(img_path), 1)], inp_dims=(64, 96, 3))
    assert arr.shape == (1, 64, 96, 3)
    assert labels.tolist() == [1]


def test_normalization_stats_round_trip_and_zero_leakage(tiny_config: ADAConfig) -> None:
    ds = load_and_preprocess_datasets(tiny_config)
    stats: NormalizationStats = ds["norm_stats"]

    # Fitted strictly on source train split
    expected_mean = float(ds["source_train_raw"].astype(np.float32).mean())
    expected_std = float(ds["source_train_raw"].astype(np.float32).std())
    assert stats.mean == pytest.approx(expected_mean, rel=1e-5)
    assert stats.std == pytest.approx(expected_std, rel=1e-5)

    # Disjoint splits
    tr, va, te = set(ds["train_indices"]), set(ds["val_indices"]), set(ds["test_indices"])
    assert tr.isdisjoint(va) and tr.isdisjoint(te) and va.isdisjoint(te)

    # JSON round-trip
    out = Path(tiny_config.output_dir) / "norm_stats.json"
    stats.save_json(out)
    loaded = NormalizationStats.load_json(out)
    assert loaded == stats


def test_augmentation_batch_safe_and_bounded() -> None:
    rng = np.random.default_rng(7)
    batch = rng.integers(0, 256, size=(4, 32, 32, 3), dtype=np.uint8)

    aug_out = augment_batch(batch)
    assert aug_out.shape == batch.shape
    assert np.isfinite(aug_out).all()
    assert aug_out.min() >= 0.0 and aug_out.max() <= 255.0

    keras_aug = build_augmentation_pipeline()
    k_out = keras_aug(batch.astype(np.float32), training=True).numpy()
    assert k_out.shape == batch.shape
    assert np.isfinite(k_out).all()
    assert k_out.min() >= 0.0 and k_out.max() <= 255.0


def test_balanced_batch_sampler_guarantees_both_classes() -> None:
    labels = np.array([0] * 10 + [1] * 10, dtype=np.int32)
    sampler = BatchSampler(num_samples=20, batch_size=8, labels=labels, balanced=True, seed=42)
    for _ in range(10):
        idx = sampler.next_indices()
        batch_labels = labels[idx]
        assert len(idx) == 8
        assert (batch_labels == 0).sum() == 4
        assert (batch_labels == 1).sum() == 4


def test_batch_sampler_handles_oversampling_when_batch_gt_n() -> None:
    labels = np.array([0, 0, 1, 1], dtype=np.int32)
    sampler = BatchSampler(num_samples=4, batch_size=8, labels=labels, balanced=True, seed=1)
    idx = sampler.next_indices()
    assert len(idx) == 8
