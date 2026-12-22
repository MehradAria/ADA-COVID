"""Shared synthetic fixtures for fast, deterministic CPU testing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ada_covid.config import ADAConfig
from ada_covid.data import create_dataset_txt


def _make_synthetic_ct(
    rng: np.random.Generator,
    is_covid: bool,
    domain_shift: float,
    size: tuple[int, int] = (48, 48),
) -> np.ndarray:
    """Generate a synthetic CT-like RGB image with controllable class & domain signal.

    - Class signal: subtle central bright ellipse (COVID) vs dark cavity (non-COVID).
    - Domain signal: global brightness/tint offset mimicking scanner differences.
    """
    h, w = size
    yy, xx = np.mgrid[0:h, 0:w]
    cy, cx = h / 2.0, w / 2.0
    dist = ((yy - cy) / (h * 0.32)) ** 2 + ((xx - cx) / (w * 0.32)) ** 2

    img = np.full((h, w, 3), 90.0 + domain_shift, dtype=np.float32)
    lung_mask = dist < 1.0
    img[lung_mask] = (180.0 if is_covid else 40.0) + domain_shift
    img += rng.normal(0.0, 12.0, size=img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def _populate_dataset(
    root: Path,
    n_per_class: int,
    domain_shift: float,
    seed: int,
    size: tuple[int, int] = (48, 48),
    space_in_name: bool = False,
) -> Path:
    rng = np.random.default_rng(seed)
    covid_dir = root / "COVID"
    noncovid_dir = root / "non-COVID"
    covid_dir.mkdir(parents=True, exist_ok=True)
    noncovid_dir.mkdir(parents=True, exist_ok=True)

    prefix = "ct scan " if space_in_name else "ct_"
    for i in range(n_per_class):
        arr_pos = _make_synthetic_ct(rng, is_covid=True, domain_shift=domain_shift, size=size)
        Image.fromarray(arr_pos).save(covid_dir / f"{prefix}pos_{i:03d}.png")
        arr_neg = _make_synthetic_ct(rng, is_covid=False, domain_shift=domain_shift, size=size)
        Image.fromarray(arr_neg).save(noncovid_dir / f"{prefix}neg_{i:03d}.png")

    manifest = root / "manifest.txt"
    create_dataset_txt(root, manifest)
    return manifest


@pytest.fixture
def synthetic_manifests(tmp_path: Path) -> dict[str, Path]:
    """Create tiny source & target synthetic CT datasets (with spaces in source filenames)."""
    src_manifest = _populate_dataset(
        tmp_path / "source dataset",
        n_per_class=12,
        domain_shift=-25.0,
        seed=101,
        space_in_name=True,
    )
    tgt_manifest = _populate_dataset(
        tmp_path / "target dataset",
        n_per_class=8,
        domain_shift=35.0,
        seed=202,
        space_in_name=False,
    )
    return {"source": src_manifest, "target": tgt_manifest, "root": tmp_path}


@pytest.fixture
def tiny_config(synthetic_manifests: dict[str, Path], tmp_path: Path) -> ADAConfig:
    """Fast CPU configuration using TinyCNN for unit/integration tests."""
    return ADAConfig(
        network_name="TinyCNN",
        pretrained_weights=None,
        inp_dims=(32, 32, 3),
        embedding_size=16,
        batch_size=8,
        num_iterations=8,
        test_interval=4,
        snapshot_interval=1,
        eval_batch_size=16,
        cv_folds=3,
        stage2_epochs=3,
        stage2_batch_size=8,
        stage2_patience=2,
        test_size=0.25,
        val_fraction=0.25,
        augmentation=False,
        grl_schedule="dann",
        source_path=str(synthetic_manifests["source"]),
        target_path=str(synthetic_manifests["target"]),
        output_dir=str(tmp_path / "outputs"),
        use_jit=False,
        seed=27,
    )
