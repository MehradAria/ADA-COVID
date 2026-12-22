"""Tests for ADAConfig validation and JSON serialization."""

from __future__ import annotations

from pathlib import Path

import pytest

from ada_covid.config import ADAConfig, get_default_config


def test_default_config_values() -> None:
    cfg = ADAConfig()
    assert cfg.network_name == "ResNet50"
    assert cfg.normalization == "zscore"
    assert cfg.grl_schedule == "dann"
    assert cfg.checkpoint_metric == "source_val_acc"
    assert cfg.use_inference_bn is False
    assert cfg.batch_size == 32
    assert cfg.lr_classifier == pytest.approx(1e-4)
    assert cfg.lr_discriminator == pytest.approx(1e-5)

    d = get_default_config()
    assert d["grl_schedule"] == "dann"
    assert d["inp_dims"] == [224, 224, 3]


def test_config_json_round_trip(tmp_path: Path) -> None:
    cfg = ADAConfig(network_name="DenseNet121", embedding_size=128, inp_dims=(160, 192, 3))
    path = cfg.save_json(tmp_path / "cfg.json")
    loaded = ADAConfig.load_json(path)
    assert loaded.network_name == "DenseNet121"
    assert loaded.embedding_size == 128
    assert loaded.inp_dims == (160, 192, 3)


def test_config_weights_none_string_coercion() -> None:
    cfg = ADAConfig(pretrained_weights="none")
    assert cfg.pretrained_weights is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"batch_size": 3},  # < 4
        {"batch_size": 9},  # odd
        {"drop_classifier": 1.0},
        {"triplet_margin": 0.0},
        {"grl_schedule": "invalid"},
        {"normalization": "unknown"},
        {"checkpoint_metric": "bogus"},
        {"test_size": 0.6},
        {"cv_folds": 1},
    ],
)
def test_config_validation_errors(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        ADAConfig(**kwargs)
