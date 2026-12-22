"""Tests for model building, backbone registry, non-mutation, and Keras 3 saving."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf

from ada_covid.config import ADAConfig
from ada_covid.models import build_all_models, build_feature_extractor, build_inference_model


def test_invalid_backbone_raises() -> None:
    with pytest.raises(ValueError, match="Unsupported network_name"):
        build_feature_extractor((64, 64, 3), network_name="NotARealBackbone", weights=None)


def test_resnet50_shape_with_no_weights() -> None:
    backbone = build_feature_extractor((64, 64, 3), network_name="ResNet50", weights=None)
    assert backbone.output_shape == (None, 2048)


def test_build_inference_model_does_not_mutate_embedding_model(tiny_config: ADAConfig) -> None:
    models = build_all_models(tiny_config)
    assert models.embedding_model.trainable is True

    inf_model = build_inference_model(models.embedding_model, tiny_config, freeze_backbone=True)
    # Original embedding_model must remain trainable (not mutated in place)
    assert models.embedding_model.trainable is True
    assert inf_model.output_shape == (None, tiny_config.num_classes)


def test_embedding_and_inference_models_save_and_reload_safe_mode(
    tiny_config: ADAConfig, tmp_path: Path
) -> None:
    models = build_all_models(tiny_config)
    inf_model = build_inference_model(models.embedding_model, tiny_config)

    x = np.random.default_rng(1).normal(size=(3, *tiny_config.inp_dims)).astype(np.float32)
    emb_before = models.embedding_model.predict(x, verbose=0)
    inf_before = inf_model.predict(x, verbose=0)

    emb_path = tmp_path / "emb.keras"
    inf_path = tmp_path / "inf.keras"
    models.embedding_model.save(emb_path)
    inf_model.save(inf_path)

    emb_loaded = tf.keras.models.load_model(emb_path, safe_mode=True)
    inf_loaded = tf.keras.models.load_model(inf_path, safe_mode=True)

    np.testing.assert_allclose(emb_loaded.predict(x, verbose=0), emb_before, atol=1e-5)
    np.testing.assert_allclose(inf_loaded.predict(x, verbose=0), inf_before, atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(emb_before, axis=1), np.ones(3), atol=1e-5)
