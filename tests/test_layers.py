"""Tests for GradientReversalLayer and L2Normalize (Keras 3 & graph-mode safe)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf

from ada_covid.layers import GradientReversalLayer, L2Normalize


def test_grl_forward_identity_and_backward_negation_eager() -> None:
    layer = GradientReversalLayer(hp_lambda=2.5)
    x = tf.constant([[1.0, -2.0, 3.0]], dtype=tf.float32)

    with tf.GradientTape() as tape:
        tape.watch(x)
        y = layer(x)
        loss = tf.reduce_sum(y * tf.constant([[1.0, 2.0, 3.0]]))

    np.testing.assert_allclose(y.numpy(), x.numpy())
    grad = tape.gradient(loss, x)
    expected = -2.5 * np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
    np.testing.assert_allclose(grad.numpy(), expected, rtol=1e-5)


def test_grl_dynamic_lambda_in_tf_function() -> None:
    layer = GradientReversalLayer(hp_lambda=0.5)

    @tf.function
    def compute_grad(x: tf.Tensor) -> tf.Tensor:
        with tf.GradientTape() as tape:
            tape.watch(x)
            y = layer(x)
            loss = tf.reduce_sum(y)
        return tape.gradient(loss, x)

    x = tf.ones((2, 4), dtype=tf.float32)
    g1 = compute_grad(x).numpy()
    np.testing.assert_allclose(g1, -0.5 * np.ones((2, 4), dtype=np.float32))

    # Update hp_lambda in place without retracing
    layer.set_lambda(1.75)
    g2 = compute_grad(x).numpy()
    np.testing.assert_allclose(g2, -1.75 * np.ones((2, 4), dtype=np.float32))


def test_grl_and_l2norm_keras3_safe_serialization(tmp_path: Path) -> None:
    inp = tf.keras.Input(shape=(8,))
    x = GradientReversalLayer(hp_lambda=0.75, name="test_grl")(inp)
    x = tf.keras.layers.Dense(6, name="proj")(x)
    out = L2Normalize(axis=-1, name="norm")(x)
    model = tf.keras.Model(inp, out)

    sample = np.random.default_rng(0).normal(size=(4, 8)).astype(np.float32)
    preds_before = model.predict(sample, verbose=0)
    norms = np.linalg.norm(preds_before, axis=-1)
    np.testing.assert_allclose(norms, np.ones(4), atol=1e-5)

    save_path = tmp_path / "custom_layers.keras"
    model.save(save_path)
    reloaded = tf.keras.models.load_model(save_path, safe_mode=True)
    preds_after = reloaded.predict(sample, verbose=0)

    np.testing.assert_allclose(preds_after, preds_before, atol=1e-6)
    assert reloaded.get_layer("test_grl").hp_lambda == pytest.approx(0.75)
