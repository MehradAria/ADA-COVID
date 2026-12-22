"""Tests for triplet_semihard_loss verifying the fixed label/embedding contract."""

from __future__ import annotations

import numpy as np
import tensorflow as tf

from ada_covid.losses import TripletSemiHardLoss, pairwise_distance, triplet_semihard_loss


def test_pairwise_distance_symmetry_and_zero_diag() -> None:
    x = tf.constant([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]], dtype=tf.float32)
    d_sq = pairwise_distance(x, squared=True).numpy()
    np.testing.assert_allclose(np.diag(d_sq), np.zeros(3), atol=1e-6)
    np.testing.assert_allclose(d_sq, d_sq.T, atol=1e-6)
    assert d_sq[0, 1] == np.float32(2.0)
    assert d_sq[0, 2] == np.float32(4.0)


def test_triplet_loss_uses_y_true_labels() -> None:
    embeddings = tf.math.l2_normalize(
        tf.constant(
            [
                [1.0, 0.0, 0.0],
                [0.9, 0.1, 0.0],
                [-1.0, 0.0, 0.0],
                [-0.9, -0.1, 0.0],
            ],
            dtype=tf.float32,
        ),
        axis=1,
    )
    well_separated_labels = tf.constant([0, 0, 1, 1], dtype=tf.int32)
    swapped_labels = tf.constant([0, 1, 0, 1], dtype=tf.int32)

    loss_good = float(triplet_semihard_loss(well_separated_labels, embeddings, margin=1.0).numpy())
    loss_bad = float(triplet_semihard_loss(swapped_labels, embeddings, margin=1.0).numpy())

    assert loss_good == 0.0
    assert loss_bad > loss_good + 1.0


def test_triplet_loss_uses_embedding_dim_zero() -> None:
    # Difference exists ONLY in dimension 0 (legacy code sliced y_pred[:, 1:] and dropped it!)
    embeddings = tf.constant(
        [
            [2.0, 0.0, 0.0],
            [1.9, 0.0, 0.0],
            [-2.0, 0.0, 0.0],
            [-1.9, 0.0, 0.0],
        ],
        dtype=tf.float32,
    )
    labels = tf.constant([0, 1, 0, 1], dtype=tf.int32)
    with tf.GradientTape() as tape:
        tape.watch(embeddings)
        loss = triplet_semihard_loss(labels, embeddings, margin=1.0)
    grad = tape.gradient(loss, embeddings).numpy()

    assert float(loss.numpy()) > 0.0
    assert np.any(np.abs(grad[:, 0]) > 0.0)


def test_triplet_loss_single_class_and_unique_classes_no_nan() -> None:
    embeddings = tf.math.l2_normalize(
        tf.constant([[1.0, 0.2], [0.8, 0.5], [-0.5, 0.7], [-0.9, -0.3]], dtype=tf.float32),
        axis=1,
    )
    all_same = tf.constant([1, 1, 1, 1], dtype=tf.int32)
    all_unique = tf.constant([0, 1, 2, 3], dtype=tf.int32)

    loss_same = float(triplet_semihard_loss(all_same, embeddings).numpy())
    loss_uniq = float(triplet_semihard_loss(all_unique, embeddings).numpy())

    assert np.isfinite(loss_same) and loss_same == 0.0
    assert np.isfinite(loss_uniq) and loss_uniq == 0.0


def test_triplet_loss_keras_wrapper() -> None:
    loss_fn = TripletSemiHardLoss(margin=0.5)
    labels = tf.constant([[0], [0], [1], [1]], dtype=tf.int32)
    embs = tf.constant([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]], dtype=tf.float32)
    val = float(loss_fn(labels, embs).numpy())
    assert np.isfinite(val) and val > 0.0
    assert loss_fn.get_config()["margin"] == 0.5
