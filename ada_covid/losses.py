"""Semi-hard triplet loss (TensorFlow 2 / Keras 3 compatible, numerically safe)."""

from __future__ import annotations

import tensorflow as tf


def pairwise_distance(feature: tf.Tensor, squared: bool = False) -> tf.Tensor:
    """Compute pairwise Euclidean (or squared Euclidean) distance matrix."""
    feature = tf.convert_to_tensor(feature)
    sq_sum = tf.reduce_sum(tf.square(feature), axis=1, keepdims=True)
    distances_sq = sq_sum + tf.transpose(sq_sum) - 2.0 * tf.matmul(feature, tf.transpose(feature))
    distances_sq = tf.maximum(distances_sq, 0.0)

    error_mask = tf.less_equal(distances_sq, 0.0)
    if squared:
        distances = distances_sq
    else:
        distances = tf.sqrt(
            distances_sq + tf.cast(error_mask, distances_sq.dtype) * 1e-16
        )

    distances = distances * tf.cast(tf.logical_not(error_mask), distances.dtype)
    num_data = tf.shape(feature)[0]
    mask_offdiag = 1.0 - tf.eye(num_data, dtype=distances.dtype)
    return distances * mask_offdiag


def masked_maximum(data: tf.Tensor, mask: tf.Tensor, dim: int = 1) -> tf.Tensor:
    """Elementwise masked maximum along ``dim`` (safe when mask is all zeros)."""
    axis_min = tf.reduce_min(data, axis=dim, keepdims=True)
    return tf.reduce_max((data - axis_min) * mask, axis=dim, keepdims=True) + axis_min


def masked_minimum(data: tf.Tensor, mask: tf.Tensor, dim: int = 1) -> tf.Tensor:
    """Elementwise masked minimum along ``dim`` (safe when mask is all zeros)."""
    axis_max = tf.reduce_max(data, axis=dim, keepdims=True)
    return tf.reduce_min((data - axis_max) * mask, axis=dim, keepdims=True) + axis_max


def triplet_semihard_loss(
    y_true: tf.Tensor,
    y_pred: tf.Tensor,
    margin: float = 1.0,
    squared: bool = True,
) -> tf.Tensor:
    """Compute online semi-hard triplet loss (Schroff et al., FaceNet 2015).

    Unlike the broken legacy implementation that discarded ``y_true`` and sliced
    ``y_pred[:, :1]``, this implementation takes:
    - ``y_true``: integer class labels of shape ``(batch_size,)`` or ``(batch_size, 1)``.
    - ``y_pred``: embedding vectors of shape ``(batch_size, embedding_dim)``.

    Safely returns ``0.0`` (never ``NaN``) when a batch contains no valid positive
    pairs or no negative pairs for an anchor.
    """
    embeddings = tf.cast(y_pred, tf.float32)
    labels = tf.reshape(tf.cast(y_true, tf.int32), [-1, 1])
    margin_t = tf.cast(margin, tf.float32)

    pdist_matrix = pairwise_distance(embeddings, squared=squared)

    adjacency = tf.equal(labels, tf.transpose(labels))
    adjacency_not = tf.logical_not(adjacency)

    batch_size = tf.shape(labels)[0]

    # For each anchor i and positive j, find the closest negative k with D(i, k) > D(i, j)
    pdist_tile = tf.tile(pdist_matrix, [batch_size, 1])
    mask = tf.logical_and(
        tf.tile(adjacency_not, [batch_size, 1]),
        tf.greater(pdist_tile, tf.reshape(tf.transpose(pdist_matrix), [-1, 1])),
    )
    mask_final = tf.reshape(
        tf.greater(tf.reduce_sum(tf.cast(mask, tf.float32), axis=1, keepdims=True), 0.0),
        [batch_size, batch_size],
    )
    mask_final = tf.transpose(mask_final)

    adjacency_not_f = tf.cast(adjacency_not, tf.float32)
    mask_f = tf.cast(mask, tf.float32)

    negatives_outside = tf.reshape(
        masked_minimum(pdist_tile, mask_f), [batch_size, batch_size]
    )
    negatives_outside = tf.transpose(negatives_outside)

    negatives_inside = tf.tile(
        masked_maximum(pdist_matrix, adjacency_not_f), [1, batch_size]
    )

    semi_hard_negatives = tf.where(mask_final, negatives_outside, negatives_inside)

    loss_mat = margin_t + pdist_matrix - semi_hard_negatives

    # Exclude self-pairs and anchors that have zero negative pairs in the batch
    has_negatives = tf.cast(tf.reduce_any(adjacency_not, axis=1, keepdims=True), tf.float32)
    mask_positives = (
        tf.cast(adjacency, tf.float32) - tf.eye(batch_size, dtype=tf.float32)
    ) * has_negatives

    num_positives = tf.reduce_sum(mask_positives)
    total_loss = tf.reduce_sum(tf.maximum(loss_mat * mask_positives, 0.0))

    return tf.math.divide_no_nan(total_loss, num_positives)


@tf.keras.utils.register_keras_serializable(package="ada_covid")
class TripletSemiHardLoss(tf.keras.losses.Loss):
    """Keras Loss wrapper for online semi-hard triplet loss."""

    def __init__(
        self,
        margin: float = 1.0,
        squared: bool = True,
        name: str = "triplet_semihard_loss",
        **kwargs,
    ):
        super().__init__(name=name, **kwargs)
        self.margin = float(margin)
        self.squared = bool(squared)

    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        return triplet_semihard_loss(
            y_true, y_pred, margin=self.margin, squared=self.squared
        )

    def get_config(self) -> dict:
        config = super().get_config()
        config.update({"margin": self.margin, "squared": self.squared})
        return config
