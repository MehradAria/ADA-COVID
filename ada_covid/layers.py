"""Custom Keras 3-serializable layers for ADA-COVID.

Includes:
- GradientReversalLayer: Identity forward pass, gradient negation scaled by
  ``hp_lambda`` during backpropagation (Ganin & Lempitsky, 2015).
- L2Normalize: Unit-sphere normalization layer replacing unserializable Lambda layers.

Reference:
    Ganin, Y., & Lempitsky, V. (2015). Unsupervised Domain Adaptation by
    Backpropagation. ICML. https://arxiv.org/abs/1409.7495
"""

from __future__ import annotations

import tensorflow as tf


@tf.custom_gradient
def _reverse_gradient(x: tf.Tensor, hp_lambda: tf.Tensor):
    """Module-level custom gradient op compatible with @tf.function and Keras 3."""

    def grad(dy: tf.Tensor) -> tuple[tf.Tensor, None]:
        return -tf.cast(hp_lambda, dy.dtype) * dy, None

    return tf.identity(x), grad


@tf.keras.utils.register_keras_serializable(package="ada_covid")
class GradientReversalLayer(tf.keras.layers.Layer):
    """Reverses gradients by ``-hp_lambda`` during backpropagation."""

    def __init__(self, hp_lambda: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self._init_lambda = float(hp_lambda)
        self.hp_lambda_var: tf.Variable | None = None

    def build(self, input_shape) -> None:
        self.hp_lambda_var = self.add_weight(
            name="hp_lambda",
            shape=(),
            dtype=tf.float32,
            initializer=tf.keras.initializers.Constant(self._init_lambda),
            trainable=False,
        )
        super().build(input_shape)

    @property
    def hp_lambda(self) -> float:
        """Current gradient reversal weight."""
        if self.hp_lambda_var is None:
            return self._init_lambda
        return float(self.hp_lambda_var.numpy())

    def set_lambda(self, value: float) -> None:
        """Update ``hp_lambda`` in place without triggering graph retracing."""
        val = float(value)
        self._init_lambda = val
        if self.hp_lambda_var is not None:
            self.hp_lambda_var.assign(val)

    def call(self, inputs: tf.Tensor, training: bool | None = None) -> tf.Tensor:
        del training
        lam = (
            self.hp_lambda_var
            if self.hp_lambda_var is not None
            else tf.constant(self._init_lambda)
        )
        return _reverse_gradient(inputs, lam)

    def compute_output_shape(self, input_shape):
        return input_shape

    def get_config(self) -> dict:
        config = super().get_config()
        config.update({"hp_lambda": self.hp_lambda})
        return config


@tf.keras.utils.register_keras_serializable(package="ada_covid")
class L2Normalize(tf.keras.layers.Layer):
    """L2-normalizes inputs along a given axis (Keras 3 safe serialization)."""

    def __init__(self, axis: int = -1, epsilon: float = 1e-12, **kwargs):
        super().__init__(**kwargs)
        self.axis = int(axis)
        self.epsilon = float(epsilon)

    def call(self, inputs: tf.Tensor, training: bool | None = None) -> tf.Tensor:
        del training
        return tf.math.l2_normalize(inputs, axis=self.axis, epsilon=self.epsilon)

    def compute_output_shape(self, input_shape):
        return input_shape

    def get_config(self) -> dict:
        config = super().get_config()
        config.update({"axis": self.axis, "epsilon": self.epsilon})
        return config
