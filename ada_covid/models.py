"""Model architecture: backbone registry, classifier, discriminator, and inference heads."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.layers import (
    Activation,
    BatchNormalization,
    Conv2D,
    Dense,
    Dropout,
    GlobalAveragePooling2D,
    Input,
    MaxPooling2D,
)

from .config import ADAConfig
from .layers import GradientReversalLayer, L2Normalize


def _build_tiny_cnn(inp_dims: tuple[int, int, int], weights: str | None = None) -> Model:
    """Lightweight CNN backbone intended for fast unit tests and CPU smoke runs."""
    del weights
    inp = Input(shape=inp_dims, name="tiny_input")
    x = Conv2D(16, 3, padding="same", activation="relu", name="tiny_conv1")(inp)
    x = MaxPooling2D(2, name="tiny_pool1")(x)
    x = Conv2D(32, 3, padding="same", activation="relu", name="tiny_conv2")(x)
    x = GlobalAveragePooling2D(name="tiny_gap")(x)
    return Model(inputs=inp, outputs=x, name="TinyCNN")


BACKBONE_REGISTRY: dict[str, Callable[..., Any]] = {
    "ResNet50": tf.keras.applications.ResNet50,
    "ResNet101": tf.keras.applications.ResNet101,
    "DenseNet121": tf.keras.applications.DenseNet121,
    "EfficientNetB0": tf.keras.applications.EfficientNetB0,
    "MobileNetV2": tf.keras.applications.MobileNetV2,
    "VGG16": tf.keras.applications.VGG16,
    "TinyCNN": _build_tiny_cnn,
}


def _resolve_backbone_fn(network_name: str) -> Callable[..., Any]:
    for key, fn in BACKBONE_REGISTRY.items():
        if key.lower() == network_name.lower():
            return fn
    supported = ", ".join(BACKBONE_REGISTRY.keys())
    raise ValueError(f"Unsupported network_name {network_name!r}. Supported: {supported}")


@dataclass
class ADACovidModels:
    """Container for ADA-COVID Stage 1 decoupled submodels and composed views."""

    feature_extractor: Model
    classifier_head: Model
    discriminator_head: Model
    embedding_model: Model
    discriminator_model: Model
    grl_layer: GradientReversalLayer
    strategy: tf.distribute.Strategy


def build_feature_extractor(
    inp_dims: tuple[int, int, int] = (224, 224, 3),
    network_name: str = "ResNet50",
    weights: str | None = "imagenet",
    trainable: bool = True,
) -> Model:
    """Build a CNN feature extractor from the safe backbone registry (no eval)."""
    backbone_fn = _resolve_backbone_fn(network_name)
    if backbone_fn is _build_tiny_cnn:
        base = _build_tiny_cnn(inp_dims, weights=weights)
    else:
        base = backbone_fn(
            weights=weights,
            include_top=False,
            pooling="avg",
            input_shape=inp_dims,
        )
    base.trainable = trainable
    return base


def build_classifier_head(
    feature_dim: int,
    config: ADAConfig | dict[str, Any],
) -> Model:
    """Build the triplet embedding projection head: Dense-BN-ReLU-Drop (x2) -> L2Normalize."""
    cfg = config if isinstance(config, ADAConfig) else ADAConfig.from_dict(config)
    feat_in = Input(shape=(feature_dim,), name="cls_features")

    x = Dense(400, name="class_dense1")(feat_in)
    x = BatchNormalization(name="class_bn1")(x)
    x = Activation("relu", name="class_act1")(x)
    x = Dropout(cfg.drop_classifier, name="class_drop1")(x)

    x = Dense(100, name="class_dense2")(x)
    x = BatchNormalization(name="class_bn2")(x)
    x = Activation("relu", name="class_act2")(x)
    x = Dropout(cfg.drop_classifier, name="class_drop2")(x)

    x = Dense(cfg.embedding_size, activation=None, name="class_embed")(x)
    embeddings = L2Normalize(axis=1, name="class_l2_norm")(x)
    return Model(inputs=feat_in, outputs=embeddings, name="classifier_head")


def build_discriminator_head(
    feature_dim: int,
    config: ADAConfig | dict[str, Any],
) -> Model:
    """Build the domain discriminator head preceded by a GradientReversalLayer."""
    cfg = config if isinstance(config, ADAConfig) else ADAConfig.from_dict(config)
    init_lambda = 0.0 if cfg.grl_schedule == "dann" else cfg.hp_lambda
    feat_in = Input(shape=(feature_dim,), name="dis_features")

    x = GradientReversalLayer(hp_lambda=init_lambda, name="grl")(feat_in)

    x = Dense(400, name="dis_dense1")(x)
    if cfg.use_discriminator_bn:
        x = BatchNormalization(name="dis_bn1")(x)
    x = Activation("relu", name="dis_act1")(x)
    x = Dropout(cfg.drop_discriminator, name="dis_drop1")(x)

    x = Dense(100, name="dis_dense2")(x)
    if cfg.use_discriminator_bn:
        x = BatchNormalization(name="dis_bn2")(x)
    x = Activation("relu", name="dis_act2")(x)
    x = Dropout(cfg.drop_discriminator, name="dis_drop2")(x)

    x = Dense(1, name="dis_dense_last")(x)
    if cfg.use_discriminator_bn:
        x = BatchNormalization(name="dis_bn_last")(x)
    out = Activation("sigmoid", name="dis_act_last")(x)
    return Model(inputs=feat_in, outputs=out, name="discriminator_head")


def build_inference_head(
    embedding_size: int,
    num_classes: int,
    use_bn: bool = False,
    seed: int | None = None,
) -> Model:
    """Build the Stage 2 softmax classification head placed atop frozen embeddings."""
    initializer = (
        tf.keras.initializers.GlorotUniform(seed=seed)
        if seed is not None
        else "glorot_uniform"
    )
    emb_in = Input(shape=(embedding_size,), name="infer_embeddings")
    if use_bn:
        x = Dense(num_classes, kernel_initializer=initializer, name="infer_dense")(emb_in)
        x = BatchNormalization(name="infer_bn")(x)
        out = Activation("softmax", name="infer_softmax")(x)
    else:
        out = Dense(
            num_classes,
            activation="softmax",
            kernel_initializer=initializer,
            name="infer_softmax",
        )(emb_in)
    return Model(inputs=emb_in, outputs=out, name="inference_head")


def build_all_models(config: ADAConfig | dict[str, Any]) -> ADACovidModels:
    """Construct feature extractor, classifier head, discriminator head, and composed models."""
    cfg = config if isinstance(config, ADAConfig) else ADAConfig.from_dict(config)

    if cfg.number_of_gpus > 1 and len(tf.config.list_physical_devices("GPU")) > 1:
        strategy: tf.distribute.Strategy = tf.distribute.MirroredStrategy()
    else:
        strategy = tf.distribute.get_strategy()

    with strategy.scope():
        feature_extractor = build_feature_extractor(
            inp_dims=cfg.inp_dims,
            network_name=cfg.network_name,
            weights=cfg.pretrained_weights,
            trainable=True,
        )
        feature_dim = int(feature_extractor.output_shape[-1])
        classifier_head = build_classifier_head(feature_dim, cfg)
        discriminator_head = build_discriminator_head(feature_dim, cfg)

        inp = Input(shape=cfg.inp_dims, name="input_image")
        features = feature_extractor(inp)
        embeddings = classifier_head(features)
        domain_prob = discriminator_head(features)

        embedding_model = Model(inputs=inp, outputs=embeddings, name="embedding_model")
        discriminator_model = Model(inputs=inp, outputs=domain_prob, name="discriminator_model")
        grl_layer = discriminator_head.get_layer("grl")

    return ADACovidModels(
        feature_extractor=feature_extractor,
        classifier_head=classifier_head,
        discriminator_head=discriminator_head,
        embedding_model=embedding_model,
        discriminator_model=discriminator_model,
        grl_layer=grl_layer,
        strategy=strategy,
    )


def clone_model_with_weights(model: Model) -> Model:
    """Clone a Keras Functional model and copy its weights without mutating the original."""
    cloned = tf.keras.models.clone_model(model)
    cloned.set_weights(model.get_weights())
    return cloned


def build_inference_model(
    trained_embedding_model: Model,
    config: ADAConfig | dict[str, Any],
    inference_head: Model | None = None,
    freeze_backbone: bool | None = None,
) -> Model:
    """Compose a standalone Stage 2 inference model without mutating ``trained_embedding_model``."""
    cfg = config if isinstance(config, ADAConfig) else ADAConfig.from_dict(config)
    freeze = cfg.stage2_freeze_backbone if freeze_backbone is None else freeze_backbone

    emb_model = clone_model_with_weights(trained_embedding_model)
    emb_model.trainable = not freeze

    emb_dim = int(emb_model.output_shape[-1])
    head = (
        inference_head
        if inference_head is not None
        else build_inference_head(
            embedding_size=emb_dim,
            num_classes=cfg.num_classes,
            use_bn=cfg.use_inference_bn,
            seed=cfg.seed,
        )
    )

    inp = Input(shape=cfg.inp_dims, name="inference_input")
    emb = emb_model(inp, training=False if freeze else None)
    out = head(emb)
    inference_model = Model(inputs=inp, outputs=out, name="ada_covid_inference_model")
    inference_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=cfg.stage2_lr),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return inference_model
