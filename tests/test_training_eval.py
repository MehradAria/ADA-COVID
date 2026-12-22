"""Tests for adversarial gradient reversal direction, Stage 1/2 training, and metrics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf

from ada_covid.config import ADAConfig
from ada_covid.data import load_and_preprocess_datasets
from ada_covid.evaluation import compute_classification_metrics, predict_single_image
from ada_covid.models import build_all_models, build_inference_model
from ada_covid.training import compute_grl_lambda, stage2_train, train


def test_grl_schedule_math() -> None:
    assert compute_grl_lambda(0.0, max_lambda=1.0, schedule="dann") == pytest.approx(0.0)
    assert compute_grl_lambda(1.0, max_lambda=1.0, schedule="dann") == pytest.approx(
        2.0 / (1.0 + np.exp(-10.0)) - 1.0
    )
    assert compute_grl_lambda(0.3, max_lambda=0.8, schedule="constant") == pytest.approx(0.8)


def test_grl_reverses_domain_gradient_on_feature_extractor(tiny_config: ADAConfig) -> None:
    """Verify GRL actually opposes domain discrimination instead of double-negating."""
    models = build_all_models(tiny_config)
    grl = models.grl_layer
    x = tf.random.normal((6, *tiny_config.inp_dims))
    y_dom = tf.constant([[0.0], [0.0], [0.0], [1.0], [1.0], [1.0]], dtype=tf.float32)
    bce = tf.keras.losses.BinaryCrossentropy()

    fe_var = models.feature_extractor.trainable_variables[0]

    # Compare gradient with GRL lambda=+1 vs lambda=-1 (non-reversed)
    # Use training=False so Dropout masks do not differ between calls
    grl.set_lambda(1.0)
    with tf.GradientTape() as tape:
        feats = models.feature_extractor(x, training=False)
        dom = models.discriminator_head(feats, training=False)
        loss = bce(y_dom, dom)
    g_reversed = tape.gradient(loss, fe_var).numpy()

    grl.set_lambda(-1.0)
    with tf.GradientTape() as tape:
        feats = models.feature_extractor(x, training=False)
        dom = models.discriminator_head(feats, training=False)
        loss = bce(y_dom, dom)
    g_standard = tape.gradient(loss, fe_var).numpy()

    # Exact negation on feature extractor!
    np.testing.assert_allclose(g_reversed, -g_standard, atol=1e-5)
    assert np.linalg.norm(g_reversed) > 0.0


def test_stage1_saves_checkpoint_and_history_and_stage2_trains(tiny_config: ADAConfig) -> None:
    ds = load_and_preprocess_datasets(tiny_config)
    models = build_all_models(tiny_config)
    run_dir = Path(tiny_config.output_dir) / "unit_run"

    history, best_ckpt = train(tiny_config, models, ds, run_dir=run_dir)
    assert len(history["iter"]) == 2
    assert history["grl_lambda"][0] < history["grl_lambda"][-1]
    assert best_ckpt is not None and best_ckpt.is_file()
    assert (run_dir / "history.json").is_file()
    assert (run_dir / "training.log").is_file()
    assert np.all(np.isfinite(history["total_loss"]))

    inf_model, cv_summary = stage2_train(models.embedding_model, ds, config=tiny_config)
    assert cv_summary["n_splits"] >= 2
    assert len(cv_summary["fold_val_accuracies"]) == cv_summary["n_splits"]
    assert inf_model.output_shape == (None, 2)


def test_stage1_jit_and_augmentation_work(tiny_config: ADAConfig) -> None:
    """Verify @tf.function training step (default use_jit=True) works with dynamic GRL and aug."""
    cfg = ADAConfig.from_dict(
        {
            **tiny_config.to_dict(),
            "use_jit": True,
            "augmentation": True,
            "num_iterations": 4,
            "test_interval": 2,
            "snapshot_interval": 1,
        }
    )
    ds = load_and_preprocess_datasets(cfg)
    models = build_all_models(cfg)
    run_dir = Path(cfg.output_dir) / "jit_aug_run"
    history, best_ckpt = train(cfg, models, ds, run_dir=run_dir)
    assert len(history["iter"]) == 2
    assert np.all(np.isfinite(history["total_loss"]))
    assert best_ckpt is not None and best_ckpt.is_file()


def test_resnet50_single_train_step_cpu() -> None:
    """Verify default ResNet50 architecture executes a full forward+backward DANN step."""
    cfg = ADAConfig(
        network_name="ResNet50",
        pretrained_weights=None,
        inp_dims=(64, 64, 3),
        embedding_size=64,
        batch_size=4,
        num_iterations=2,
        test_interval=2,
        snapshot_interval=1,
        grl_schedule="dann",
        use_jit=True,
        augmentation=False,
    )
    models = build_all_models(cfg)
    x = tf.random.normal((4, 64, 64, 3))
    y_src = tf.constant([0, 1], dtype=tf.int32)
    y_dom = tf.constant([[0.0], [0.0], [1.0], [1.0]], dtype=tf.float32)

    models.grl_layer.set_lambda(0.5)
    with tf.GradientTape() as tape:
        feats = models.feature_extractor(x, training=True)
        embs = models.classifier_head(feats, training=True)
        dom = models.discriminator_head(feats, training=True)
        loss_cls = tf.reduce_sum(tf.square(embs[:2])) + tf.cast(y_src[0], tf.float32) * 0.0
        loss_dis = tf.keras.losses.BinaryCrossentropy()(y_dom, dom)
        total = cfg.class_loss_weight * loss_cls + cfg.dis_loss_weight * loss_dis

    all_vars = (
        models.feature_extractor.trainable_variables
        + models.classifier_head.trainable_variables
        + models.discriminator_head.trainable_variables
    )
    grads = tape.gradient(total, all_vars)
    assert any(g is not None and np.isfinite(g.numpy()).all() for g in grads)


def test_binary_metrics_positive_class_exact() -> None:
    # TP=2, FN=1, TN=2, FP=1 -> acc=4/6, prec=2/3, rec=2/3, spec=2/3
    y_true = np.array([1, 1, 1, 0, 0, 0])
    # Predicted class: [1, 1, 0, 0, 0, 1]
    probs = np.array(
        [
            [0.1, 0.9],
            [0.2, 0.8],
            [0.7, 0.3],
            [0.9, 0.1],
            [0.8, 0.2],
            [0.4, 0.6],
        ],
        dtype=np.float32,
    )
    m = compute_classification_metrics(y_true, probs, num_classes=2)
    assert m["accuracy"] == pytest.approx(4 / 6)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["specificity"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(2 / 3)
    assert m["confusion_matrix"] == [[2, 1], [1, 2]]
    assert 0.0 <= m["roc_auc"] <= 1.0


def test_predict_single_image_uses_saved_norm_stats(
    tiny_config: ADAConfig, synthetic_manifests: dict[str, Path]
) -> None:
    ds = load_and_preprocess_datasets(tiny_config)
    models = build_all_models(tiny_config)
    inf_model = build_inference_model(models.embedding_model, tiny_config)

    first_img = synthetic_manifests["target"].read_text(encoding="utf-8").splitlines()[0].rsplit(
        maxsplit=1
    )[0]
    res = predict_single_image(
        model=inf_model,
        image_path=first_img,
        norm_stats=ds["norm_stats"],
        inp_dims=tiny_config.inp_dims,
    )
    assert res["used_saved_norm_stats"] is True
    assert res["prediction"] in ("Non-COVID-19", "COVID-19")
    assert 0.0 <= res["covid_probability"] <= 1.0
