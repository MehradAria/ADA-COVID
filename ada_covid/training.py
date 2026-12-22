"""Single-step adversarial DANN training loop and leak-free Stage 2 fine-tuning."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold

from .config import ADAConfig
from .data import BatchSampler, augment_batch
from .losses import triplet_semihard_loss
from .models import ADACovidModels, build_inference_head, build_inference_model
from .utils import save_json


def prepare_triplet_labels(one_hot_labels: np.ndarray) -> np.ndarray:
    """Convert one-hot labels to ``(N, 1)`` int32 class IDs."""
    return np.asarray(one_hot_labels.argmax(axis=1).reshape(-1, 1), dtype=np.int32)


def compute_grl_lambda(
    progress: float,
    max_lambda: float = 1.0,
    schedule: str = "dann",
    gamma: float = 10.0,
) -> float:
    """Compute the Gradient Reversal Layer weight at normalized progress ``p in [0, 1]``.

    When ``schedule == "dann"``, applies Ganin & Lempitsky (2015):
        lambda(p) = max_lambda * (2 / (1 + exp(-gamma * p)) - 1)
    """
    p = min(max(float(progress), 0.0), 1.0)
    if schedule == "constant":
        return float(max_lambda)
    if schedule == "dann":
        return float(max_lambda * (2.0 / (1.0 + math.exp(-gamma * p)) - 1.0))
    raise ValueError(f"Unknown GRL schedule: {schedule!r}")


def _nearest_centroid_predict(embeds: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    dists = np.linalg.norm(embeds[:, None, :] - centroids[None, :, :], axis=2)
    return np.asarray(dists.argmin(axis=1))


def _compute_centroids(
    embeds: np.ndarray,
    class_ids: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    centroids = np.zeros((num_classes, embeds.shape[1]), dtype=embeds.dtype)
    for c in range(num_classes):
        mask = class_ids == c
        if np.any(mask):
            centroids[c] = embeds[mask].mean(axis=0)
    return centroids


def train(
    config: ADAConfig | dict[str, Any],
    models: ADACovidModels,
    dataset: dict[str, Any],
    run_dir: str | Path | None = None,
) -> tuple[dict[str, list[float]], Path | None]:
    """Run Stage 1 adversarial domain adaptation training (DANN + online semi-hard triplet loss).

    Uses a single ``tf.GradientTape`` pass with **true domain labels** (0=source, 1=target)
    and ``GradientReversalLayer`` inside the discriminator head. Triplet loss is computed
    strictly on the labeled source half-batch (never on unlabeled target samples).

    Returns:
        ``(history, best_checkpoint_path)``
    """
    cfg = config if isinstance(config, ADAConfig) else ADAConfig.from_dict(config)
    out_dir = Path(run_dir) if run_dir is not None else Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "training.log"
    best_ckpt_path = out_dir / "best_embedding_model.keras"
    last_ckpt_path = out_dir / "last_embedding_model.keras"

    feature_extractor = models.feature_extractor
    classifier_head = models.classifier_head
    discriminator_head = models.discriminator_head
    embedding_model = models.embedding_model
    discriminator_model = models.discriminator_model
    grl_layer = models.grl_layer

    opt_cls = tf.keras.optimizers.Adam(
        learning_rate=cfg.lr_classifier,
        beta_1=cfg.b1_classifier,
        beta_2=cfg.b2_classifier,
    )
    opt_dis = tf.keras.optimizers.Adam(
        learning_rate=cfg.lr_discriminator,
        beta_1=cfg.b1_discriminator,
        beta_2=cfg.b2_discriminator,
    )
    bce = tf.keras.losses.BinaryCrossentropy(from_logits=False)

    num_classes = int(dataset["num_classes"])
    norm_stats = dataset["norm_stats"]
    tgt_norm_stats = dataset.get("target_norm_stats", norm_stats)

    Xs_train_raw = dataset["source_train_raw"]
    Xt_raw = dataset["target_raw"]
    Xs_train = dataset["source_train_data"]
    ys_train_int = dataset["source_train_int"]
    Xs_val = dataset["source_val_data"]
    ys_val_int = dataset["source_val_int"]
    Xt = dataset["target_data"]
    yt_int = dataset.get("target_int")

    half_bs = cfg.batch_size // 2
    y_domain = tf.constant(
        np.concatenate(
            [
                np.zeros((half_bs, 1), dtype=np.float32),
                np.ones((half_bs, 1), dtype=np.float32),
            ],
            axis=0,
        )
    )

    s_sampler = BatchSampler(
        num_samples=len(Xs_train_raw),
        batch_size=half_bs,
        labels=ys_train_int,
        balanced=cfg.balanced_sampling,
        seed=cfg.seed,
    )
    t_sampler = BatchSampler(
        num_samples=len(Xt_raw),
        batch_size=half_bs,
        labels=None,
        balanced=False,
        seed=cfg.seed + 100,
    )

    vars_cls = feature_extractor.trainable_variables + classifier_head.trainable_variables
    vars_dis = discriminator_head.trainable_variables

    def _step_impl(
        x_adv: tf.Tensor,
        y_src: tf.Tensor,
    ) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
        with tf.GradientTape() as tape:
            feats = feature_extractor(x_adv, training=True)
            embs = classifier_head(feats, training=True)
            dom_preds = discriminator_head(feats, training=True)

            loss_cls = triplet_semihard_loss(
                y_src, embs[:half_bs], margin=cfg.triplet_margin
            )
            loss_dis = bce(y_domain, dom_preds)
            total_loss = cfg.class_loss_weight * loss_cls + cfg.dis_loss_weight * loss_dis

        grads = tape.gradient(total_loss, vars_cls + vars_dis)
        n_cls = len(vars_cls)
        cls_pairs = [(g, v) for g, v in zip(grads[:n_cls], vars_cls, strict=True) if g is not None]
        dis_pairs = [(g, v) for g, v in zip(grads[n_cls:], vars_dis, strict=True) if g is not None]
        if cls_pairs:
            opt_cls.apply_gradients(cls_pairs)
        if dis_pairs:
            opt_dis.apply_gradients(dis_pairs)
        return total_loss, loss_cls, loss_dis

    train_step = tf.function(_step_impl) if cfg.use_jit else _step_impl

    history: dict[str, list[float]] = {
        "iter": [],
        "total_loss": [],
        "triplet_loss": [],
        "domain_loss": [],
        "grl_lambda": [],
        "src_acc": [],
        "src_val_acc": [],
        "tgt_acc": [],
        "src_dom_acc": [],
        "tgt_dom_acc": [],
        "dis_acc": [],
    }

    best_score = -1.0
    last_snapshot_iter = -cfg.snapshot_interval
    saved_best = False
    running_total: list[float] = []
    running_cls: list[float] = []
    running_dis: list[float] = []

    log_path.write_text("", encoding="utf-8")

    for i in range(cfg.num_iterations):
        step_num = i + 1
        progress = i / max(cfg.num_iterations - 1, 1)
        lam = compute_grl_lambda(
            progress=progress,
            max_lambda=cfg.hp_lambda,
            schedule=cfg.grl_schedule,
            gamma=cfg.grl_gamma,
        )
        grl_layer.set_lambda(lam)

        s_idx = s_sampler.next_indices()
        t_idx = t_sampler.next_indices()
        Xsb_raw = Xs_train_raw[s_idx]
        Xtb_raw = Xt_raw[t_idx]
        ysb_int = ys_train_int[s_idx]

        if cfg.augmentation:
            Xsb = norm_stats.apply(augment_batch(Xsb_raw))
            Xtb = tgt_norm_stats.apply(augment_batch(Xtb_raw))
        else:
            Xsb = norm_stats.apply(Xsb_raw)
            Xtb = tgt_norm_stats.apply(Xtb_raw)

        X_adv = tf.convert_to_tensor(np.concatenate([Xsb, Xtb], axis=0), dtype=tf.float32)
        y_src_t = tf.convert_to_tensor(ysb_int, dtype=tf.int32)

        t_loss, c_loss, d_loss = train_step(X_adv, y_src_t)
        running_total.append(float(t_loss.numpy()))
        running_cls.append(float(c_loss.numpy()))
        running_dis.append(float(d_loss.numpy()))

        is_eval_step = (step_num % cfg.test_interval == 0) or (step_num == cfg.num_iterations)
        if is_eval_step:
            ys_train_emb = embedding_model.predict(
                Xs_train, batch_size=cfg.eval_batch_size, verbose=0
            )
            ys_val_emb = embedding_model.predict(
                Xs_val, batch_size=cfg.eval_batch_size, verbose=0
            )
            yt_emb = embedding_model.predict(
                Xt, batch_size=cfg.eval_batch_size, verbose=0
            )

            ys_dom_pred = discriminator_model.predict(
                Xs_train, batch_size=cfg.eval_batch_size, verbose=0
            ).ravel()
            yt_dom_pred = discriminator_model.predict(
                Xt, batch_size=cfg.eval_batch_size, verbose=0
            ).ravel()

            centroids = _compute_centroids(ys_train_emb, ys_train_int, num_classes)
            src_train_acc = float(
                accuracy_score(ys_train_int, _nearest_centroid_predict(ys_train_emb, centroids))
            )
            src_val_acc = float(
                accuracy_score(ys_val_int, _nearest_centroid_predict(ys_val_emb, centroids))
            )
            tgt_acc = (
                float(accuracy_score(yt_int, _nearest_centroid_predict(yt_emb, centroids)))
                if yt_int is not None
                else float("nan")
            )

            src_dom_acc = float(
                accuracy_score(np.zeros(len(ys_dom_pred)), (ys_dom_pred >= 0.5).astype(int))
            )
            tgt_dom_acc = float(
                accuracy_score(np.ones(len(yt_dom_pred)), (yt_dom_pred >= 0.5).astype(int))
            )
            dis_acc = 0.5 * (src_dom_acc + tgt_dom_acc)

            mean_total = float(np.mean(running_total))
            mean_cls = float(np.mean(running_cls))
            mean_dis = float(np.mean(running_dis))
            running_total.clear()
            running_cls.clear()
            running_dis.clear()

            history["iter"].append(float(step_num))
            history["total_loss"].append(mean_total)
            history["triplet_loss"].append(mean_cls)
            history["domain_loss"].append(mean_dis)
            history["grl_lambda"].append(lam)
            history["src_acc"].append(src_train_acc * 100.0)
            history["src_val_acc"].append(src_val_acc * 100.0)
            history["tgt_acc"].append(tgt_acc * 100.0 if not math.isnan(tgt_acc) else float("nan"))
            history["src_dom_acc"].append(src_dom_acc * 100.0)
            history["tgt_dom_acc"].append(tgt_dom_acc * 100.0)
            history["dis_acc"].append(dis_acc * 100.0)

            tgt_str = f"{tgt_acc * 100:.2f}%" if not math.isnan(tgt_acc) else "N/A"
            log_str = (
                f"[Iter {step_num:05d}/{cfg.num_iterations:05d}] "
                f"Loss: {mean_total:.4f} "
                f"(Tri: {mean_cls:.4f}, Dom: {mean_dis:.4f}, λ: {lam:.3f}) | "
                f"Src Tr: {src_train_acc * 100:.2f}% | Src Val: {src_val_acc * 100:.2f}% | "
                f"Tgt: {tgt_str} | Dom Acc: {dis_acc * 100:.2f}%"
            )
            print(log_str)
            with log_path.open("a", encoding="utf-8") as f:
                f.write(log_str + "\n")

            if cfg.checkpoint_metric == "target_acc" and not math.isnan(tgt_acc):
                score = tgt_acc
            else:
                score = src_val_acc

            if (
                cfg.checkpoint_metric != "last"
                and score > best_score
                and (step_num - last_snapshot_iter) >= cfg.snapshot_interval
            ):
                best_score = score
                embedding_model.save(best_ckpt_path)
                last_snapshot_iter = step_num
                saved_best = True
                print(
                    f"  -> Saved best checkpoint ({cfg.checkpoint_metric}={best_score * 100:.2f}%) "
                    f"to {best_ckpt_path}"
                )

    embedding_model.save(last_ckpt_path)
    save_json(history, out_dir / "history.json")

    if cfg.checkpoint_metric == "last" or not saved_best:
        return history, last_ckpt_path
    return history, best_ckpt_path


def stage2_train(
    embedding_model: tf.keras.Model,
    dataset: dict[str, Any],
    config: ADAConfig | dict[str, Any] | None = None,
    seed: int | None = None,
    epochs: int | None = None,
) -> tuple[tf.keras.Model, dict[str, Any]]:
    """Train Stage 2 softmax head with leak-free Stratified K-Fold CV on source train only.

    A brand-new classification head is instantiated on every fold (eliminating cross-fold
    weight leakage), and the held-out source test split and target dataset are never touched.

    Returns:
        ``(final_inference_model, cv_summary)``
    """
    cfg = (
        config
        if isinstance(config, ADAConfig)
        else ADAConfig.from_dict(config or {})
    )
    run_seed = cfg.seed if seed is None else seed
    num_epochs = cfg.stage2_epochs if epochs is None else epochs
    num_classes = int(dataset["num_classes"])
    cfg.num_classes = num_classes

    Xs_train = dataset.get("source_train_data", dataset["source_data"])
    ys_train = dataset.get("source_train_label", dataset["source_label"])
    ys_train_int = ys_train.argmax(axis=1)

    Xs_val = dataset.get("source_val_data")
    ys_val = dataset.get("source_val_label")

    # Adjust n_splits safely for tiny synthetic datasets
    _, counts = np.unique(ys_train_int, return_counts=True)
    n_splits = min(cfg.cv_folds, int(np.min(counts)))
    emb_dim = int(embedding_model.output_shape[-1])

    fold_accuracies: list[float] = []
    best_epochs: list[int] = []

    if n_splits >= 2:
        if cfg.stage2_freeze_backbone:
            # Precompute frozen embeddings once (mathematically identical, much faster)
            Z_train = embedding_model.predict(
                Xs_train, batch_size=cfg.eval_batch_size, verbose=0
            )
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=run_seed)

            for fold, (tr_idx, va_idx) in enumerate(skf.split(Z_train, ys_train_int)):
                head = build_inference_head(
                    embedding_size=emb_dim,
                    num_classes=num_classes,
                    use_bn=cfg.use_inference_bn,
                    seed=run_seed + fold,
                )
                head.compile(
                    optimizer=tf.keras.optimizers.Adam(learning_rate=cfg.stage2_lr),
                    loss="categorical_crossentropy",
                    metrics=["accuracy"],
                )
                hist = head.fit(
                    Z_train[tr_idx],
                    ys_train[tr_idx],
                    validation_data=(Z_train[va_idx], ys_train[va_idx]),
                    epochs=num_epochs,
                    batch_size=min(cfg.stage2_batch_size, len(tr_idx)),
                    verbose=0,
                    callbacks=[
                        tf.keras.callbacks.EarlyStopping(
                            patience=cfg.stage2_patience,
                            restore_best_weights=True,
                            monitor="val_accuracy",
                        )
                    ],
                )
                best_ep = int(np.argmax(hist.history["val_accuracy"])) + 1
                best_acc = float(np.max(hist.history["val_accuracy"]))
                fold_accuracies.append(best_acc)
                best_epochs.append(best_ep)
                print(
                    f"  Fold {fold + 1}/{n_splits}: best val accuracy = "
                    f"{best_acc * 100:.2f}% (epoch {best_ep})"
                )
        else:
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=run_seed)
            for fold, (tr_idx, va_idx) in enumerate(skf.split(Xs_train, ys_train_int)):
                fold_head = build_inference_head(
                    embedding_size=emb_dim,
                    num_classes=num_classes,
                    use_bn=cfg.use_inference_bn,
                    seed=run_seed + fold,
                )
                fold_model = build_inference_model(
                    embedding_model,
                    cfg,
                    inference_head=fold_head,
                    freeze_backbone=False,
                )
                hist = fold_model.fit(
                    Xs_train[tr_idx],
                    ys_train[tr_idx],
                    validation_data=(Xs_train[va_idx], ys_train[va_idx]),
                    epochs=num_epochs,
                    batch_size=min(cfg.stage2_batch_size, len(tr_idx)),
                    verbose=0,
                    callbacks=[
                        tf.keras.callbacks.EarlyStopping(
                            patience=cfg.stage2_patience,
                            restore_best_weights=True,
                            monitor="val_accuracy",
                        )
                    ],
                )
                best_ep = int(np.argmax(hist.history["val_accuracy"])) + 1
                best_acc = float(np.max(hist.history["val_accuracy"]))
                fold_accuracies.append(best_acc)
                best_epochs.append(best_ep)
                print(
                    f"  Fold {fold + 1}/{n_splits}: best val accuracy = "
                    f"{best_acc * 100:.2f}% (epoch {best_ep})"
                )

        mean_acc = float(np.mean(fold_accuracies))
        std_acc = float(np.std(fold_accuracies))
        print(
            f"{n_splits}-Fold CV mean accuracy: {mean_acc * 100:.2f}% "
            f"(+/- {std_acc * 100:.2f}%)"
        )
    else:
        print("Warning: too few samples per class for StratifiedKFold CV; skipping CV folds.")
        mean_acc = float("nan")
        std_acc = float("nan")

    # Fit final fresh inference head on source train
    final_head = build_inference_head(
        embedding_size=emb_dim,
        num_classes=num_classes,
        use_bn=cfg.use_inference_bn,
        seed=run_seed + 999,
    )
    final_head.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=cfg.stage2_lr),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    if cfg.stage2_freeze_backbone:
        Z_train = embedding_model.predict(Xs_train, batch_size=cfg.eval_batch_size, verbose=0)
        if Xs_val is not None and ys_val is not None and len(Xs_val) > 0:
            Z_val = embedding_model.predict(Xs_val, batch_size=cfg.eval_batch_size, verbose=0)
            final_head.fit(
                Z_train,
                ys_train,
                validation_data=(Z_val, ys_val),
                epochs=num_epochs,
                batch_size=min(cfg.stage2_batch_size, len(Z_train)),
                verbose=0,
                callbacks=[
                    tf.keras.callbacks.EarlyStopping(
                        patience=cfg.stage2_patience,
                        restore_best_weights=True,
                        monitor="val_accuracy",
                    )
                ],
            )
        else:
            final_epochs = max(1, int(np.median(best_epochs))) if best_epochs else num_epochs
            final_head.fit(
                Z_train,
                ys_train,
                epochs=final_epochs,
                batch_size=min(cfg.stage2_batch_size, len(Z_train)),
                verbose=0,
            )
        final_model = build_inference_model(
            embedding_model,
            cfg,
            inference_head=final_head,
            freeze_backbone=True,
        )
    else:
        final_model = build_inference_model(
            embedding_model,
            cfg,
            inference_head=final_head,
            freeze_backbone=False,
        )
        fit_kwargs: dict[str, Any] = {
            "epochs": num_epochs,
            "batch_size": min(cfg.stage2_batch_size, len(Xs_train)),
            "verbose": 0,
        }
        if Xs_val is not None and ys_val is not None and len(Xs_val) > 0:
            fit_kwargs["validation_data"] = (Xs_val, ys_val)
            fit_kwargs["callbacks"] = [
                tf.keras.callbacks.EarlyStopping(
                    patience=cfg.stage2_patience,
                    restore_best_weights=True,
                    monitor="val_accuracy",
                )
            ]
        final_model.fit(Xs_train, ys_train, **fit_kwargs)

    cv_summary = {
        "n_splits": n_splits,
        "fold_val_accuracies": fold_accuracies,
        "fold_best_epochs": best_epochs,
        "mean_val_accuracy": mean_acc,
        "std_val_accuracy": std_acc,
        "freeze_backbone": cfg.stage2_freeze_backbone,
    }
    return final_model, cv_summary
