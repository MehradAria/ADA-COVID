"""Command-line interface for ADA-COVID: train, evaluate, predict, and prepare-data."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import tensorflow as tf

from .config import (
    SEED,
    VALID_CHECKPOINT_METRICS,
    VALID_GRL_SCHEDULES,
    VALID_NORMALIZATION_MODES,
    VALID_TARGET_NORMALIZATION_MODES,
    ADAConfig,
)
from .data import (
    NormalizationStats,
    create_dataset_txt,
    load_and_preprocess_datasets,
    load_image_records,
    load_images_from_records,
    one_hot_encoding,
)
from .evaluation import evaluate_model, predict_single_image
from .models import build_all_models
from .training import stage2_train, train
from .utils import create_run_dir, print_environment_info, save_json, set_seed
from .visualization import plot_confusion_matrix, plot_training_history


def _run_train(args: argparse.Namespace) -> Path:
    if args.config:
        cfg = ADAConfig.load_json(args.config)
    else:
        cfg = ADAConfig()

    # Apply explicit CLI overrides
    override_map = {
        "source_path": args.source_path,
        "target_path": args.target_path,
        "output_dir": args.output_dir,
        "run_name": args.run_name,
        "network_name": args.network_name,
        "pretrained_weights": args.weights,
        "embedding_size": args.embedding_size,
        "batch_size": args.batch_size,
        "num_iterations": args.num_iterations,
        "test_interval": args.test_interval,
        "snapshot_interval": args.snapshot_interval,
        "lr_classifier": args.lr_classifier,
        "lr_discriminator": args.lr_discriminator,
        "class_loss_weight": args.class_loss_weight,
        "dis_loss_weight": args.dis_loss_weight,
        "triplet_margin": args.triplet_margin,
        "grl_schedule": args.grl_schedule,
        "hp_lambda": args.hp_lambda,
        "grl_gamma": args.grl_gamma,
        "normalization": args.normalization,
        "target_normalization": args.target_normalization,
        "checkpoint_metric": args.checkpoint_metric,
        "test_size": args.test_size,
        "val_fraction": args.val_fraction,
        "cv_folds": args.cv_folds,
        "stage2_epochs": args.stage2_epochs,
        "stage2_batch_size": args.stage2_batch_size,
        "stage2_patience": args.stage2_patience,
        "seed": args.seed,
    }
    for key, val in override_map.items():
        if val is not None:
            setattr(cfg, key, val)

    if args.inp_size is not None:
        cfg.inp_dims = (int(args.inp_size), int(args.inp_size), 3)
    if args.no_augmentation:
        cfg.augmentation = False
    if args.no_balanced_sampling:
        cfg.balanced_sampling = False
    if args.use_inference_bn:
        cfg.use_inference_bn = True
    if args.no_jit:
        cfg.use_jit = False

    # Re-validate after overrides
    cfg = ADAConfig.from_dict(cfg.to_dict())

    set_seed(cfg.seed, deterministic=cfg.deterministic)
    env_info = print_environment_info()

    run_dir = create_run_dir(cfg.output_dir, run_name=cfg.run_name)
    print(f"Run artifacts directory: {run_dir}")

    print("\nLoading and preprocessing datasets (zero-leakage split)...")
    dataset = load_and_preprocess_datasets(cfg)
    cfg.num_classes = int(dataset["num_classes"])
    print(
        f"Source split -> train: {len(dataset['source_train_data'])}, "
        f"val: {len(dataset['source_val_data'])}, "
        f"test: {len(dataset['source_test_data'])}"
    )
    print(f"Target samples: {len(dataset['target_data'])} | Num classes: {cfg.num_classes}")

    cfg.save_json(run_dir / "config.json")
    save_json(env_info, run_dir / "environment.json")
    dataset["norm_stats"].save_json(run_dir / "norm_stats.json")

    print("\nBuilding models (Stage 1: triplet embedding + adversarial domain adaptation)...")
    models = build_all_models(cfg)
    models.embedding_model.summary(line_length=90)

    print(
        f"\nStarting Stage 1 training: {cfg.num_iterations} iterations "
        f"(GRL schedule={cfg.grl_schedule}, checkpoint={cfg.checkpoint_metric})..."
    )
    history, best_ckpt = train(cfg, models, dataset, run_dir=run_dir)
    plot_training_history(history, output_path=run_dir / "ada_covid_training.png")

    if best_ckpt is not None and best_ckpt.is_file():
        print(f"\nLoading selected Stage 1 checkpoint for Stage 2: {best_ckpt}")
        selected_embedding_model = tf.keras.models.load_model(best_ckpt, safe_mode=True)
    else:
        selected_embedding_model = models.embedding_model

    print("\nTraining Stage 2 softmax head (leak-free Stratified K-Fold CV on source train)...")
    inference_model, cv_summary = stage2_train(
        selected_embedding_model,
        dataset,
        config=cfg,
        seed=cfg.seed,
        epochs=cfg.stage2_epochs,
    )

    metrics_report: dict[str, Any] = {"stage2_cv": cv_summary}

    if len(dataset["source_val_data"]) > 0:
        metrics_report["source_val"] = evaluate_model(
            inference_model,
            dataset["source_val_data"],
            dataset["source_val_label"],
            dataset_name="Source Validation Split",
            batch_size=cfg.eval_batch_size,
        )

    if len(dataset["source_test_data"]) > 0:
        src_test_metrics = evaluate_model(
            inference_model,
            dataset["source_test_data"],
            dataset["source_test_label"],
            dataset_name="Source Held-Out Test Split (20%)",
            batch_size=cfg.eval_batch_size,
        )
        metrics_report["source_test"] = src_test_metrics
        plot_confusion_matrix(
            src_test_metrics["confusion_matrix"],
            output_path=run_dir / "confusion_matrix_source_test.png",
            title="Source Test Confusion Matrix",
        )

    tgt_metrics = evaluate_model(
        inference_model,
        dataset["target_data"],
        dataset["target_label"],
        dataset_name="Target Dataset (Unseen Domain Eval)",
        batch_size=cfg.eval_batch_size,
    )
    metrics_report["target"] = tgt_metrics
    plot_confusion_matrix(
        tgt_metrics["confusion_matrix"],
        output_path=run_dir / "confusion_matrix_target.png",
        title="Target Domain Confusion Matrix",
    )

    emb_out = run_dir / "ada_covid_embedding_model.keras"
    inf_out = run_dir / "ada_covid_inference_model.keras"
    selected_embedding_model.save(emb_out)
    inference_model.save(inf_out)
    save_json(metrics_report, run_dir / "metrics.json")

    print(f"\nArtifacts saved to {run_dir}:")
    print(f"  - {inf_out.name}")
    print(f"  - {emb_out.name}")
    print("  - norm_stats.json, config.json, history.json, metrics.json, plots")
    return run_dir


def _run_evaluate(args: argparse.Namespace) -> dict[str, Any]:
    import numpy as np

    model = tf.keras.models.load_model(args.model, safe_mode=True)
    shape = model.input_shape
    inp_dims: tuple[int, int, int] = (int(shape[1]), int(shape[2]), int(shape[3]))
    norm_stats = NormalizationStats.load_json(args.norm_stats)

    records = load_image_records(args.data_path)
    X_raw, y_raw = load_images_from_records(records, inp_dims=inp_dims, dtype=np.uint8)
    X = norm_stats.apply(X_raw)
    num_classes = int(model.output_shape[-1])
    y_oh, _ = one_hot_encoding(y_raw, num_classes=num_classes)

    metrics = evaluate_model(
        model,
        X,
        y_oh,
        dataset_name=args.name or Path(args.data_path).name,
        batch_size=args.batch_size,
    )
    if args.output_json:
        save_json(metrics, args.output_json)
        print(f"Metrics saved to {args.output_json}")
    return metrics


def _run_predict(args: argparse.Namespace) -> dict[str, Any]:
    model = tf.keras.models.load_model(args.model, safe_mode=True)
    shape = model.input_shape
    inp_dims: tuple[int, int, int] = (int(shape[1]), int(shape[2]), int(shape[3]))
    norm_stats = NormalizationStats.load_json(args.norm_stats) if args.norm_stats else None

    result = predict_single_image(
        model=model,
        image_path=args.image,
        norm_stats=norm_stats,
        inp_dims=inp_dims,
    )
    print(json.dumps(result, indent=2))
    return result


def _run_prepare_data(args: argparse.Namespace) -> int:
    return create_dataset_txt(
        root_dir=args.root_dir,
        output_file=args.output_file,
        covid_subdir=args.covid_subdir,
        noncovid_subdir=args.noncovid_subdir,
        recursive=args.recursive,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ada-covid",
        description="ADA-COVID: Adversarial Deep Domain Adaptation with Triplet Embeddings",
    )
    subparsers = parser.add_subparsers(dest="command")

    # train
    p_train = subparsers.add_parser("train", help="Run Stage 1 + Stage 2 training pipeline")
    p_train.add_argument("--config", type=str, default=None, help="Path to JSON config file")
    p_train.add_argument("--source-path", type=str, default=None, help="Source manifest txt")
    p_train.add_argument("--target-path", type=str, default=None, help="Target manifest txt")
    p_train.add_argument("--output-dir", type=str, default=None, help="Root output directory")
    p_train.add_argument("--run-name", type=str, default=None, help="Optional run folder name")
    p_train.add_argument("--network-name", type=str, default=None, help="Backbone name")
    p_train.add_argument(
        "--weights", type=str, default=None, help="Pretrained weights ('imagenet' or 'none')"
    )
    p_train.add_argument("--inp-size", type=int, default=None, help="Square input resolution")
    p_train.add_argument("--embedding-size", type=int, default=None)
    p_train.add_argument("--batch-size", type=int, default=None)
    p_train.add_argument("--num-iterations", type=int, default=None)
    p_train.add_argument("--test-interval", type=int, default=None)
    p_train.add_argument("--snapshot-interval", type=int, default=None)
    p_train.add_argument("--lr-classifier", type=float, default=None)
    p_train.add_argument("--lr-discriminator", type=float, default=None)
    p_train.add_argument("--class-loss-weight", type=float, default=None)
    p_train.add_argument("--dis-loss-weight", type=float, default=None)
    p_train.add_argument("--triplet-margin", type=float, default=None)
    p_train.add_argument("--grl-schedule", choices=VALID_GRL_SCHEDULES, default=None)
    p_train.add_argument("--hp-lambda", type=float, default=None)
    p_train.add_argument("--grl-gamma", type=float, default=None)
    p_train.add_argument("--normalization", choices=VALID_NORMALIZATION_MODES, default=None)
    p_train.add_argument(
        "--target-normalization", choices=VALID_TARGET_NORMALIZATION_MODES, default=None
    )
    p_train.add_argument(
        "--checkpoint-metric", choices=VALID_CHECKPOINT_METRICS, default=None
    )
    p_train.add_argument("--test-size", type=float, default=None)
    p_train.add_argument("--val-fraction", type=float, default=None)
    p_train.add_argument("--cv-folds", type=int, default=None)
    p_train.add_argument("--stage2-epochs", type=int, default=None)
    p_train.add_argument("--stage2-batch-size", type=int, default=None)
    p_train.add_argument("--stage2-patience", type=int, default=None)
    p_train.add_argument("--seed", type=int, default=None)
    p_train.add_argument("--no-augmentation", action="store_true")
    p_train.add_argument("--no-balanced-sampling", action="store_true")
    p_train.add_argument("--use-inference-bn", action="store_true")
    p_train.add_argument("--no-jit", action="store_true")

    # evaluate
    p_eval = subparsers.add_parser("evaluate", help="Evaluate a saved inference model")
    p_eval.add_argument("--model", required=True, help="Path to saved .keras inference model")
    p_eval.add_argument("--norm-stats", required=True, help="Path to norm_stats.json")
    p_eval.add_argument("--data-path", required=True, help="Manifest txt file to evaluate")
    p_eval.add_argument("--name", default=None, help="Display name for dataset")
    p_eval.add_argument("--batch-size", type=int, default=64)
    p_eval.add_argument("--output-json", default=None, help="Optional path to save metrics JSON")

    # predict
    p_pred = subparsers.add_parser("predict", help="Predict COVID-19 probability for one image")
    p_pred.add_argument("--model", required=True, help="Path to saved .keras inference model")
    p_pred.add_argument("--norm-stats", default=None, help="Path to norm_stats.json")
    p_pred.add_argument("--image", required=True, help="Path to CT scan image")

    # prepare-data
    p_prep = subparsers.add_parser(
        "prepare-data", help="Generate manifest txt from COVID/ and non-COVID/ folders"
    )
    p_prep.add_argument("--root-dir", required=True, help="Dataset root directory")
    p_prep.add_argument("--output-file", required=True, help="Output manifest txt path")
    p_prep.add_argument("--covid-subdir", default="COVID")
    p_prep.add_argument("--noncovid-subdir", default="non-COVID")
    p_prep.add_argument("--recursive", action="store_true")

    # Make SEED visibly referenced for default help consistency
    p_train.set_defaults(seed_default=SEED)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args_list = list(argv) if argv is not None else None
    if args_list is not None and (not args_list or args_list[0].startswith("-")):
        # Allow `main.py` or `ada-covid --source-path ...` without explicit `train`
        args_list = ["train", *args_list]
    elif args_list is None:
        import sys

        raw = sys.argv[1:]
        if not raw or (raw[0].startswith("-") and raw[0] not in ("-h", "--help")):
            args_list = ["train", *raw]

    args = parser.parse_args(args_list)
    if args.command == "train":
        _run_train(args)
    elif args.command == "evaluate":
        _run_evaluate(args)
    elif args.command == "predict":
        _run_predict(args)
    elif args.command == "prepare-data":
        _run_prepare_data(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
