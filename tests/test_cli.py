"""End-to-end CLI smoke tests (prepare-data, train, evaluate, predict)."""

from __future__ import annotations

import json
from pathlib import Path

from ada_covid.cli import main as cli_main


def test_cli_end_to_end_smoke(
    synthetic_manifests: dict[str, Path], tmp_path: Path, capsys
) -> None:
    out_dir = tmp_path / "cli_out"
    run_name = "smoke"

    cli_main(
        [
            "train",
            "--source-path",
            str(synthetic_manifests["source"]),
            "--target-path",
            str(synthetic_manifests["target"]),
            "--network-name",
            "TinyCNN",
            "--weights",
            "none",
            "--inp-size",
            "32",
            "--embedding-size",
            "16",
            "--batch-size",
            "8",
            "--num-iterations",
            "6",
            "--test-interval",
            "3",
            "--snapshot-interval",
            "1",
            "--cv-folds",
            "2",
            "--stage2-epochs",
            "2",
            "--stage2-batch-size",
            "8",
            "--test-size",
            "0.25",
            "--val-fraction",
            "0.25",
            "--no-augmentation",
            "--no-jit",
            "--output-dir",
            str(out_dir),
            "--run-name",
            run_name,
        ]
    )

    run_dir = out_dir / run_name
    for fname in (
        "config.json",
        "environment.json",
        "norm_stats.json",
        "history.json",
        "metrics.json",
        "training.log",
        "ada_covid_training.png",
        "confusion_matrix_source_test.png",
        "confusion_matrix_target.png",
        "ada_covid_embedding_model.keras",
        "ada_covid_inference_model.keras",
    ):
        assert (run_dir / fname).is_file(), f"Missing artifact: {fname}"

    metrics_out = run_dir / "re_eval.json"
    cli_main(
        [
            "evaluate",
            "--model",
            str(run_dir / "ada_covid_inference_model.keras"),
            "--norm-stats",
            str(run_dir / "norm_stats.json"),
            "--data-path",
            str(synthetic_manifests["target"]),
            "--output-json",
            str(metrics_out),
        ]
    )
    assert metrics_out.is_file()

    capsys.readouterr()
    sample_img = synthetic_manifests["target"].read_text(encoding="utf-8").splitlines()[0].rsplit(
        maxsplit=1
    )[0]
    cli_main(
        [
            "predict",
            "--model",
            str(run_dir / "ada_covid_inference_model.keras"),
            "--norm-stats",
            str(run_dir / "norm_stats.json"),
            "--image",
            sample_img,
        ]
    )
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["used_saved_norm_stats"] is True
    assert "covid_probability" in payload
