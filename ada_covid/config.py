"""Configuration and hyperparameters for ADA-COVID.

Reference:
    Aria, M., Nourani, E., & Golzari Oskouei, A. (2022). ADA-COVID: Adversarial
    Deep Domain Adaptation-Based Diagnosis of COVID-19 from Lung CT Scans Using
    Triplet Embeddings. Computational Intelligence and Neuroscience, 2022,
    Article ID 2564022. https://doi.org/10.1155/2022/2564022

Note on learning rates:
    Paper Section 4 reports Adam with lr=1e-2, whereas the reference code
    (original 2021 commit and subsequent releases) uses lr_classifier=1e-4
    and lr_discriminator=1e-5 for stable fine-tuning of pretrained ResNet50.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

SEED = 27

NormalizationMode = Literal["zscore", "imagenet"]
TargetNormalizationMode = Literal["source_stats", "target_stats"]
GRLSchedule = Literal["dann", "constant"]
CheckpointMetric = Literal["source_val_acc", "target_acc", "last"]

VALID_NORMALIZATION_MODES = ("zscore", "imagenet")
VALID_TARGET_NORMALIZATION_MODES = ("source_stats", "target_stats")
VALID_GRL_SCHEDULES = ("dann", "constant")
VALID_CHECKPOINT_METRICS = ("source_val_acc", "target_acc", "last")


@dataclass
class ADAConfig:
    """Validated hyperparameter and pipeline configuration for ADA-COVID."""

    # Architecture
    network_name: str = "ResNet50"
    pretrained_weights: str | None = "imagenet"
    inp_dims: tuple[int, int, int] = (224, 224, 3)
    embedding_size: int = 64
    num_classes: int = 2
    drop_classifier: float = 0.5
    drop_discriminator: float = 0.5
    use_discriminator_bn: bool = True
    use_inference_bn: bool = False

    # Loss & adversarial adaptation
    triplet_margin: float = 1.0
    class_loss_weight: float = 4.0
    dis_loss_weight: float = 1.0
    hp_lambda: float = 1.0
    grl_schedule: GRLSchedule = "dann"
    grl_gamma: float = 10.0

    # Data & preprocessing
    source_path: str = "Source.txt"
    target_path: str = "Target.txt"
    normalization: NormalizationMode = "zscore"
    target_normalization: TargetNormalizationMode = "source_stats"
    augmentation: bool = True
    balanced_sampling: bool = True
    test_size: float = 0.2
    val_fraction: float = 0.15

    # Stage 1 adversarial training
    batch_size: int = 32
    num_iterations: int = 20000
    test_interval: int = 200
    snapshot_interval: int = 500
    eval_batch_size: int = 64
    lr_classifier: float = 1e-4
    b1_classifier: float = 0.9
    b2_classifier: float = 0.999
    lr_discriminator: float = 1e-5
    b1_discriminator: float = 0.9
    b2_discriminator: float = 0.999
    checkpoint_metric: CheckpointMetric = "source_val_acc"
    use_jit: bool = True

    # Stage 2 classification head fine-tuning / probing
    cv_folds: int = 5
    stage2_epochs: int = 30
    stage2_batch_size: int = 32
    stage2_patience: int = 5
    stage2_lr: float = 1e-4
    stage2_freeze_backbone: bool = True

    # Runtime & reproducibility
    seed: int = SEED
    deterministic: bool = True
    number_of_gpus: int = 1
    output_dir: str = "outputs"
    dataset_name: str = "COVID"
    run_name: str | None = None

    def __post_init__(self) -> None:
        # Coerce list -> tuple when loaded from JSON
        if isinstance(self.inp_dims, list):
            self.inp_dims = (int(self.inp_dims[0]), int(self.inp_dims[1]), int(self.inp_dims[2]))

        if len(self.inp_dims) != 3 or any(d <= 0 for d in self.inp_dims):
            raise ValueError(f"inp_dims must be 3 positive integers, got {self.inp_dims}")
        if self.embedding_size < 2:
            raise ValueError(f"embedding_size must be >= 2, got {self.embedding_size}")
        if self.num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {self.num_classes}")
        if not (0.0 <= self.drop_classifier < 1.0):
            raise ValueError(f"drop_classifier must be in [0, 1), got {self.drop_classifier}")
        if not (0.0 <= self.drop_discriminator < 1.0):
            raise ValueError(f"drop_discriminator must be in [0, 1), got {self.drop_discriminator}")
        if self.triplet_margin <= 0.0:
            raise ValueError(f"triplet_margin must be > 0, got {self.triplet_margin}")
        if self.class_loss_weight < 0.0 or self.dis_loss_weight < 0.0:
            raise ValueError("Loss weights must be non-negative.")
        if self.hp_lambda < 0.0:
            raise ValueError(f"hp_lambda must be >= 0, got {self.hp_lambda}")
        if self.grl_schedule not in VALID_GRL_SCHEDULES:
            raise ValueError(
                f"grl_schedule must be one of {VALID_GRL_SCHEDULES}, got {self.grl_schedule!r}"
            )
        if self.grl_gamma <= 0.0:
            raise ValueError(f"grl_gamma must be > 0, got {self.grl_gamma}")
        if self.normalization not in VALID_NORMALIZATION_MODES:
            raise ValueError(
                f"normalization must be one of {VALID_NORMALIZATION_MODES}, "
                f"got {self.normalization!r}"
            )
        if self.target_normalization not in VALID_TARGET_NORMALIZATION_MODES:
            raise ValueError(
                f"target_normalization must be one of {VALID_TARGET_NORMALIZATION_MODES}, "
                f"got {self.target_normalization!r}"
            )
        if self.checkpoint_metric not in VALID_CHECKPOINT_METRICS:
            raise ValueError(
                f"checkpoint_metric must be one of {VALID_CHECKPOINT_METRICS}, "
                f"got {self.checkpoint_metric!r}"
            )
        if self.batch_size < 4 or self.batch_size % 2 != 0:
            raise ValueError(
                f"batch_size must be an even integer >= 4 (split across source/target), "
                f"got {self.batch_size}"
            )
        if self.num_iterations < 1:
            raise ValueError(f"num_iterations must be >= 1, got {self.num_iterations}")
        if self.test_interval < 1:
            raise ValueError(f"test_interval must be >= 1, got {self.test_interval}")
        if self.snapshot_interval < 1:
            raise ValueError(f"snapshot_interval must be >= 1, got {self.snapshot_interval}")
        if self.eval_batch_size < 1:
            raise ValueError(f"eval_batch_size must be >= 1, got {self.eval_batch_size}")
        if not (0.0 <= self.test_size < 0.5):
            raise ValueError(f"test_size must be in [0, 0.5), got {self.test_size}")
        if not (0.0 < self.val_fraction < 0.5):
            raise ValueError(f"val_fraction must be in (0, 0.5), got {self.val_fraction}")
        if self.cv_folds < 2:
            raise ValueError(f"cv_folds must be >= 2, got {self.cv_folds}")
        if self.stage2_epochs < 1:
            raise ValueError(f"stage2_epochs must be >= 1, got {self.stage2_epochs}")
        if self.stage2_batch_size < 1:
            raise ValueError(f"stage2_batch_size must be >= 1, got {self.stage2_batch_size}")
        if self.lr_classifier <= 0.0 or self.lr_discriminator <= 0.0 or self.stage2_lr <= 0.0:
            raise ValueError("Learning rates must be > 0.")

        if self.pretrained_weights == "none":
            self.pretrained_weights = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a JSON-compatible dictionary."""
        data = asdict(self)
        data["inp_dims"] = list(self.inp_dims)
        return data

    def save_json(self, path: str | Path) -> Path:
        """Write configuration as formatted JSON."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)
        return target

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ADAConfig:
        """Instantiate ADAConfig from a dictionary (ignoring unknown legacy keys gracefully)."""
        valid_fields = set(cls.__dataclass_fields__.keys())
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)

    @classmethod
    def load_json(cls, path: str | Path) -> ADAConfig:
        """Load configuration from a JSON file."""
        with Path(path).open("r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)


def get_default_config() -> dict[str, Any]:
    """Return default configuration as a plain dictionary (backward-compatible helper)."""
    return ADAConfig().to_dict()
