# ADA-COVID

Modernized TensorFlow 2 / Keras 3 implementation of **ADA-COVID: Adversarial Deep Domain Adaptation-Based Diagnosis of COVID-19 from Lung CT Scans Using Triplet Embeddings**.

> Aria, M., Nourani, E., & Golzari Oskouei, A. (2022). ADA-COVID: Adversarial Deep Domain Adaptation-Based Diagnosis of COVID-19 From Lung CT Scans Using Triplet Embeddings. *Computational Intelligence and Neuroscience*, 2022(1), 2564022.
> https://doi.org/10.1155/2022/2564022

<details><summary>Abstract</summary>Rapid diagnosis of COVID-19 with high reliability is essential in the early stages. To this end, recent research often uses medical imaging combined with machine vision methods to diagnose COVID-19. However, the scarcity of medical images and the inherent differences in existing datasets that arise from different medical imaging tools, methods, and specialists may affect the generalization of machine learning-based methods. Also, most of these methods are trained and tested on the same dataset, reducing the generalizability and causing low reliability of the obtained model in real-world applications. This paper introduces an adversarial deep domain adaptation-based approach for diagnosing COVID-19 from lung CT scan images, termed ADA-COVID. Domain adaptation-based training process receives multiple datasets with different input domains to generate domain-invariant representations for medical images. Also, due to the excessive structural similarity of medical images compared to other image data in machine vision tasks, we use the triplet loss function to generate similar representations for samples of the same class (infected cases). The performance of ADA-COVID is evaluated and compared with other state-of-the-art COVID-19 diagnosis algorithms. The obtained results indicate that ADA-COVID achieves classification improvements of at least 3%, 20%, 20%, and 11% in accuracy, precision, recall, and F1 score, respectively, compared to the best results of competitors, even without directly training on the same data.</details>

## Architecture

![ADA-COVID Approach](https://raw.githubusercontent.com/MehradAria/ADA-COVID/main/Fig%201%20-%20ADACOVID.png)

- **Feature extractor**: Pretrained CNN backbone from a safe registry (default: `ResNet50`, ImageNet weights, `224x224x3` input). Also supports `ResNet101`, `DenseNet121`, `EfficientNetB0`, `MobileNetV2`, `VGG16`, and `TinyCNN` (for fast CPU smoke tests).
- **Classifier head**: `Dense(400)-BN-ReLU-Dropout -> Dense(100)-BN-ReLU-Dropout -> Dense(64) -> L2Normalize`, trained with online semi-hard triplet loss strictly on labeled **source** samples.
- **Discriminator head**: `GradientReversalLayer(hp_lambda) -> Dense(400)-BN-ReLU-Dropout -> Dense(100)-BN-ReLU-Dropout -> Dense(1)-BN-Sigmoid`, trained with binary cross-entropy on true domain labels (`source=0`, `target=1`). By default, `hp_lambda` follows the progressive Ganin & Lempitsky (2015) schedule `2 / (1 + exp(-10 * p)) - 1` (`--grl-schedule dann`).
- **Combined objective**: `lambda_y * TripletLoss(source_only) + lambda_d * DomainBCE(source+target)`, with defaults `lambda_y = 4.0`, `lambda_d = 1.0`.
- **Stage 2 inference phase**: Discriminator removed; a fresh `Dense(num_classes, activation="softmax")` head (optional `--use-inference-bn`) is cross-validated with leak-free 5-fold Stratified CV on source train embeddings, then attached to a non-mutated copy of the best Stage 1 embedding model.

## Project Structure

```text
ADA-COVID/
├── ada_covid/
│   ├── __init__.py          Package exports and version (2.0.0)
│   ├── config.py            Validated ADAConfig dataclass & JSON serialization
│   ├── utils.py             Deterministic seeding, run directories, JSON I/O, env info
│   ├── data.py              Manifest parsing, stratified splits, normalization, 5-op augmentation, PK batching
│   ├── layers.py            Keras 3-serializable GradientReversalLayer & L2Normalize
│   ├── losses.py            Fixed online semi-hard triplet loss & Keras wrapper
│   ├── models.py            Safe backbone registry, decoupled submodels, inference model builder
│   ├── training.py          Single-step GradientTape DANN loop & leak-free Stage 2 CV
│   ├── evaluation.py        Binary (paper Eqs. 5-9), macro/weighted, ROC-AUC metrics & inference
│   ├── visualization.py     Headless-safe 2x2 diagnostic plots & confusion matrix heatmaps
│   └── cli.py               CLI: train, evaluate, predict, prepare-data
├── notebooks/
│   └── ADA_COVID_Train_and_Inference.ipynb   End-to-end training, analysis & inference notebook
├── tests/                   Unit, regression, serialization, and CLI smoke tests
├── main.py                  Backward-compatible entry point delegating to ada_covid.cli
├── pyproject.toml           PEP 621 packaging, dependencies, ruff/mypy/pytest config
├── requirements.txt         Runtime dependency bounds
└── .github/workflows/ci.yml GitHub Actions CI (ruff, mypy, pytest on Python 3.10 & 3.12)
```

## Installation

Requires Python 3.10+ and TensorFlow 2.16+ (Keras 3 compatible).

```bash
pip install -e .
# With Jupyter notebook dependencies:
pip install -e ".[notebook]"
# With development & testing dependencies:
pip install -e ".[dev]"
```

> **Note:** On CPU-only machines you may install `tensorflow-cpu>=2.16` instead of `tensorflow>=2.16`.

## Dataset Preparation

Datasets used in the paper:

- **Source**: [SARS-CoV-2 CT scan dataset](https://www.kaggle.com/datasets/plameneduardo/sarscov2-ctscan-dataset) (2,482 images)
- **Target**: [COVID-19 CT dataset](https://github.com/UCSD-AI4H/COVID-CT) (746 images)
- **Benchmark**: [COVID-19 Lung CT Scans](https://www.kaggle.com/mehradaria/covid19-lung-ct-scans) (8,439 images)

Generate the plain-text manifest files (`<image_path> <label>`, where `1` = COVID-19 positive and `0` = non-COVID-19; paths containing spaces are supported):

```bash
ada-covid prepare-data --root-dir /path/to/sarscov2-ct --output-file Source.txt
ada-covid prepare-data --root-dir /path/to/covid-ct --output-file Target.txt
```

## Usage

### 1. Command-line interface

```bash
# Full Stage 1 + Stage 2 pipeline (same as `python main.py`)
ada-covid train \
  --source-path Source.txt \
  --target-path Target.txt \
  --output-dir outputs \
  --num-iterations 20000

# Optional flags (see `ada-covid train --help` for full list)
ada-covid train \
  --source-path Source.txt \
  --target-path Target.txt \
  --network-name ResNet50 \
  --normalization zscore \
  --grl-schedule dann \
  --checkpoint-metric source_val_acc

# Evaluate a saved model using training normalization statistics
ada-covid evaluate \
  --model outputs/run_<timestamp>/ada_covid_inference_model.keras \
  --norm-stats outputs/run_<timestamp>/norm_stats.json \
  --data-path Target.txt \
  --output-json outputs/run_<timestamp>/target_eval.json

# Predict a single CT scan image
ada-covid predict \
  --model outputs/run_<timestamp>/ada_covid_inference_model.keras \
  --norm-stats outputs/run_<timestamp>/norm_stats.json \
  --image /path/to/ct_scan.png
```

Each training run writes isolated, reproducible artifacts under `outputs/run_<timestamp>/`:
- `config.json`, `environment.json`, `norm_stats.json`
- `best_embedding_model.keras`, `last_embedding_model.keras`, `ada_covid_embedding_model.keras`, `ada_covid_inference_model.keras`
- `history.json`, `metrics.json`, `training.log`
- `ada_covid_training.png`, `confusion_matrix_source_test.png`, `confusion_matrix_target.png`

### 2. Interactive Jupyter Notebook

Open [`notebooks/ADA_COVID_Train_and_Inference.ipynb`](notebooks/ADA_COVID_Train_and_Inference.ipynb) in JupyterLab, VS Code, Kaggle, or Google Colab. It includes:
- Interactive configuration & environment diagnostics
- Synthetic demo fallback (`USE_DEMO_DATA = True`) so every cell runs without external downloads
- EDA, sample CT grid, and 5-op augmentation preview
- Stage 1 adversarial training + 2x2 diagnostic curves + embedding PCA/t-SNE alignment plot
- Stage 2 leak-free Stratified K-Fold CV + held-out source & target evaluation + ROC curves
- Model save/reload (`safe_mode=True`) and single-image inference visualization

## Testing & Code Quality

```bash
ruff check .
mypy ada_covid
pytest
```

## Key Improvements in v2.0

This release fixes several critical bugs found during the audit of the original 2021 and early 2026 implementations:

1. **Fixed double/inverted gradient reversal**: Replaced the conflicting GRL + label-flip + manual `get_weights`/`set_weights` loop with a single-step `tf.GradientTape` pass using true domain labels (`0=source`, `1=target`), proper BatchNorm updates, and the progressive DANN `lambda` schedule by default.
2. **Fixed triplet loss input contract & NaN safety**: `triplet_semihard_loss` now consumes `y_true` integer labels and all embedding dimensions (previously ignored `y_true` and sliced `y_pred[:, :1]`), excludes unlabeled target samples strictly, guards single-class batches, and uses `divide_no_nan`.
3. **Keras 3 / TF 2.16+ compatibility**: Replaced `Lambda` L2-normalization and bound-method `@tf.custom_gradient` with registered, `safe_mode=True` serializable `L2Normalize` and `GradientReversalLayer` layers.
4. **Fixed data augmentation & preprocessing**: Implemented batch-safe 5-op CT augmentation (flip, rotation, brightness, contrast, JPEG quality) in `[0, 1]` space prior to normalization, fixed `(H, W) -> (W, H)` PIL resizing, and added space-safe manifest parsing.
5. **Eliminated data leakage & checkpoint bugs**: Fitted `NormalizationStats` strictly on source train (saved to `norm_stats.json` for inference), fixed `snapshot_interval` tracking so best checkpoints actually save and load, split source `80/20` (train/test) with a validation subset, and reset the Stage 2 classification head freshly on every CV fold.
6. **Paper-aligned metrics & reproducibility**: Reported binary positive-class Precision, Recall (Sensitivity), F1, Specificity, and ROC-AUC (paper Eqs. 5–9) alongside macro/weighted metrics, deterministic seeding, CLI subcommands, unit tests, and CI.

> **Note on paper learning rate:** Paper Section 4 states Adam with learning rate `1e-2`, while both the original 2021 commit and this codebase use `lr_classifier=1e-4` and `lr_discriminator=1e-5` for stable fine-tuning of pretrained ResNet50.

## Citation

Please cite the following Open Access [paper](https://doi.org/10.1155/2022/2564022):

```bibtex
@article{aria2022adacovid,
  title   = {ADA-COVID: Adversarial Deep Domain Adaptation-Based Diagnosis of COVID-19 from Lung CT Scans Using Triplet Embeddings},
  author  = {Aria, Mehrad and Nourani, Esmaeil and Golzari Oskouei, Amin},
  journal = {Computational Intelligence and Neuroscience},
  volume  = {2022},
  pages   = {2564022},
  year    = {2022},
  doi     = {10.1155/2022/2564022}
}
```

```text
Aria, M., Nourani, E., & Golzari Oskouei, A. (2022). ADA-COVID: Adversarial deep domain adaptation-based diagnosis of COVID-19 from lung CT scans using triplet embeddings. Computational Intelligence and Neuroscience, 2022, 2564022. https://doi.org/10.1155/2022/2564022
```
