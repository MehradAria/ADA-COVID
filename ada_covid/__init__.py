"""ADA-COVID: Adversarial Deep Domain Adaptation for COVID-19 CT Scan Classification.

Reference:
    Aria, M., Nourani, E., & Golzari Oskouei, A. (2022). ADA-COVID: Adversarial
    Deep Domain Adaptation-Based Diagnosis of COVID-19 from Lung CT Scans Using
    Triplet Embeddings. Computational Intelligence and Neuroscience, 2022,
    Article ID 2564022. https://doi.org/10.1155/2022/2564022
"""

from .config import SEED, ADAConfig, get_default_config
from .layers import GradientReversalLayer, L2Normalize
from .losses import TripletSemiHardLoss, triplet_semihard_loss
from .models import ADACovidModels, build_all_models, build_inference_model

__version__ = "2.0.0"

__all__ = [
    "__version__",
    "SEED",
    "ADAConfig",
    "ADACovidModels",
    "GradientReversalLayer",
    "L2Normalize",
    "TripletSemiHardLoss",
    "build_all_models",
    "build_inference_model",
    "get_default_config",
    "triplet_semihard_loss",
]
