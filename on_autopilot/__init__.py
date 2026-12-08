from .framework import OnAutoPilot

from .models import FrozenLLMEncoder, GroupBasedINR, WeightPredictor
from .cpm import CPMMemoryBank
from .self_tuning import SelfTuningEngine
from .augmentation import DifferentiableAugmentation
from .losses import sliced_wasserstein, TSContrastiveLoss
from .analysis import (
    fft_spectrum_analysis,
    reconstruction_error_analysis,
    drift_detection_accuracy,
    key_generation_ablation,
    latent_tsne_visualization,
    run_all,
)

__all__ = [
    "OnAutoPilot",
    "FrozenLLMEncoder", "GroupBasedINR", "WeightPredictor",
    "CPMMemoryBank",
    "SelfTuningEngine",
    "DifferentiableAugmentation",
    "sliced_wasserstein", "TSContrastiveLoss",
    # Analysis / validation tools
    "fft_spectrum_analysis",
    "reconstruction_error_analysis",
    "drift_detection_accuracy",
    "key_generation_ablation",
    "latent_tsne_visualization",
    "run_all",
]
