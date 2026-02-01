"""
RSFF - Retinex-Scattering Frequency Flows
Zero-Shot Low-Light Image Enhancement

A novel zero-shot enhancement architecture that couples:
1. PDE-inspired Retinex decomposition
2. Wavelet-scattering frequency flow
3. Per-image optimization with self-supervised priors
"""

from .decomposition_network import DecompositionNetwork
from .freq_flow import FrequencyFlow
from .losses import (
    reconstruction_loss,
    structure_aware_tv,
    gradient_sparsity_loss,
    histogram_matching_loss,
    total_rsff_loss,
)
from .utils import load_image, save_image, bilateral_filter
from .evaluation import compute_psnr, compute_ssim

__version__ = "1.0.0"
__author__ = "RSFF Authors"

__all__ = [
    "DecompositionNetwork",
    "FrequencyFlow",
    "reconstruction_loss",
    "structure_aware_tv",
    "gradient_sparsity_loss",
    "histogram_matching_loss",
    "total_rsff_loss",
    "load_image",
    "save_image",
    "bilateral_filter",
    "compute_psnr",
    "compute_ssim",
]
