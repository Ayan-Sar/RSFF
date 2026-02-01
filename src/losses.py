"""
Custom Loss Functions for RSFF

Implements all loss functions for zero-shot per-image optimization:
1. Decomposition losses: reconstruction, structure-aware TV, gradient sparsity
2. Frequency enhancement losses: histogram matching, smoothness
3. Combined RSFF loss
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional


def reconstruction_loss(S: torch.Tensor, R: torch.Tensor, I: torch.Tensor) -> torch.Tensor:
    """
    Reconstruction loss: ||S - R ⊙ I||²
    
    Ensures the decomposition can reconstruct the original image.
    
    Args:
        S: Original low-light image (B, C, H, W)
        R: Reflectance (B, C, H, W)
        I: Illumination (B, C, H, W)
        
    Returns:
        loss: Mean squared reconstruction error
    """
    reconstructed = R * I
    loss = F.mse_loss(reconstructed, S)
    return loss


def structure_aware_tv(
    I: torch.Tensor, 
    R: torch.Tensor, 
    alpha: float = 10.0
) -> torch.Tensor:
    """
    Structure-aware Total Variation on illumination.
    
    TV_struct(I; R) = Σ_p exp(-α||∇R(p)||) ||∇I(p)||
    
    At high-gradient regions (edges in reflectance), TV is relaxed.
    In smooth regions, TV enforces spatial smoothness.
    
    Args:
        I: Illumination map (B, C, H, W)
        R: Reflectance map (B, C, H, W)
        alpha: Edge sensitivity parameter
        
    Returns:
        loss: Structure-aware TV loss
    """
    # Compute gradients
    grad_I_x = I[:, :, :, :-1] - I[:, :, :, 1:]
    grad_I_y = I[:, :, :-1, :] - I[:, :, 1:, :]
    
    grad_R_x = R[:, :, :, :-1] - R[:, :, :, 1:]
    grad_R_y = R[:, :, :-1, :] - R[:, :, 1:, :]
    
    # Gradient magnitudes
    grad_R_mag_x = torch.sqrt(grad_R_x.pow(2).sum(dim=1, keepdim=True) + 1e-8)
    grad_R_mag_y = torch.sqrt(grad_R_y.pow(2).sum(dim=1, keepdim=True) + 1e-8)
    
    # Structure-aware weights
    weight_x = torch.exp(-alpha * grad_R_mag_x)
    weight_y = torch.exp(-alpha * grad_R_mag_y)
    
    # Weighted TV
    tv_x = (weight_x * torch.abs(grad_I_x)).mean()
    tv_y = (weight_y * torch.abs(grad_I_y)).mean()
    
    return tv_x + tv_y


def gradient_sparsity_loss(R: torch.Tensor) -> torch.Tensor:
    """
    L1 gradient sparsity prior on reflectance: ||∇R||₁
    
    Natural images have sparse gradients, which helps regularize
    the reflectance estimate.
    
    Args:
        R: Reflectance map (B, C, H, W)
        
    Returns:
        loss: L1 gradient norm
    """
    grad_x = torch.abs(R[:, :, :, :-1] - R[:, :, :, 1:])
    grad_y = torch.abs(R[:, :, :-1, :] - R[:, :, 1:, :])
    
    return grad_x.mean() + grad_y.mean()


def histogram_matching_loss(
    I_enhanced: torch.Tensor,
    reference_mean: float = 0.5,
    reference_std: float = 0.2
) -> torch.Tensor:
    """
    Histogram matching loss to natural illumination distribution.
    
    Encourages enhanced illumination to have realistic brightness
    distribution matching typical well-lit images.
    
    Args:
        I_enhanced: Enhanced illumination (B, C, H, W)
        reference_mean: Target mean brightness (default: 0.5)
        reference_std: Target standard deviation (default: 0.2)
        
    Returns:
        loss: Distance from target distribution
    """
    # Current statistics
    current_mean = I_enhanced.mean()
    current_std = I_enhanced.std()
    
    # Match mean and variance to reference
    mean_loss = (current_mean - reference_mean) ** 2
    std_loss = (current_std - reference_std) ** 2
    
    return mean_loss + std_loss


def frequency_smoothness_loss(I_enhanced: torch.Tensor) -> torch.Tensor:
    """
    Smoothness loss on enhanced illumination: ||∇Ĩ||²
    
    Prevents overly sharp transitions in illumination.
    
    Args:
        I_enhanced: Enhanced illumination (B, C, H, W)
        
    Returns:
        loss: L2 gradient norm
    """
    grad_x = I_enhanced[:, :, :, :-1] - I_enhanced[:, :, :, 1:]
    grad_y = I_enhanced[:, :, :-1, :] - I_enhanced[:, :, 1:, :]
    
    return (grad_x ** 2).mean() + (grad_y ** 2).mean()


def exposure_loss(I_enhanced: torch.Tensor, target_mean: float = 0.6) -> torch.Tensor:
    """
    Exposure control loss to ensure proper brightness.
    
    Args:
        I_enhanced: Enhanced illumination (B, C, H, W)
        target_mean: Target average brightness
        
    Returns:
        loss: Deviation from target exposure
    """
    # Average brightness per patch
    pool = F.avg_pool2d(I_enhanced, kernel_size=16, stride=16)
    mean_brightness = pool.mean()
    
    return (mean_brightness - target_mean) ** 2


def color_constancy_loss(I_enhanced: torch.Tensor) -> torch.Tensor:
    """
    Color constancy loss to balance RGB channels.
    
    Prevents color shifts during enhancement.
    
    Args:
        I_enhanced: Enhanced illumination (B, C, H, W)
        
    Returns:
        loss: Channel imbalance penalty
    """
    mean_rgb = I_enhanced.mean(dim=(2, 3))  # (B, C)
    
    # Variance across channels should be low
    channel_var = mean_rgb.var(dim=1).mean()
    
    return channel_var


def decomposition_loss_total(
    S: torch.Tensor,
    R: torch.Tensor,
    I: torch.Tensor,
    params: Dict[str, float]
) -> torch.Tensor:
    """
    Total decomposition loss for Stage 1.
    
    L_decomp = ||S - R⊙I||² + λ_r * TV_struct(I; R) + λ_g * ||∇R||₁
    
    Args:
        S: Original image
        R: Reflectance
        I: Illumination
        params: Dictionary with 'lambda_r', 'lambda_g', 'alpha'
        
    Returns:
        Total decomposition loss
    """
    lambda_r = params.get("lambda_r", 0.001)
    lambda_g = params.get("lambda_g", 0.01)
    alpha = params.get("alpha", 10.0)
    
    loss_recon = reconstruction_loss(S, R, I)
    loss_tv = structure_aware_tv(I, R, alpha)
    loss_grad = gradient_sparsity_loss(R)
    
    total = loss_recon + lambda_r * loss_tv + lambda_g * loss_grad
    
    return total


def frequency_loss_total(
    I_enhanced: torch.Tensor,
    I_original: torch.Tensor,
    params: Dict[str, float]
) -> torch.Tensor:
    """
    Total frequency enhancement loss for Stage 2.
    
    L_freq = histogram_loss + λ_smooth * ||∇Ĩ||²
    
    Args:
        I_enhanced: Enhanced illumination
        I_original: Original illumination (for reference)
        params: Dictionary with 'lambda_smooth'
        
    Returns:
        Total frequency loss
    """
    lambda_smooth = params.get("lambda_smooth", 0.001)
    
    loss_hist = histogram_matching_loss(I_enhanced)
    loss_smooth = frequency_smoothness_loss(I_enhanced)
    
    total = loss_hist + lambda_smooth * loss_smooth
    
    return total


def total_rsff_loss(
    S: torch.Tensor,
    R: torch.Tensor,
    I: torch.Tensor,
    I_enhanced: torch.Tensor,
    params: Dict[str, float]
) -> torch.Tensor:
    """
    Total RSFF loss combining decomposition and frequency enhancement.
    
    L_total = L_decomp + α_freq * L_freq
    
    Args:
        S: Original low-light image
        R: Reflectance
        I: Illumination
        I_enhanced: Enhanced illumination
        params: Dictionary with all hyperparameters
        
    Returns:
        Total RSFF loss
    """
    alpha_freq = params.get("alpha_freq", 0.5)
    
    loss_decomp = decomposition_loss_total(S, R, I, params)
    loss_freq = frequency_loss_total(I_enhanced, I, params)
    
    total = loss_decomp + alpha_freq * loss_freq
    
    return total


class RSFFLoss(nn.Module):
    """
    RSFF Loss Module - encapsulates all losses for convenience.
    """
    
    def __init__(
        self,
        lambda_r: float = 0.001,
        lambda_g: float = 0.01,
        alpha: float = 10.0,
        alpha_freq: float = 0.5,
        lambda_smooth: float = 0.001,
    ):
        super().__init__()
        
        self.params = {
            "lambda_r": lambda_r,
            "lambda_g": lambda_g,
            "alpha": alpha,
            "alpha_freq": alpha_freq,
            "lambda_smooth": lambda_smooth,
        }
    
    def forward(
        self,
        S: torch.Tensor,
        R: torch.Tensor,
        I: torch.Tensor,
        I_enhanced: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute all RSFF losses.
        
        Returns dict with individual losses and total.
        """
        loss_recon = reconstruction_loss(S, R, I)
        loss_tv = structure_aware_tv(I, R, self.params["alpha"])
        loss_grad = gradient_sparsity_loss(R)
        loss_hist = histogram_matching_loss(I_enhanced)
        loss_smooth = frequency_smoothness_loss(I_enhanced)
        
        loss_decomp = (
            loss_recon 
            + self.params["lambda_r"] * loss_tv 
            + self.params["lambda_g"] * loss_grad
        )
        loss_freq = loss_hist + self.params["lambda_smooth"] * loss_smooth
        loss_total = loss_decomp + self.params["alpha_freq"] * loss_freq
        
        return {
            "reconstruction": loss_recon,
            "tv": loss_tv,
            "gradient_sparsity": loss_grad,
            "histogram": loss_hist,
            "smoothness": loss_smooth,
            "decomposition_total": loss_decomp,
            "frequency_total": loss_freq,
            "total": loss_total,
        }


if __name__ == "__main__":
    # Test losses
    print("Testing RSFF Losses...")
    
    # Create dummy tensors
    B, C, H, W = 1, 3, 256, 256
    S = torch.rand(B, C, H, W) * 0.3  # Low-light image
    R = torch.rand(B, C, H, W)
    I = torch.rand(B, C, H, W) * 0.5
    I_enhanced = torch.rand(B, C, H, W) * 0.8
    
    # Test individual losses
    print(f"Reconstruction loss: {reconstruction_loss(S, R, I).item():.6f}")
    print(f"Structure-aware TV: {structure_aware_tv(I, R).item():.6f}")
    print(f"Gradient sparsity: {gradient_sparsity_loss(R).item():.6f}")
    print(f"Histogram matching: {histogram_matching_loss(I_enhanced).item():.6f}")
    print(f"Frequency smoothness: {frequency_smoothness_loss(I_enhanced).item():.6f}")
    
    # Test total loss
    params = {
        "lambda_r": 0.001,
        "lambda_g": 0.01,
        "alpha": 10.0,
        "alpha_freq": 0.5,
        "lambda_smooth": 0.001,
    }
    total = total_rsff_loss(S, R, I, I_enhanced, params)
    print(f"\nTotal RSFF loss: {total.item():.6f}")
    
    # Test loss module
    loss_module = RSFFLoss()
    losses = loss_module(S, R, I, I_enhanced)
    print(f"\nLoss module output:")
    for name, value in losses.items():
        print(f"  {name}: {value.item():.6f}")
    
    print("\nTest passed!")
