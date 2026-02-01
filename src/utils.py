"""
Utility Functions for RSFF

Includes:
- Image I/O (loading, saving)
- Filtering (bilateral, Wiener)
- Noise estimation
- Histogram operations
- Gradient computation
"""

import os
import torch
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional, Union
from PIL import Image

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False


def load_image(path: str, size: Optional[Tuple[int, int]] = None) -> torch.Tensor:
    """
    Load image from path and convert to tensor.
    
    Args:
        path: Path to image file
        size: Optional (H, W) to resize to
        
    Returns:
        Image tensor (1, 3, H, W) in [0, 1] range
    """
    # Load with PIL
    img = Image.open(path).convert("RGB")
    
    # Resize if specified
    if size is not None:
        img = img.resize((size[1], size[0]), Image.LANCZOS)
    
    # Convert to tensor
    img_np = np.array(img).astype(np.float32) / 255.0
    img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0)
    
    return img_tensor


def save_image(tensor: torch.Tensor, path: str):
    """
    Save tensor as image.
    
    Args:
        tensor: Image tensor (1, 3, H, W) or (3, H, W) in [0, 1] range
        path: Output path
    """
    # Handle batch dimension
    if tensor.dim() == 4:
        tensor = tensor[0]
    
    # Clamp and convert
    tensor = torch.clamp(tensor, 0, 1)
    img_np = (tensor.permute(1, 2, 0).detach().cpu().numpy() * 255).astype(np.uint8)
    
    # Save
    img = Image.fromarray(img_np)
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    img.save(path)


def bilateral_filter(
    img: torch.Tensor,
    sigma_spatial: float = 5.0,
    sigma_color: float = 0.1,
    kernel_size: int = 9
) -> torch.Tensor:
    """
    Apply bilateral filter to image.
    
    Bilateral filtering smooths regions while preserving edges.
    
    Args:
        img: Input tensor (B, C, H, W)
        sigma_spatial: Spatial smoothing parameter
        sigma_color: Color/intensity smoothing parameter
        kernel_size: Filter kernel size
        
    Returns:
        Filtered image tensor
    """
    if HAS_CV2:
        return _bilateral_cv2(img, sigma_spatial, sigma_color)
    else:
        return _bilateral_torch(img, sigma_spatial, sigma_color, kernel_size)


def _bilateral_cv2(
    img: torch.Tensor,
    sigma_spatial: float,
    sigma_color: float
) -> torch.Tensor:
    """Bilateral filter using OpenCV (faster)."""
    device = img.device
    B, C, H, W = img.shape
    
    output = torch.zeros_like(img)
    
    for b in range(B):
        # Convert to numpy
        img_np = (img[b].permute(1, 2, 0).detach().cpu().numpy() * 255).astype(np.uint8)
        
        # Apply bilateral filter
        filtered = cv2.bilateralFilter(
            img_np, 
            d=int(sigma_spatial * 2) | 1,  # Diameter
            sigmaColor=sigma_color * 255,
            sigmaSpace=sigma_spatial
        )
        
        # Convert back
        output[b] = torch.from_numpy(filtered.astype(np.float32) / 255.0).permute(2, 0, 1)
    
    return output.to(device)


def _bilateral_torch(
    img: torch.Tensor,
    sigma_spatial: float,
    sigma_color: float,
    kernel_size: int
) -> torch.Tensor:
    """Bilateral filter using pure PyTorch (slower but no OpenCV dependency)."""
    B, C, H, W = img.shape
    device = img.device
    
    # Create spatial Gaussian kernel
    x = torch.arange(kernel_size, device=device) - kernel_size // 2
    xx, yy = torch.meshgrid(x, x, indexing='ij')
    spatial_kernel = torch.exp(-(xx**2 + yy**2) / (2 * sigma_spatial**2))
    
    # Pad image
    pad = kernel_size // 2
    img_padded = F.pad(img, (pad, pad, pad, pad), mode='reflect')
    
    output = torch.zeros_like(img)
    
    # For each pixel, compute bilateral filter
    # This is a simplified, slower implementation
    for i in range(kernel_size):
        for j in range(kernel_size):
            # Shifted image
            shifted = img_padded[:, :, i:i+H, j:j+W]
            
            # Color similarity weight
            color_diff = (shifted - img).pow(2).sum(dim=1, keepdim=True)
            color_weight = torch.exp(-color_diff / (2 * sigma_color**2))
            
            # Combined weight
            weight = spatial_kernel[i, j] * color_weight
            
            output += weight * shifted
    
    # Normalize
    output = output / (output.sum(dim=(2, 3), keepdim=True) + 1e-8) * (H * W)
    
    return output


def wiener_filter(
    img: torch.Tensor,
    noise_var: float = 0.01
) -> torch.Tensor:
    """
    Apply Wiener filter for noise reduction.
    
    Args:
        img: Input tensor (B, C, H, W)
        noise_var: Estimated noise variance
        
    Returns:
        Denoised image tensor
    """
    # Local mean
    kernel_size = 5
    padding = kernel_size // 2
    local_mean = F.avg_pool2d(img, kernel_size, stride=1, padding=padding)
    
    # Local variance
    local_var = F.avg_pool2d((img - local_mean)**2, kernel_size, stride=1, padding=padding)
    
    # Wiener filter
    # y = μ + (σ² - n²) / σ² * (x - μ)
    # where σ² is local variance, n² is noise variance
    gain = torch.clamp((local_var - noise_var) / (local_var + 1e-8), 0, 1)
    output = local_mean + gain * (img - local_mean)
    
    return output


def estimate_noise_level(R: torch.Tensor) -> float:
    """
    Estimate noise level from reflectance.
    
    Uses the difference between original and bilateral-filtered version.
    
    Args:
        R: Reflectance tensor (B, C, H, W)
        
    Returns:
        Estimated noise standard deviation
    """
    # Apply bilateral filter
    R_smooth = bilateral_filter(R, sigma_spatial=5.0, sigma_color=0.1)
    
    # Compute residual
    residual = R - R_smooth
    
    # Estimate noise as MAD (Median Absolute Deviation)
    # More robust than standard deviation
    noise_std = (residual.abs().median() * 1.4826).item()
    
    return noise_std


def compute_gradients(img: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute image gradients using Sobel operators.
    
    Args:
        img: Input tensor (B, C, H, W)
        
    Returns:
        grad_x: Horizontal gradient
        grad_y: Vertical gradient
    """
    # Sobel kernels
    sobel_x = torch.tensor([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1]
    ], dtype=torch.float32, device=img.device).view(1, 1, 3, 3)
    
    sobel_y = torch.tensor([
        [-1, -2, -1],
        [0, 0, 0],
        [1, 2, 1]
    ], dtype=torch.float32, device=img.device).view(1, 1, 3, 3)
    
    B, C, H, W = img.shape
    
    # Apply to each channel
    grad_x = torch.zeros_like(img)
    grad_y = torch.zeros_like(img)
    
    for c in range(C):
        channel = img[:, c:c+1, :, :]
        grad_x[:, c:c+1, :, :] = F.conv2d(channel, sobel_x, padding=1)
        grad_y[:, c:c+1, :, :] = F.conv2d(channel, sobel_y, padding=1)
    
    return grad_x, grad_y


def gradient_magnitude(img: torch.Tensor) -> torch.Tensor:
    """
    Compute gradient magnitude.
    
    Args:
        img: Input tensor (B, C, H, W)
        
    Returns:
        Gradient magnitude (B, 1, H, W)
    """
    grad_x, grad_y = compute_gradients(img)
    
    # Magnitude across all channels
    mag = torch.sqrt(grad_x.pow(2).sum(dim=1, keepdim=True) + 
                     grad_y.pow(2).sum(dim=1, keepdim=True) + 1e-8)
    
    return mag


def compute_histogram(img: torch.Tensor, bins: int = 256) -> torch.Tensor:
    """
    Compute image histogram.
    
    Args:
        img: Input tensor, values in [0, 1]
        bins: Number of histogram bins
        
    Returns:
        Histogram tensor (bins,)
    """
    # Flatten and scale
    flat = (img.flatten() * (bins - 1)).long().clamp(0, bins - 1)
    
    # Count
    hist = torch.bincount(flat, minlength=bins).float()
    
    # Normalize
    hist = hist / (hist.sum() + 1e-8)
    
    return hist


def histogram_match(source: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """
    Match histogram of source to reference.
    
    Args:
        source: Source image tensor
        reference: Reference image tensor
        
    Returns:
        Source with matched histogram
    """
    # Compute CDFs
    source_hist = compute_histogram(source)
    reference_hist = compute_histogram(reference)
    
    source_cdf = source_hist.cumsum(0)
    reference_cdf = reference_hist.cumsum(0)
    
    # Build lookup table
    bins = len(source_hist)
    lut = torch.zeros(bins, device=source.device)
    
    for i in range(bins):
        # Find closest match in reference CDF
        diff = torch.abs(reference_cdf - source_cdf[i])
        lut[i] = diff.argmin().float() / (bins - 1)
    
    # Apply lookup
    source_idx = (source * (bins - 1)).long().clamp(0, bins - 1)
    matched = lut[source_idx.flatten()].view_as(source)
    
    return matched


def get_natural_illumination_reference() -> dict:
    """
    Get reference statistics for natural illumination.
    
    Based on typical well-lit natural images.
    
    Returns:
        Dictionary with mean, std for natural illumination
    """
    return {
        "mean": 0.5,
        "std": 0.2,
        "min": 0.1,
        "max": 0.9,
    }


def adjust_gamma(img: torch.Tensor, gamma: float = 1.0) -> torch.Tensor:
    """
    Apply gamma correction to image.
    
    Args:
        img: Input tensor in [0, 1]
        gamma: Gamma value (>1 darkens, <1 brightens)
        
    Returns:
        Gamma-corrected image
    """
    return img.pow(1.0 / gamma)


def normalize_image(img: torch.Tensor) -> torch.Tensor:
    """
    Normalize image to [0, 1] range.
    
    Args:
        img: Input tensor
        
    Returns:
        Normalized tensor in [0, 1]
    """
    min_val = img.min()
    max_val = img.max()
    
    if max_val - min_val < 1e-8:
        return torch.zeros_like(img)
    
    return (img - min_val) / (max_val - min_val)


if __name__ == "__main__":
    # Test utilities
    print("Testing RSFF Utilities...")
    
    # Create dummy image
    img = torch.rand(1, 3, 128, 128) * 0.3
    
    # Test bilateral filter
    print("Testing bilateral filter...")
    filtered = bilateral_filter(img)
    print(f"  Input range: [{img.min():.3f}, {img.max():.3f}]")
    print(f"  Output range: [{filtered.min():.3f}, {filtered.max():.3f}]")
    
    # Test Wiener filter
    print("\nTesting Wiener filter...")
    denoised = wiener_filter(img)
    print(f"  Output range: [{denoised.min():.3f}, {denoised.max():.3f}]")
    
    # Test gradient computation
    print("\nTesting gradient computation...")
    grad_x, grad_y = compute_gradients(img)
    mag = gradient_magnitude(img)
    print(f"  Gradient magnitude range: [{mag.min():.3f}, {mag.max():.3f}]")
    
    # Test histogram
    print("\nTesting histogram...")
    hist = compute_histogram(img)
    print(f"  Histogram shape: {hist.shape}, sum: {hist.sum():.3f}")
    
    # Test noise estimation
    print("\nTesting noise estimation...")
    noise = estimate_noise_level(img)
    print(f"  Estimated noise std: {noise:.4f}")
    
    print("\nTest passed!")
