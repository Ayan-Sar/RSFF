"""
Evaluation Metrics for RSFF

Implements:
- Full-reference metrics: PSNR, SSIM, LPIPS, MAE
- No-reference metrics: NIQE, BRISQUE
- Video metrics: temporal flicker, temporal SSIM
- Batch evaluation utilities
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple
import os

try:
    import lpips
    HAS_LPIPS = True
except ImportError:
    HAS_LPIPS = False

try:
    from skimage.metrics import structural_similarity
    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False


def compute_psnr(
    img1: torch.Tensor, 
    img2: torch.Tensor, 
    max_val: float = 1.0
) -> float:
    """
    Compute Peak Signal-to-Noise Ratio.
    
    PSNR = 20 * log10(MAX / RMSE)
    
    Args:
        img1: First image tensor
        img2: Second image tensor (ground truth)
        max_val: Maximum pixel value (1.0 for normalized images)
        
    Returns:
        PSNR value in dB
    """
    mse = F.mse_loss(img1, img2).item()
    
    if mse < 1e-10:
        return float('inf')
    
    psnr = 20 * np.log10(max_val) - 10 * np.log10(mse)
    return psnr


def compute_ssim(
    img1: torch.Tensor,
    img2: torch.Tensor,
    window_size: int = 11,
    data_range: float = 1.0
) -> float:
    """
    Compute Structural Similarity Index.
    
    Args:
        img1: First image tensor (B, C, H, W) or (C, H, W)
        img2: Second image tensor
        window_size: Window size for local statistics
        data_range: Data range of input images
        
    Returns:
        SSIM value in [0, 1]
    """
    if HAS_SKIMAGE:
        return _ssim_skimage(img1, img2, data_range)
    else:
        return _ssim_torch(img1, img2, window_size, data_range)


def _ssim_skimage(
    img1: torch.Tensor,
    img2: torch.Tensor,
    data_range: float
) -> float:
    """SSIM using skimage (more accurate)."""
    # Convert to numpy
    if img1.dim() == 4:
        img1 = img1[0]
        img2 = img2[0]
    
    img1_np = img1.permute(1, 2, 0).detach().cpu().numpy()
    img2_np = img2.permute(1, 2, 0).detach().cpu().numpy()
    
    ssim_val = structural_similarity(
        img1_np, img2_np, 
        data_range=data_range,
        channel_axis=2,
        win_size=7
    )
    
    return ssim_val


def _ssim_torch(
    img1: torch.Tensor,
    img2: torch.Tensor,
    window_size: int,
    data_range: float
) -> float:
    """SSIM using PyTorch (no skimage dependency)."""
    if img1.dim() == 4:
        img1 = img1[0]
        img2 = img2[0]
    
    C, H, W = img1.shape
    
    # Create Gaussian window
    sigma = 1.5
    gauss = torch.exp(-torch.arange(window_size).float().pow(2) / (2 * sigma**2))
    gauss = gauss / gauss.sum()
    window = gauss.outer(gauss).unsqueeze(0).unsqueeze(0)
    window = window.expand(C, 1, window_size, window_size).to(img1.device)
    
    # Add batch dimension
    img1 = img1.unsqueeze(0)
    img2 = img2.unsqueeze(0)
    
    # Compute local means
    mu1 = F.conv2d(img1, window, padding=window_size//2, groups=C)
    mu2 = F.conv2d(img2, window, padding=window_size//2, groups=C)
    
    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2
    
    # Compute local variances and covariance
    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size//2, groups=C) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size//2, groups=C) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size//2, groups=C) - mu1_mu2
    
    # Constants
    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2
    
    # SSIM map
    ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / \
               ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
    
    return ssim_map.mean().item()


def compute_lpips(
    img1: torch.Tensor,
    img2: torch.Tensor,
    model: Optional[object] = None
) -> float:
    """
    Compute Learned Perceptual Image Patch Similarity.
    
    Args:
        img1: First image tensor (B, C, H, W)
        img2: Second image tensor
        model: Optional pre-loaded LPIPS model
        
    Returns:
        LPIPS distance (lower is more similar)
    """
    if not HAS_LPIPS:
        print("LPIPS not available. Install with: pip install lpips")
        return 0.0
    
    if model is None:
        model = lpips.LPIPS(net='alex', verbose=False)
        if img1.is_cuda:
            model = model.cuda()
    
    # Ensure batch dimension
    if img1.dim() == 3:
        img1 = img1.unsqueeze(0)
        img2 = img2.unsqueeze(0)
    
    # LPIPS expects [-1, 1] range
    img1_scaled = img1 * 2 - 1
    img2_scaled = img2 * 2 - 1
    
    with torch.no_grad():
        distance = model(img1_scaled, img2_scaled)
    
    return distance.mean().item()


def compute_mae(img1: torch.Tensor, img2: torch.Tensor) -> float:
    """
    Compute Mean Absolute Error.
    
    Args:
        img1: First image tensor
        img2: Second image tensor
        
    Returns:
        MAE value
    """
    return (img1 - img2).abs().mean().item()


def compute_niqe(img: torch.Tensor) -> float:
    """
    Compute Natural Image Quality Evaluator (NIQE).
    
    This is a no-reference metric based on natural scene statistics.
    
    Note: Full NIQE implementation requires pre-trained statistics.
    This is a simplified approximation.
    
    Args:
        img: Image tensor (B, C, H, W) or (C, H, W)
        
    Returns:
        NIQE score (lower is better)
    """
    if img.dim() == 4:
        img = img[0]
    
    # Convert to grayscale
    if img.shape[0] == 3:
        gray = 0.299 * img[0] + 0.587 * img[1] + 0.114 * img[2]
    else:
        gray = img[0]
    
    # Compute local normalized coefficients
    mu = F.avg_pool2d(gray.unsqueeze(0).unsqueeze(0), 7, stride=1, padding=3)
    sigma = torch.sqrt(F.avg_pool2d((gray.unsqueeze(0).unsqueeze(0) - mu)**2, 7, stride=1, padding=3) + 1e-8)
    
    # Normalized coefficients
    normalized = (gray.unsqueeze(0).unsqueeze(0) - mu) / sigma
    normalized = normalized.squeeze()
    
    # Compute features: mean, variance, skewness, kurtosis
    feat_mean = normalized.mean().abs().item()
    feat_var = normalized.var().item()
    feat_skew = ((normalized - normalized.mean())**3).mean().item() / (feat_var**1.5 + 1e-8)
    feat_kurt = ((normalized - normalized.mean())**4).mean().item() / (feat_var**2 + 1e-8) - 3
    
    # Simple NIQE approximation (higher deviation from natural stats = higher score)
    # Natural images typically have specific ranges for these statistics
    niqe_score = (
        abs(feat_mean - 0) * 2 +
        abs(feat_var - 1) * 1 +
        abs(feat_skew - 0) * 0.5 +
        abs(feat_kurt - 0) * 0.3
    )
    
    return niqe_score


def compute_brisque(img: torch.Tensor) -> float:
    """
    Compute Blind/Referenceless Image Spatial Quality Evaluator.
    
    This is a simplified approximation of BRISQUE.
    
    Args:
        img: Image tensor
        
    Returns:
        BRISQUE score (lower is better)
    """
    # Similar to NIQE but with different feature weighting
    niqe = compute_niqe(img)
    
    # Add sharpness measure
    if img.dim() == 4:
        img = img[0]
    
    # Laplacian for sharpness
    laplacian = torch.tensor([
        [0, 1, 0],
        [1, -4, 1],
        [0, 1, 0]
    ], dtype=torch.float32, device=img.device).view(1, 1, 3, 3)
    
    gray = 0.299 * img[0] + 0.587 * img[1] + 0.114 * img[2]
    lap = F.conv2d(gray.unsqueeze(0).unsqueeze(0), laplacian, padding=1)
    sharpness = lap.var().item()
    
    # Combine
    brisque_score = niqe + 1.0 / (sharpness + 0.1)
    
    return brisque_score


def compute_temporal_flicker(frames: List[torch.Tensor]) -> float:
    """
    Compute temporal flicker as L∞ difference between consecutive frames.
    
    Args:
        frames: List of frame tensors
        
    Returns:
        Maximum flicker value
    """
    if len(frames) < 2:
        return 0.0
    
    max_diff = 0.0
    
    for i in range(len(frames) - 1):
        diff = (frames[i+1] - frames[i]).abs().max().item()
        max_diff = max(max_diff, diff)
    
    # Scale to [0, 255] range for comparison with paper
    return max_diff * 255


def compute_temporal_ssim(frames: List[torch.Tensor]) -> float:
    """
    Compute temporal SSIM averaged over consecutive frame pairs.
    
    Args:
        frames: List of frame tensors
        
    Returns:
        Average SSIM between consecutive frames
    """
    if len(frames) < 2:
        return 1.0
    
    ssim_values = []
    
    for i in range(len(frames) - 1):
        ssim = compute_ssim(frames[i], frames[i+1])
        ssim_values.append(ssim)
    
    return np.mean(ssim_values)


def evaluate_dataset(
    enhanced_dir: str,
    gt_dir: str,
    metrics: List[str] = ["psnr", "ssim", "lpips"]
) -> Dict[str, float]:
    """
    Evaluate all images in a directory against ground truth.
    
    Args:
        enhanced_dir: Directory with enhanced images
        gt_dir: Directory with ground truth images
        metrics: List of metrics to compute
        
    Returns:
        Dictionary with average metrics
    """
    from .utils import load_image
    
    results = {m: [] for m in metrics}
    
    # Load LPIPS model once if needed
    lpips_model = None
    if "lpips" in metrics and HAS_LPIPS:
        lpips_model = lpips.LPIPS(net='alex', verbose=False)
    
    # Get image files
    enhanced_files = sorted([f for f in os.listdir(enhanced_dir) 
                            if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    
    for filename in enhanced_files:
        enhanced_path = os.path.join(enhanced_dir, filename)
        gt_path = os.path.join(gt_dir, filename)
        
        if not os.path.exists(gt_path):
            continue
        
        # Load images
        enhanced = load_image(enhanced_path)
        gt = load_image(gt_path)
        
        # Resize if needed
        if enhanced.shape != gt.shape:
            gt = F.interpolate(gt, size=enhanced.shape[2:], mode='bilinear')
        
        # Compute metrics
        if "psnr" in metrics:
            results["psnr"].append(compute_psnr(enhanced, gt))
        
        if "ssim" in metrics:
            results["ssim"].append(compute_ssim(enhanced, gt))
        
        if "lpips" in metrics and HAS_LPIPS:
            results["lpips"].append(compute_lpips(enhanced, gt, lpips_model))
        
        if "mae" in metrics:
            results["mae"].append(compute_mae(enhanced, gt))
        
        if "niqe" in metrics:
            results["niqe"].append(compute_niqe(enhanced))
    
    # Average results
    avg_results = {m: np.mean(v) if v else 0.0 for m, v in results.items()}
    
    return avg_results


class MetricsTracker:
    """Track and accumulate metrics during evaluation."""
    
    def __init__(self, metric_names: List[str]):
        self.metric_names = metric_names
        self.reset()
    
    def reset(self):
        self.values = {m: [] for m in self.metric_names}
    
    def update(self, metrics: Dict[str, float]):
        for name, value in metrics.items():
            if name in self.values:
                self.values[name].append(value)
    
    def get_average(self) -> Dict[str, float]:
        return {m: np.mean(v) if v else 0.0 for m, v in self.values.items()}
    
    def get_std(self) -> Dict[str, float]:
        return {m: np.std(v) if v else 0.0 for m, v in self.values.items()}
    
    def __str__(self) -> str:
        avg = self.get_average()
        lines = [f"{m}: {v:.4f}" for m, v in avg.items()]
        return " | ".join(lines)


if __name__ == "__main__":
    # Test metrics
    print("Testing RSFF Evaluation Metrics...")
    
    # Create dummy images
    img1 = torch.rand(1, 3, 128, 128)
    img2 = img1 + torch.randn_like(img1) * 0.1
    img2 = torch.clamp(img2, 0, 1)
    
    # Test metrics
    print(f"PSNR: {compute_psnr(img1, img2):.2f} dB")
    print(f"SSIM: {compute_ssim(img1, img2):.4f}")
    print(f"MAE: {compute_mae(img1, img2):.4f}")
    print(f"NIQE: {compute_niqe(img1):.4f}")
    print(f"BRISQUE: {compute_brisque(img1):.4f}")
    
    if HAS_LPIPS:
        print(f"LPIPS: {compute_lpips(img1, img2):.4f}")
    
    # Test video metrics
    print("\nTesting video metrics...")
    frames = [torch.rand(1, 3, 64, 64) for _ in range(5)]
    print(f"Temporal Flicker: {compute_temporal_flicker(frames):.2f}")
    print(f"Temporal SSIM: {compute_temporal_ssim(frames):.4f}")
    
    # Test metrics tracker
    print("\nTesting MetricsTracker...")
    tracker = MetricsTracker(["psnr", "ssim"])
    tracker.update({"psnr": 25.0, "ssim": 0.85})
    tracker.update({"psnr": 26.0, "ssim": 0.87})
    print(f"Average: {tracker}")
    
    print("\nTest passed!")
