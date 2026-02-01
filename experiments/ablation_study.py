"""
Ablation Study for RSFF Components

Tests contribution of each component:
1. Baseline (simple scaling)
2. + Retinex decomposition
3. + Wavelet decomposition
4. + Scattering-based flow
5. + Noise-aware masking (full RSFF)

Usage:
    python experiments/ablation_study.py --image path/to/image.jpg --output_dir ./ablation
"""

import argparse
import os
import sys
import json
import torch
import torch.nn.functional as F

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.decomposition_network import DecompositionNetwork
from src.freq_flow import FrequencyFlow
from src.utils import load_image, save_image
from src.evaluation import compute_psnr, compute_ssim, compute_niqe


def baseline_enhancement(image: torch.Tensor, target_brightness: float = 0.5) -> torch.Tensor:
    """Simple gamma-based enhancement (baseline)."""
    current_brightness = image.mean()
    if current_brightness < 0.01:
        current_brightness = 0.01
    
    # Compute gamma to achieve target brightness
    gamma = torch.log(torch.tensor(target_brightness)) / torch.log(current_brightness)
    gamma = torch.clamp(gamma, 0.5, 3.0)
    
    enhanced = torch.pow(image, 1.0 / gamma)
    return torch.clamp(enhanced, 0, 1)


def retinex_only(image: torch.Tensor, iterations: int = 50) -> torch.Tensor:
    """Retinex decomposition + simple illumination scaling."""
    device = image.device
    
    decomp_net = DecompositionNetwork().to(device)
    optimizer = torch.optim.Adam(decomp_net.parameters(), lr=0.01)
    
    for _ in range(iterations):
        optimizer.zero_grad()
        R, I = decomp_net(image)
        
        loss = F.mse_loss(R * I, image)
        loss += 0.001 * (I[:, :, :, :-1] - I[:, :, :, 1:]).abs().mean()
        
        loss.backward()
        optimizer.step()
    
    with torch.no_grad():
        R, I = decomp_net(image)
    
    # Simple illumination enhancement
    I_enhanced = I * 2.0
    I_enhanced = torch.clamp(I_enhanced, 0, 1)
    
    return torch.clamp(R * I_enhanced, 0, 1)


def retinex_with_wavelet(image: torch.Tensor, iterations: int = 50) -> torch.Tensor:
    """Retinex + wavelet-based enhancement (no scattering)."""
    device = image.device
    
    decomp_net = DecompositionNetwork().to(device)
    freq_flow = FrequencyFlow(beta_0=1.0, delta_beta=0.0).to(device)  # No scattering-based flow
    
    params = list(decomp_net.parameters()) + list(freq_flow.parameters())
    optimizer = torch.optim.Adam(params, lr=0.01)
    
    for _ in range(iterations):
        optimizer.zero_grad()
        R, I = decomp_net(image)
        I_enhanced = freq_flow(I)
        
        loss = F.mse_loss(R * I, image)
        loss.backward()
        optimizer.step()
    
    with torch.no_grad():
        R, I = decomp_net(image)
        I_enhanced = freq_flow(I)
    
    return torch.clamp(R * I_enhanced, 0, 1)


def retinex_with_scattering(image: torch.Tensor, iterations: int = 50) -> torch.Tensor:
    """Retinex + scattering-based frequency flow (no noise masking)."""
    device = image.device
    
    decomp_net = DecompositionNetwork().to(device)
    freq_flow = FrequencyFlow(beta_0=1.0, delta_beta=0.5).to(device)
    
    # Disable noise masking
    freq_flow.noise_threshold = torch.nn.Parameter(torch.tensor(10.0))  # Very high threshold
    
    params = list(decomp_net.parameters()) + list(freq_flow.parameters())
    optimizer = torch.optim.Adam(params, lr=0.01)
    
    for _ in range(iterations):
        optimizer.zero_grad()
        R, I = decomp_net(image)
        I_enhanced = freq_flow(I)
        
        loss = F.mse_loss(R * I, image)
        loss.backward()
        optimizer.step()
    
    with torch.no_grad():
        R, I = decomp_net(image)
        I_enhanced = freq_flow(I)
    
    return torch.clamp(R * I_enhanced, 0, 1)


def full_rsff(image: torch.Tensor, iterations: int = 50) -> torch.Tensor:
    """Full RSFF with all components."""
    device = image.device
    
    decomp_net = DecompositionNetwork().to(device)
    freq_flow = FrequencyFlow().to(device)
    
    params = list(decomp_net.parameters()) + list(freq_flow.parameters())
    optimizer = torch.optim.Adam(params, lr=0.01)
    
    for _ in range(iterations):
        optimizer.zero_grad()
        R, I = decomp_net(image)
        I_enhanced = freq_flow(I)
        
        loss = F.mse_loss(R * I, image)
        loss += 0.001 * (I[:, :, :, :-1] - I[:, :, :, 1:]).abs().mean()
        loss += 0.01 * (R[:, :, :, :-1] - R[:, :, :, 1:]).abs().mean()
        
        loss.backward()
        optimizer.step()
    
    with torch.no_grad():
        R, I = decomp_net(image)
        I_enhanced = freq_flow(I)
    
    return torch.clamp(R * I_enhanced, 0, 1)


def run_ablation(
    image_path: str,
    output_dir: str,
    gt_path: str = None,
    iterations: int = 50
):
    """
    Run ablation study on a single image.
    
    Args:
        image_path: Path to input image
        output_dir: Directory to save results
        gt_path: Optional ground truth path for metrics
        iterations: Optimization iterations
    """
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print(f"Running ablation study on: {image_path}")
    print(f"Device: {device}")
    
    # Load image
    image = load_image(image_path).to(device)
    save_image(image, os.path.join(output_dir, "input.png"))
    
    # Load ground truth if available
    gt = None
    if gt_path and os.path.exists(gt_path):
        gt = load_image(gt_path).to(device)
    
    # Define ablation variants
    variants = [
        ("baseline", baseline_enhancement),
        ("retinex_only", retinex_only),
        ("retinex_wavelet", retinex_with_wavelet),
        ("retinex_scattering", retinex_with_scattering),
        ("full_rsff", full_rsff),
    ]
    
    results = {}
    
    for name, method in variants:
        print(f"\nRunning: {name}")
        
        if name == "baseline":
            enhanced = method(image)
        else:
            enhanced = method(image, iterations)
        
        # Save result
        save_image(enhanced, os.path.join(output_dir, f"{name}.png"))
        
        # Compute metrics
        metrics = {
            "brightness": enhanced.mean().item(),
            "niqe": compute_niqe(enhanced),
        }
        
        if gt is not None:
            metrics["psnr"] = compute_psnr(enhanced, gt)
            metrics["ssim"] = compute_ssim(enhanced, gt)
        
        results[name] = metrics
        
        print(f"  Brightness: {metrics['brightness']:.3f}")
        print(f"  NIQE: {metrics['niqe']:.3f}")
        if gt is not None:
            print(f"  PSNR: {metrics['psnr']:.2f} dB")
            print(f"  SSIM: {metrics['ssim']:.4f}")
    
    # Save results
    with open(os.path.join(output_dir, "ablation_results.json"), 'w') as f:
        json.dump(results, f, indent=2)
    
    # Print summary table
    print("\n" + "=" * 60)
    print("ABLATION STUDY RESULTS")
    print("=" * 60)
    
    headers = ["Component", "Brightness", "NIQE"]
    if gt is not None:
        headers += ["PSNR", "SSIM"]
    
    print(f"{headers[0]:25s} " + " ".join(f"{h:>10s}" for h in headers[1:]))
    print("-" * 60)
    
    for name, metrics in results.items():
        row = [name, f"{metrics['brightness']:.3f}", f"{metrics['niqe']:.3f}"]
        if gt is not None:
            row += [f"{metrics.get('psnr', 0):.2f}", f"{metrics.get('ssim', 0):.4f}"]
        print(f"{row[0]:25s} " + " ".join(f"{v:>10s}" for v in row[1:]))
    
    print("=" * 60)
    print(f"\nResults saved to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="RSFF Ablation Study")
    parser.add_argument("--image", type=str, required=True, help="Input image path")
    parser.add_argument("--output_dir", type=str, default="./results/ablation", help="Output directory")
    parser.add_argument("--gt", type=str, help="Ground truth path (optional)")
    parser.add_argument("--iterations", type=int, default=50, help="Optimization iterations")
    
    args = parser.parse_args()
    
    run_ablation(
        args.image,
        args.output_dir,
        gt_path=args.gt,
        iterations=args.iterations
    )


if __name__ == "__main__":
    main()
