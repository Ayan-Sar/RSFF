"""
Zero-Shot Per-Image Optimization Script

This script implements detailed per-image optimization with:
- Convergence tracking and visualization
- Intermediate output saving
- Detailed loss logging
- Component analysis

Usage:
    python experiments/train_zero_shot.py --image path/to/image.jpg --output_dir ./results
"""

import argparse
import os
import sys
import json
import time
import torch
import yaml

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.decomposition_network import DecompositionNetwork
from src.freq_flow import FrequencyFlow
from src.losses import RSFFLoss
from src.utils import load_image, save_image
from src.evaluation import compute_psnr, compute_ssim


def train_zero_shot(
    image_path: str,
    output_dir: str,
    config_path: str = None,
    iterations: int = 100,
    save_intermediates: bool = True,
    save_interval: int = 20
):
    """
    Perform zero-shot optimization on a single image with detailed logging.
    
    Args:
        image_path: Path to input image
        output_dir: Directory to save outputs
        config_path: Path to config file
        iterations: Number of iterations
        save_intermediates: Save intermediate results
        save_interval: Interval for saving intermediates
    """
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    # Load config
    if config_path and os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
    else:
        config = {}
    
    # Extract parameters
    decomp_cfg = config.get("decomposition", {})
    freq_cfg = config.get("frequency_flow", {})
    opt_cfg = config.get("optimization", {})
    
    # Load image
    print(f"Loading: {image_path}")
    image = load_image(image_path).to(device)
    print(f"Image shape: {image.shape}")
    
    # Save input
    save_image(image, os.path.join(output_dir, "input.png"))
    
    # Initialize networks
    decomp_net = DecompositionNetwork().to(device)
    freq_flow = FrequencyFlow(
        beta_0=freq_cfg.get("beta_0", 1.0),
        delta_beta=freq_cfg.get("delta_beta", 0.5),
    ).to(device)
    
    print(f"Decomposition network params: {decomp_net.get_num_parameters():,}")
    print(f"Frequency flow params: {freq_flow.get_num_parameters()}")
    
    # Loss function
    loss_fn = RSFFLoss(
        lambda_r=decomp_cfg.get("lambda_r", 0.001),
        lambda_g=decomp_cfg.get("lambda_g", 0.01),
    )
    
    # Optimizer
    params = list(decomp_net.parameters()) + list(freq_flow.parameters())
    optimizer = torch.optim.Adam(params, lr=opt_cfg.get("lr", 0.01))
    
    # Training loop
    loss_log = {
        "total": [],
        "reconstruction": [],
        "tv": [],
        "gradient_sparsity": [],
        "histogram": [],
        "smoothness": [],
    }
    
    start_time = time.time()
    
    for i in range(iterations):
        optimizer.zero_grad()
        
        # Forward pass
        R, I = decomp_net(image)
        I_enhanced = freq_flow(I)
        
        # Compute losses
        losses = loss_fn(image, R, I, I_enhanced)
        total_loss = losses["total"]
        
        # Backward
        total_loss.backward()
        optimizer.step()
        
        # Log
        for key in loss_log:
            if key in losses:
                loss_log[key].append(losses[key].item())
        
        # Print progress
        if (i + 1) % 10 == 0:
            print(f"Iter {i+1:3d}/{iterations}: "
                  f"total={losses['total'].item():.6f}, "
                  f"recon={losses['reconstruction'].item():.6f}, "
                  f"tv={losses['tv'].item():.6f}")
        
        # Save intermediates
        if save_intermediates and (i + 1) % save_interval == 0:
            with torch.no_grad():
                R_vis, I_vis = decomp_net(image)
                I_enh_vis = freq_flow(I_vis)
                result = torch.clamp(R_vis * I_enh_vis, 0, 1)
                
                save_image(result, os.path.join(output_dir, f"iter_{i+1:03d}.png"))
                save_image(I_vis, os.path.join(output_dir, f"illum_{i+1:03d}.png"))
                save_image(R_vis, os.path.join(output_dir, f"reflect_{i+1:03d}.png"))
    
    elapsed = time.time() - start_time
    print(f"\nOptimization complete in {elapsed:.2f}s")
    
    # Final output
    with torch.no_grad():
        R, I = decomp_net(image)
        I_enhanced = freq_flow(I)
        enhanced = torch.clamp(R * I_enhanced, 0, 1)
    
    # Save final outputs
    save_image(enhanced, os.path.join(output_dir, "enhanced.png"))
    save_image(R, os.path.join(output_dir, "reflectance.png"))
    save_image(I, os.path.join(output_dir, "illumination.png"))
    save_image(I_enhanced, os.path.join(output_dir, "illumination_enhanced.png"))
    
    # Save loss log
    with open(os.path.join(output_dir, "loss_log.json"), 'w') as f:
        json.dump(loss_log, f, indent=2)
    
    # Summary
    summary = {
        "input_path": image_path,
        "iterations": iterations,
        "time_seconds": elapsed,
        "final_losses": {k: v[-1] for k, v in loss_log.items() if v},
        "input_brightness": image.mean().item(),
        "output_brightness": enhanced.mean().item(),
        "brightness_increase": enhanced.mean().item() / (image.mean().item() + 1e-8),
    }
    
    with open(os.path.join(output_dir, "summary.json"), 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\nResults saved to: {output_dir}")
    print(f"Input brightness: {summary['input_brightness']:.3f}")
    print(f"Output brightness: {summary['output_brightness']:.3f}")
    print(f"Brightness increase: {summary['brightness_increase']:.2f}x")
    
    return enhanced, summary


def main():
    parser = argparse.ArgumentParser(description="Zero-shot per-image optimization")
    parser.add_argument("--image", type=str, required=True, help="Input image path")
    parser.add_argument("--output_dir", type=str, default="./results/zero_shot", help="Output directory")
    parser.add_argument("--config", type=str, default=None, help="Config file")
    parser.add_argument("--iterations", type=int, default=100, help="Iterations")
    parser.add_argument("--no-intermediates", action="store_true", help="Skip intermediate saves")
    
    args = parser.parse_args()
    
    train_zero_shot(
        args.image,
        args.output_dir,
        config_path=args.config,
        iterations=args.iterations,
        save_intermediates=not args.no_intermediates
    )


if __name__ == "__main__":
    main()
