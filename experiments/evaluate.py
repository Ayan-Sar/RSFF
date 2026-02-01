"""
Evaluation Pipeline for RSFF

Evaluates RSFF on benchmark datasets with comprehensive metrics.

Usage:
    python experiments/evaluate.py --enhanced_dir ./enhanced --gt_dir ./ground_truth
    python experiments/evaluate.py --dataset lol --data_dir ./data/LOL_v1
"""

import argparse
import os
import sys
import json
import csv
from typing import Dict, List

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from tqdm import tqdm

from src.utils import load_image
from src.evaluation import (
    compute_psnr,
    compute_ssim,
    compute_lpips,
    compute_mae,
    compute_niqe,
    compute_brisque,
    MetricsTracker
)


def evaluate_paired(
    enhanced_dir: str,
    gt_dir: str,
    output_path: str = None
) -> Dict[str, float]:
    """
    Evaluate enhanced images against ground truth.
    
    Args:
        enhanced_dir: Directory with enhanced images
        gt_dir: Directory with ground truth images
        output_path: Optional path to save results
        
    Returns:
        Average metrics
    """
    print(f"Evaluating: {enhanced_dir}")
    print(f"Ground truth: {gt_dir}")
    
    # Initialize tracker
    tracker = MetricsTracker(["psnr", "ssim", "lpips", "mae", "niqe"])
    
    # Get image files
    extensions = ('.png', '.jpg', '.jpeg', '.bmp')
    enhanced_files = sorted([f for f in os.listdir(enhanced_dir) 
                            if f.lower().endswith(extensions)])
    
    # Try to load LPIPS model
    try:
        import lpips
        lpips_model = lpips.LPIPS(net='alex', verbose=False)
        if torch.cuda.is_available():
            lpips_model = lpips_model.cuda()
        has_lpips = True
    except:
        has_lpips = False
        print("LPIPS not available, skipping")
    
    results_per_image = []
    
    for filename in tqdm(enhanced_files, desc="Evaluating"):
        enhanced_path = os.path.join(enhanced_dir, filename)
        gt_path = os.path.join(gt_dir, filename)
        
        if not os.path.exists(gt_path):
            # Try common naming variations
            base = os.path.splitext(filename)[0]
            for ext in extensions:
                alt_path = os.path.join(gt_dir, base + ext)
                if os.path.exists(alt_path):
                    gt_path = alt_path
                    break
        
        if not os.path.exists(gt_path):
            print(f"Warning: No ground truth for {filename}")
            continue
        
        # Load images
        enhanced = load_image(enhanced_path)
        gt = load_image(gt_path)
        
        # Resize if needed
        if enhanced.shape[2:] != gt.shape[2:]:
            gt = torch.nn.functional.interpolate(gt, size=enhanced.shape[2:], mode='bilinear')
        
        # Compute metrics
        metrics = {
            "psnr": compute_psnr(enhanced, gt),
            "ssim": compute_ssim(enhanced, gt),
            "mae": compute_mae(enhanced, gt),
            "niqe": compute_niqe(enhanced),
        }
        
        if has_lpips:
            if torch.cuda.is_available():
                enhanced = enhanced.cuda()
                gt = gt.cuda()
            metrics["lpips"] = compute_lpips(enhanced, gt, lpips_model)
        
        tracker.update(metrics)
        results_per_image.append({"filename": filename, **metrics})
    
    # Get averages
    avg_results = tracker.get_average()
    std_results = tracker.get_std()
    
    # Print results
    print("\n" + "=" * 50)
    print("EVALUATION RESULTS")
    print("=" * 50)
    for metric, value in avg_results.items():
        std = std_results.get(metric, 0)
        print(f"{metric.upper():>8}: {value:.4f} ± {std:.4f}")
    print("=" * 50)
    
    # Save results
    if output_path:
        results = {
            "average": avg_results,
            "std": std_results,
            "per_image": results_per_image,
            "num_images": len(results_per_image),
        }
        
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {output_path}")
    
    return avg_results


def evaluate_no_reference(
    enhanced_dir: str,
    output_path: str = None
) -> Dict[str, float]:
    """
    Evaluate enhanced images using no-reference metrics only.
    
    Args:
        enhanced_dir: Directory with enhanced images
        output_path: Optional path to save results
        
    Returns:
        Average metrics
    """
    print(f"Evaluating (no-reference): {enhanced_dir}")
    
    tracker = MetricsTracker(["niqe", "brisque", "brightness", "contrast"])
    
    extensions = ('.png', '.jpg', '.jpeg', '.bmp')
    image_files = sorted([f for f in os.listdir(enhanced_dir) 
                         if f.lower().endswith(extensions)])
    
    results_per_image = []
    
    for filename in tqdm(image_files, desc="Evaluating"):
        image_path = os.path.join(enhanced_dir, filename)
        image = load_image(image_path)
        
        metrics = {
            "niqe": compute_niqe(image),
            "brisque": compute_brisque(image),
            "brightness": image.mean().item(),
            "contrast": image.std().item(),
        }
        
        tracker.update(metrics)
        results_per_image.append({"filename": filename, **metrics})
    
    avg_results = tracker.get_average()
    
    print("\n" + "=" * 50)
    print("NO-REFERENCE EVALUATION RESULTS")
    print("=" * 50)
    for metric, value in avg_results.items():
        print(f"{metric.upper():>12}: {value:.4f}")
    print("=" * 50)
    
    if output_path:
        results = {
            "average": avg_results,
            "per_image": results_per_image,
            "num_images": len(results_per_image),
        }
        
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {output_path}")
    
    return avg_results


def main():
    parser = argparse.ArgumentParser(description="RSFF Evaluation Pipeline")
    
    # Dataset specification
    parser.add_argument("--enhanced_dir", type=str, help="Enhanced images directory")
    parser.add_argument("--gt_dir", type=str, help="Ground truth directory")
    parser.add_argument("--output", type=str, default="./results/metrics.json", help="Output path")
    
    # Mode
    parser.add_argument("--no-reference", action="store_true", 
                       help="Use no-reference metrics only")
    
    args = parser.parse_args()
    
    if not args.enhanced_dir:
        print("Error: --enhanced_dir is required")
        parser.print_help()
        return
    
    if args.no_reference or not args.gt_dir:
        evaluate_no_reference(args.enhanced_dir, args.output)
    else:
        evaluate_paired(args.enhanced_dir, args.gt_dir, args.output)


if __name__ == "__main__":
    main()
