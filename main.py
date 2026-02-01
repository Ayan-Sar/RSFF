"""
RSFF - Retinex-Scattering Frequency Flows
Main Entry Point for Zero-Shot Low-Light Image Enhancement

Usage:
    # Single image enhancement
    python main.py --input low_light.jpg --output enhanced.jpg
    
    # Batch enhancement
    python main.py --input_dir ./low_light/ --output_dir ./enhanced/
    
    # With custom config
    python main.py --input image.jpg --output result.jpg --config custom_config.yaml
"""

import argparse
import os
import time
import yaml
import torch
import torch.nn.functional as F
from tqdm import tqdm
from typing import Optional, Dict, Tuple

# Local imports
from src.decomposition_network import DecompositionNetwork
from src.freq_flow import FrequencyFlow
from src.losses import RSFFLoss
from src.utils import load_image, save_image, bilateral_filter, wiener_filter, estimate_noise_level


class RSFF:
    """
    RSFF: Retinex-Scattering Frequency Flows for Zero-Shot Low-Light Enhancement.
    
    This class implements the complete 3-stage pipeline:
    1. PDE-inspired Retinex Decomposition
    2. Wavelet-Scattering Frequency Flow Enhancement
    3. Reconstruction with Optional Denoising
    """
    
    def __init__(self, config: Optional[Dict] = None, device: str = "auto"):
        """
        Initialize RSFF enhancer.
        
        Args:
            config: Configuration dictionary (loads defaults if None)
            device: Device to use ('cuda', 'cpu', or 'auto')
        """
        # Set device
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        # Load configuration
        self.config = config or self._load_default_config()
        
        # Extract hyperparameters
        self.decomp_config = self.config.get("decomposition", {})
        self.freq_config = self.config.get("frequency_flow", {})
        self.opt_config = self.config.get("optimization", {})
        self.denoise_config = self.config.get("denoising", {})
        
        print(f"RSFF initialized on {self.device}")
    
    def _load_default_config(self) -> Dict:
        """Load default configuration."""
        return {
            "decomposition": {
                "lambda_r": 0.001,
                "lambda_g": 0.01,
                "alpha": 10.0,
            },
            "frequency_flow": {
                "beta_0": 1.0,
                "delta_beta": 0.5,
                "sigma_j": 1.5,
                "gamma": 0.1,
                "delta_t": 0.1,
                "wavelet_levels": 4,
                "wavelet_type": "db4",
            },
            "enhancement": {
                "alpha_freq": 0.5,
                "lambda_smooth": 0.001,
            },
            "optimization": {
                "lr": 0.01,
                "max_iterations": 100,
                "early_stop_threshold": 0.0001,
                "early_stop_patience": 5,
            },
            "denoising": {
                "enabled": True,
                "sigma_spatial": 5.0,
                "sigma_color": 0.1,
            },
        }
    
    def enhance(
        self, 
        image: torch.Tensor,
        iterations: Optional[int] = None,
        verbose: bool = False
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Enhance a low-light image.
        
        Args:
            image: Input image tensor (1, 3, H, W) in [0, 1] range
            iterations: Number of optimization iterations (uses config default if None)
            verbose: Print progress information
            
        Returns:
            enhanced: Enhanced image tensor (1, 3, H, W)
            info: Dictionary with optimization info (losses, timing, etc.)
        """
        image = image.to(self.device)
        iterations = iterations or self.opt_config.get("max_iterations", 100)
        
        # Initialize networks (fresh for each image - zero-shot)
        decomp_net = DecompositionNetwork(
            hidden_channels=self.config.get("model", {}).get("hidden_channels", 32)
        ).to(self.device)
        
        freq_flow = FrequencyFlow(
            wavelet=self.freq_config.get("wavelet_type", "db4"),
            levels=self.freq_config.get("wavelet_levels", 4),
            beta_0=self.freq_config.get("beta_0", 1.0),
            delta_beta=self.freq_config.get("delta_beta", 0.5),
            sigma_j=self.freq_config.get("sigma_j", 1.5),
            gamma=self.freq_config.get("gamma", 0.1),
            delta_t=self.freq_config.get("delta_t", 0.1),
        ).to(self.device)
        
        # Loss function
        loss_fn = RSFFLoss(
            lambda_r=self.decomp_config.get("lambda_r", 0.001),
            lambda_g=self.decomp_config.get("lambda_g", 0.01),
            alpha=self.decomp_config.get("alpha", 10.0),
            alpha_freq=self.config.get("enhancement", {}).get("alpha_freq", 0.5),
            lambda_smooth=self.config.get("enhancement", {}).get("lambda_smooth", 0.001),
        )
        
        # Optimizer
        params = list(decomp_net.parameters()) + list(freq_flow.parameters())
        optimizer = torch.optim.Adam(
            params, 
            lr=self.opt_config.get("lr", 0.01),
            betas=(0.9, 0.999)
        )
        
        # Optimization loop
        start_time = time.time()
        loss_history = []
        best_loss = float('inf')
        patience_counter = 0
        
        iterator = tqdm(range(iterations), desc="Optimizing") if verbose else range(iterations)
        
        for i in iterator:
            optimizer.zero_grad()
            
            # Stage 1: Decompose
            R, I = decomp_net(image)
            
            # Stage 2: Enhance illumination
            I_enhanced = freq_flow(I)
            
            # Compute losses
            losses = loss_fn(image, R, I, I_enhanced)
            total_loss = losses["total"]
            
            # Backprop
            total_loss.backward()
            optimizer.step()
            
            loss_value = total_loss.item()
            loss_history.append(loss_value)
            
            # Early stopping check
            if loss_value < best_loss - self.opt_config.get("early_stop_threshold", 0.0001):
                best_loss = loss_value
                patience_counter = 0
            else:
                patience_counter += 1
            
            if patience_counter >= self.opt_config.get("early_stop_patience", 5):
                if verbose:
                    print(f"Early stopping at iteration {i+1}")
                break
            
            if verbose and i % 20 == 0:
                tqdm.write(f"Iter {i}: loss={loss_value:.6f}")
        
        # Final forward pass
        with torch.no_grad():
            R, I = decomp_net(image)
            I_enhanced = freq_flow(I)
        
        # Stage 3: Reconstruction with optional denoising
        if self.denoise_config.get("enabled", True):
            R_denoised = self._denoise_reflectance(R)
        else:
            R_denoised = R
        
        # Final reconstruction
        enhanced = R_denoised * I_enhanced
        enhanced = torch.clamp(enhanced, 0, 1)
        
        elapsed_time = time.time() - start_time
        
        info = {
            "loss_history": loss_history,
            "final_loss": loss_history[-1] if loss_history else 0,
            "iterations": len(loss_history),
            "time_seconds": elapsed_time,
            "decomposition": {"R": R.detach(), "I": I.detach()},
            "I_enhanced": I_enhanced.detach(),
        }
        
        return enhanced, info
    
    def _denoise_reflectance(self, R: torch.Tensor) -> torch.Tensor:
        """
        Denoise reflectance using bilateral + Wiener filtering.
        
        R_denoised = BilatFilt(R) + Wiener(R - BilatFilt(R))
        """
        # Estimate noise level
        noise_var = estimate_noise_level(R) ** 2
        
        # Bilateral filter
        R_bilateral = bilateral_filter(
            R,
            sigma_spatial=self.denoise_config.get("sigma_spatial", 5.0),
            sigma_color=self.denoise_config.get("sigma_color", 0.1)
        )
        
        # Wiener filter on residual
        residual = R - R_bilateral
        residual_denoised = wiener_filter(residual, noise_var=noise_var)
        
        # Combine
        R_denoised = R_bilateral + residual_denoised
        R_denoised = torch.clamp(R_denoised, 0, 1)
        
        return R_denoised


def enhance_image(
    input_path: str,
    output_path: str,
    config_path: Optional[str] = None,
    iterations: int = 100,
    verbose: bool = True
) -> Dict:
    """
    Enhance a single image file.
    
    Args:
        input_path: Path to input low-light image
        output_path: Path to save enhanced image
        config_path: Optional path to YAML config file
        iterations: Number of optimization iterations
        verbose: Print progress
        
    Returns:
        info: Enhancement information dictionary
    """
    # Load config
    config = None
    if config_path and os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
    
    # Initialize enhancer
    rsff = RSFF(config=config)
    
    # Load image
    print(f"Loading: {input_path}")
    image = load_image(input_path)
    
    # Enhance
    enhanced, info = rsff.enhance(image, iterations=iterations, verbose=verbose)
    
    # Save
    save_image(enhanced, output_path)
    print(f"Saved: {output_path}")
    print(f"Time: {info['time_seconds']:.2f}s, Iterations: {info['iterations']}")
    
    return info


def enhance_directory(
    input_dir: str,
    output_dir: str,
    config_path: Optional[str] = None,
    iterations: int = 100
) -> Dict:
    """
    Enhance all images in a directory.
    
    Args:
        input_dir: Directory with input images
        output_dir: Directory to save enhanced images
        config_path: Optional path to YAML config file
        iterations: Number of optimization iterations
        
    Returns:
        results: Dictionary with per-image results
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Load config
    config = None
    if config_path and os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
    
    # Initialize enhancer
    rsff = RSFF(config=config)
    
    # Get image files
    extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff')
    image_files = [f for f in os.listdir(input_dir) if f.lower().endswith(extensions)]
    
    results = {}
    
    for filename in tqdm(image_files, desc="Enhancing images"):
        input_path = os.path.join(input_dir, filename)
        output_path = os.path.join(output_dir, filename)
        
        try:
            # Load and enhance
            image = load_image(input_path)
            enhanced, info = rsff.enhance(image, iterations=iterations, verbose=False)
            save_image(enhanced, output_path)
            
            results[filename] = {
                "success": True,
                "time": info["time_seconds"],
                "iterations": info["iterations"],
                "final_loss": info["final_loss"],
            }
        except Exception as e:
            results[filename] = {"success": False, "error": str(e)}
            print(f"Error processing {filename}: {e}")
    
    # Summary
    successful = sum(1 for r in results.values() if r.get("success", False))
    print(f"\nProcessed {successful}/{len(image_files)} images successfully")
    
    return results


def main():
    parser = argparse.ArgumentParser(
        description="RSFF: Zero-Shot Low-Light Image Enhancement"
    )
    
    # Input/Output
    parser.add_argument("--input", type=str, help="Input image path")
    parser.add_argument("--output", type=str, help="Output image path")
    parser.add_argument("--input_dir", type=str, help="Input directory for batch processing")
    parser.add_argument("--output_dir", type=str, help="Output directory for batch processing")
    
    # Configuration
    parser.add_argument("--config", type=str, default="config.yaml", help="Config file path")
    parser.add_argument("--iterations", type=int, default=100, help="Optimization iterations")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    
    # Flags
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    parser.add_argument("--no-denoise", action="store_true", help="Disable denoising stage")
    
    args = parser.parse_args()
    
    # Validate arguments
    if args.input and args.input_dir:
        print("Error: Specify either --input or --input_dir, not both")
        return
    
    if not args.input and not args.input_dir:
        print("Error: Must specify --input or --input_dir")
        parser.print_help()
        return
    
    # Load config and apply overrides
    config_path = args.config if os.path.exists(args.config) else None
    
    # Single image mode
    if args.input:
        output = args.output or args.input.replace(".", "_enhanced.")
        enhance_image(
            args.input, 
            output, 
            config_path=config_path,
            iterations=args.iterations,
            verbose=args.verbose
        )
    
    # Batch mode
    elif args.input_dir:
        output_dir = args.output_dir or args.input_dir + "_enhanced"
        enhance_directory(
            args.input_dir,
            output_dir,
            config_path=config_path,
            iterations=args.iterations
        )


if __name__ == "__main__":
    main()
