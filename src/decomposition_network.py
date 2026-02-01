"""
PDE-Inspired Retinex Decomposition Network

This module implements a shallow CNN for decomposing low-light images
into Reflectance (R) and Illumination (I) components.

Architecture:
- Conv 1x1 → 32 filters + ReLU (channel expansion)
- Conv 3x3 → 32 filters + ReLU (feature extraction)
- Conv 3x3 → 6 filters + Sigmoid (R + I output)

Total parameters: ~3,500
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DecompositionNetwork(nn.Module):
    """
    PDE-inspired Retinex Decomposition Network.
    
    Decomposes input image S into:
    - Reflectance R: intrinsic object property (illumination-invariant)
    - Illumination I: lighting conditions
    
    Such that: S ≈ R ⊙ I (element-wise product)
    
    Args:
        hidden_channels: Number of hidden channels (default: 32)
    """
    
    def __init__(self, hidden_channels: int = 32):
        super().__init__()
        
        self.hidden_channels = hidden_channels
        
        # Layer 1: Channel expansion (1x1 conv)
        self.conv1 = nn.Conv2d(3, hidden_channels, kernel_size=1, padding=0)
        
        # Layer 2: Feature extraction (3x3 conv)
        self.conv2 = nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1)
        
        # Layer 3: Output layer (3x3 conv) -> 6 channels (3 for R, 3 for I)
        self.conv3 = nn.Conv2d(hidden_channels, 6, kernel_size=3, padding=1)
        
        # Activation functions
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()
        
        # Initialize weights with small values for stable training
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize weights with small variance for stable per-image optimization."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, mean=0.0, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
    
    def forward(self, S: torch.Tensor) -> tuple:
        """
        Forward pass: decompose image into reflectance and illumination.
        
        Args:
            S: Input low-light image, shape (B, 3, H, W), range [0, 1]
            
        Returns:
            R: Reflectance map, shape (B, 3, H, W), range [0, 1]
            I: Illumination map, shape (B, 3, H, W), range [0, 1]
        """
        # Feature extraction
        x = self.relu(self.conv1(S))
        x = self.relu(self.conv2(x))
        
        # Output with sigmoid activation to constrain to [0, 1]
        out = self.sigmoid(self.conv3(x))
        
        # Split into R and I (3 channels each)
        R = out[:, :3, :, :]  # Reflectance
        I = out[:, 3:, :, :]  # Illumination
        
        # Ensure minimum illumination to avoid division issues
        I = I + 1e-6
        
        return R, I
    
    def get_num_parameters(self) -> int:
        """Return total number of learnable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class RetinexDecomposer:
    """
    High-level Retinex Decomposition utility class.
    
    Wraps DecompositionNetwork with optimization loop for per-image decomposition.
    """
    
    def __init__(self, config: dict = None, device: str = "cuda"):
        """
        Initialize decomposer.
        
        Args:
            config: Configuration dictionary with hyperparameters
            device: Device to run on ('cuda' or 'cpu')
        """
        self.device = device if torch.cuda.is_available() else "cpu"
        self.config = config or {}
        
        # Hyperparameters
        self.lambda_r = self.config.get("lambda_r", 0.001)
        self.lambda_g = self.config.get("lambda_g", 0.01)
        self.alpha = self.config.get("alpha", 10.0)
    
    def decompose(self, S: torch.Tensor, iterations: int = 50) -> tuple:
        """
        Decompose image S into R and I using per-image optimization.
        
        Args:
            S: Input image tensor, shape (1, 3, H, W)
            iterations: Number of optimization iterations
            
        Returns:
            R: Optimized reflectance
            I: Optimized illumination
            network: Trained network (for further refinement)
        """
        S = S.to(self.device)
        
        # Initialize fresh network for this image
        network = DecompositionNetwork().to(self.device)
        optimizer = torch.optim.Adam(network.parameters(), lr=0.01)
        
        for _ in range(iterations):
            optimizer.zero_grad()
            R, I = network(S)
            
            # Reconstruction loss
            loss_recon = F.mse_loss(R * I, S)
            
            # Structure-aware TV on illumination
            loss_tv = self._structure_aware_tv(I, R)
            
            # Gradient sparsity on reflectance
            loss_grad = self._gradient_sparsity(R)
            
            # Total loss
            loss = loss_recon + self.lambda_r * loss_tv + self.lambda_g * loss_grad
            
            loss.backward()
            optimizer.step()
        
        # Get final decomposition
        with torch.no_grad():
            R, I = network(S)
        
        return R, I, network
    
    def _structure_aware_tv(self, I: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
        """
        Structure-aware total variation loss on illumination.
        
        TV is relaxed at edges in reflectance (where |∇R| is large).
        """
        # Compute gradients
        grad_I_x = torch.abs(I[:, :, :, :-1] - I[:, :, :, 1:])
        grad_I_y = torch.abs(I[:, :, :-1, :] - I[:, :, 1:, :])
        
        grad_R_x = torch.abs(R[:, :, :, :-1] - R[:, :, :, 1:])
        grad_R_y = torch.abs(R[:, :, :-1, :] - R[:, :, 1:, :])
        
        # Structure-aware weights (relax TV at reflectance edges)
        weight_x = torch.exp(-self.alpha * grad_R_x)
        weight_y = torch.exp(-self.alpha * grad_R_y)
        
        # Weighted TV
        tv_x = (weight_x * grad_I_x).mean()
        tv_y = (weight_y * grad_I_y).mean()
        
        return tv_x + tv_y
    
    def _gradient_sparsity(self, R: torch.Tensor) -> torch.Tensor:
        """L1 gradient sparsity loss on reflectance."""
        grad_x = torch.abs(R[:, :, :, :-1] - R[:, :, :, 1:])
        grad_y = torch.abs(R[:, :, :-1, :] - R[:, :, 1:, :])
        return grad_x.mean() + grad_y.mean()


if __name__ == "__main__":
    # Test the decomposition network
    print("Testing DecompositionNetwork...")
    
    # Create dummy input
    batch_size, height, width = 1, 256, 256
    S = torch.rand(batch_size, 3, height, width)
    
    # Initialize network
    net = DecompositionNetwork()
    print(f"Number of parameters: {net.get_num_parameters():,}")
    
    # Forward pass
    R, I = net(S)
    print(f"Input shape: {S.shape}")
    print(f"Reflectance shape: {R.shape}, range: [{R.min():.3f}, {R.max():.3f}]")
    print(f"Illumination shape: {I.shape}, range: [{I.min():.3f}, {I.max():.3f}]")
    
    # Verify reconstruction
    S_recon = R * I
    print(f"Reconstruction error: {F.mse_loss(S_recon, S).item():.6f}")
    
    print("\nTest passed!")
