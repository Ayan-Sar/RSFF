# RSFF Tutorial

A step-by-step guide to using RSFF for low-light image enhancement.

---

## Installation

### 1. Create Virtual Environment (Recommended)

```bash
python -m venv rsff_env
rsff_env\Scripts\activate  # Windows
# source rsff_env/bin/activate  # Linux/Mac
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Verify Installation

```bash
python -c "from src.decomposition_network import DecompositionNetwork; print('Success!')"
```

---

## Basic Usage

### Enhance a Single Image

```bash
python main.py --input dark_photo.jpg --output enhanced_photo.jpg
```

### Enhance with Verbose Output

```bash
python main.py --input dark_photo.jpg --output enhanced.jpg --verbose
```

### Batch Processing

```bash
python main.py --input_dir ./low_light_folder/ --output_dir ./enhanced_folder/
```

---

## Python API

### Basic Enhancement

```python
from main import RSFF
from src.utils import load_image, save_image

# Initialize
rsff = RSFF()

# Load image
image = load_image("input.jpg")

# Enhance
enhanced, info = rsff.enhance(image, iterations=100, verbose=True)

# Save
save_image(enhanced, "output.jpg")

# Check results
print(f"Time: {info['time_seconds']:.2f}s")
print(f"Final loss: {info['final_loss']:.6f}")
```

### With Custom Configuration

```python
config = {
    "decomposition": {
        "lambda_r": 0.002,  # More illumination smoothness
        "lambda_g": 0.02,   # More reflectance sparsity
    },
    "frequency_flow": {
        "beta_0": 1.5,      # More amplification
    },
    "optimization": {
        "max_iterations": 150,
    }
}

rsff = RSFF(config=config)
enhanced, info = rsff.enhance(image)
```

### Access Intermediate Results

```python
enhanced, info = rsff.enhance(image)

# Get decomposition components
R = info["decomposition"]["R"]  # Reflectance
I = info["decomposition"]["I"]  # Original illumination
I_enh = info["I_enhanced"]       # Enhanced illumination

# Save components
save_image(R, "reflectance.png")
save_image(I, "illumination.png")
save_image(I_enh, "illumination_enhanced.png")
```

---

## Configuration Options

### config.yaml Parameters

```yaml
# Decomposition (Stage 1)
decomposition:
  lambda_r: 0.001    # Higher = smoother illumination
  lambda_g: 0.01     # Higher = sparser reflectance gradients
  alpha: 10.0        # Edge sensitivity for structure-aware TV

# Frequency Flow (Stage 2)
frequency_flow:
  beta_0: 1.0        # Base amplification (higher = brighter)
  delta_beta: 0.5    # Amplification variation across scales
  wavelet_levels: 4  # Decomposition depth

# Optimization
optimization:
  lr: 0.01           # Learning rate
  max_iterations: 100
  early_stop_threshold: 0.0001
  early_stop_patience: 5

# Denoising (Stage 3)
denoising:
  enabled: true
  sigma_spatial: 5.0   # Bilateral filter spatial sigma
  sigma_color: 0.1     # Bilateral filter color sigma
```

---

## Common Use Cases

### 1. Very Dark Images

For extremely dark images, increase amplification:

```python
config = {
    "frequency_flow": {
        "beta_0": 2.0,
        "delta_beta": 0.8,
    }
}
rsff = RSFF(config=config)
```

### 2. Noisy Images

For noisy images, enable stronger denoising:

```python
config = {
    "denoising": {
        "enabled": True,
        "sigma_spatial": 7.0,
        "sigma_color": 0.15,
    }
}
```

### 3. Preserve More Detail

To preserve fine details at the cost of noise:

```python
config = {
    "frequency_flow": {
        "delta_beta": 0.3,  # Less aggressive on fine scales
    },
    "denoising": {
        "enabled": False,
    }
}
```

---

## Evaluation

### Compare with Ground Truth

```bash
python experiments/evaluate.py \
    --enhanced_dir ./enhanced/ \
    --gt_dir ./ground_truth/
```

### No-Reference Evaluation

```bash
python experiments/evaluate.py \
    --enhanced_dir ./enhanced/ \
    --no-reference
```

---

## Troubleshooting

### Out of Memory

- Reduce image size before processing
- Use CPU mode: `--device cpu`

### Slow Processing

- Use GPU if available
- Reduce iterations: `--iterations 50`

### Over-bright Results

- Reduce `beta_0` in config
- Increase `lambda_r` for smoother illumination

### Artifacts/Halos

- Increase `alpha` in decomposition config
- The structure-aware TV prevents halos at edges
