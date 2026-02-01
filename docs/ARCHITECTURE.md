# RSFF Architecture Details

Detailed technical specifications of the RSFF architecture.

---

## Overview

RSFF consists of three stages:

```
Input S ──► [Stage 1] ──► [Stage 2] ──► [Stage 3] ──► Output S̃
            Retinex      Frequency     Reconstruct
            Decomp       Flow          & Denoise
```

---

## Stage 1: Decomposition Network

### Architecture

```
Layer        | Input     | Output    | Kernel | Params
-------------|-----------|-----------|--------|--------
Conv1        | (B,3,H,W) | (B,32,H,W)| 1×1    | 128
ReLU         | -         | -         | -      | 0
Conv2        | (B,32,H,W)| (B,32,H,W)| 3×3    | 9,248
ReLU         | -         | -         | -      | 0
Conv3        | (B,32,H,W)| (B,6,H,W) | 3×3    | 1,734
Sigmoid      | -         | -         | -      | 0
Split        | (B,6,H,W) | R(B,3,H,W), I(B,3,H,W)
-------------|-----------|-----------|--------|--------
TOTAL        |           |           |        | ~3,500
```

### Output

- **R (Reflectance)**: 3-channel, range [0, 1]
- **I (Illumination)**: 3-channel, range [0, 1]

### Loss Function

```
L_decomp = ||S - R⊙I||² + λ_r · TV_struct(I;R) + λ_g · ||∇R||₁
```

---

## Stage 2: Frequency Flow

### Wavelet Configuration

| Parameter | Value |
|-----------|-------|
| Wavelet Type | Daubechies-4 (db4) |
| Decomposition Levels | J = 4 |
| Orientations | 8 (0°, 22.5°, ..., 157.5°) |

### Flow Parameters

| Parameter | Symbol | Default | Description |
|-----------|--------|---------|-------------|
| Base amplification | β₀ | 1.0 | Low-frequency boost |
| Delta | Δβ | 0.5 | Scale variation |
| Envelope width | σⱼ | 1.5 | Gaussian envelope |
| Coupling | γ | 0.1 | Inter-scale coupling |
| Time step | Δt | 0.1 | Flow discretization |

### Flow Equation

```
W̃ⱼ = (1 + Δt·βⱼ)·Wⱼ + Δt·γ·(Wⱼ₊₁ - Wⱼ)

βⱼ = β₀ + Δβ · exp(-(j-2)²/(2σⱼ²))
```

### Learnable Parameters

- `beta_0`: 1 scalar
- `delta_beta`: 1 scalar
- `gamma`: 1 scalar
- `noise_threshold`: 1 scalar
- **Total**: ~8-12 scalars

---

## Stage 3: Reconstruction

### Denoising Pipeline

```
R ──► Bilateral Filter ──► R_bilateral
R - R_bilateral ──► Wiener Filter ──► Residual_denoised
R_denoised = R_bilateral + Residual_denoised
```

### Final Output

```
S̃_enhanced = R_denoised ⊙ Ĩ
```

---

## Optimization

### Per-Image Settings

| Parameter | Value |
|-----------|-------|
| Optimizer | Adam |
| Learning Rate | 0.01 |
| Iterations | 100 |
| Batch Size | 1 (per-image) |
| Early Stopping | Loss change < 10⁻⁴ for 5 iterations |

### Total Parameters

| Component | Parameters |
|-----------|------------|
| Decomposition Network | ~3,500 |
| Frequency Flow | ~10 |
| **Total Learnable** | **~3,510** |

---

## Computational Complexity

| Operation | Complexity |
|-----------|------------|
| Decomposition (3 convs) | O(HW · 32 · 9) ≈ 288 HW |
| Wavelet Transform | O(HW log HW) |
| Frequency Flow | O(HW) |
| Bilateral Filter | O(HW) |
| **Total per iteration** | ~O(HW log HW) |
| **Total (100 iterations)** | ~O(100 · HW log HW) |

### Typical Runtime

| Resolution | GPU Time | CPU Time |
|------------|----------|----------|
| 384×256 | 45 ms | 180 ms |
| 600×400 | 150 ms | 580 ms |
| 1280×720 | 520 ms | 2100 ms |

---

## Memory Usage

| Component | Memory |
|-----------|--------|
| Decomposition Network | ~0.5 MB |
| Wavelet Buffers | ~10 MB (for 600×400) |
| Optimizer States | ~2 MB |
| **Total** | **~42 MB** |
