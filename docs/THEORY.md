# Theoretical Foundations of RSFF

## Overview

RSFF (Retinex-Scattering Frequency Flows) is grounded in classical signal processing theory. This document provides the mathematical foundations underlying the method.

---

## 1. Retinex Theory

### 1.1 Basic Model

The Retinex model decomposes an observed image as:

$$\mathbf{S} = \mathbf{R} \odot \mathbf{I}$$

where:
- **S**: Observed image (what the camera captures)
- **R**: Reflectance (intrinsic surface property, illumination-invariant)
- **I**: Illumination (lighting conditions)
- **⊙**: Element-wise multiplication

### 1.2 PDE Formulation

We formulate decomposition as an optimization problem:

$$\min_{\mathbf{R}, \mathbf{I}} \|\mathbf{S} - \mathbf{R} \odot \mathbf{I}\|_2^2 + \lambda_r \text{TV}_{\text{struct}}(\mathbf{I}; \mathbf{R}) + \lambda_g \|\nabla \mathbf{R}\|_1$$

**Structure-Aware Total Variation:**

$$\text{TV}_{\text{struct}}(\mathbf{I}; \mathbf{R}) = \sum_{\mathbf{p}} e^{-\alpha \|\nabla \mathbf{R}(\mathbf{p})\|_2} \|\nabla \mathbf{I}(\mathbf{p})\|_2$$

This relaxes smoothness at edges (high ∇R) while enforcing smoothness in uniform regions.

---

## 2. Wavelet Scattering Transform

### 2.1 Definition

The wavelet scattering transform provides stable, translation-invariant features:

**First-order scattering:**
$$U_1[\lambda] = |\psi_\lambda * \mathbf{I}|$$

**Second-order scattering:**
$$U_2[\lambda, \mu] = |\psi_\mu * |\psi_\lambda * \mathbf{I}||$$

where ψ_λ are oriented wavelet filters at scale λ.

### 2.2 Properties

1. **Translation Invariance**: Invariant to shifts up to scale 2^J
2. **Deformation Stability**: Lipschitz continuous under small deformations
3. **Non-parametric**: No learned weights, mathematically guaranteed

---

## 3. Frequency Flow Equations

### 3.1 Flow Definition

Enhancement is formulated as a PDE-like flow on wavelet coefficients:

$$\frac{\partial \mathbf{W}_j}{\partial t} = \beta_j(t) \cdot \mathbf{W}_j + \gamma_{j,j+1} \cdot (\mathbf{W}_{j+1} - \mathbf{W}_j)$$

**Discretization (single step):**

$$\tilde{\mathbf{W}}_j^{\text{enh}} = (1 + \Delta t \cdot \beta_j) \mathbf{W}_j + \Delta t \cdot \gamma_{j,j+1} (\mathbf{W}_{j+1} - \mathbf{W}_j)$$

### 3.2 Scale-Dependent Amplification

$$\beta_j = \beta_0 + \Delta \beta \cdot \exp\left(-\frac{(j - 2)^2}{2 \sigma_j^2}\right)$$

This ensures:
- **Coarse scales (j=1,2)**: High amplification → brighten global illumination
- **Fine scales (j≥4)**: Low amplification → preserve textures, avoid noise

---

## 4. Theoretical Guarantees

### Theorem 1: Energy Conservation

**Statement:** Let S_j^(k) be second-order scattering coefficients. Then:

$$\sum_j \sum_k \|S_j^{(k)}\|_2^2 \le C_{\text{sc}} \|\mathbf{I}\|_2^2$$

where C_sc ≈ 2 is a constant.

**Implication:** Frequency flow operations respecting Parseval-like identities preserve total energy.

### Theorem 2: SNR Amplification

**Statement:** For illumination corrupted by additive Gaussian noise:

$$\text{SNR}_{\text{out}} \approx \text{SNR}_{\text{in}} + 10 \log_{10}\left(\frac{\beta_0}{\sigma_{\text{noise}}^{2}}\right)$$

**Derivation:**
- Signal power concentrates in low frequencies: ||W_j^signal||² ∝ 2^(-j)
- Noise power is uniform across scales
- Amplifying low frequencies increases signal more than noise

### Theorem 3: Deformation Stability

**Statement:** Scattering coefficients satisfy Lipschitz continuity:

$$\|S(\mathbf{I}_1) - S(\mathbf{I}_2)\|_2 \le L_{\text{sc}} \cdot \delta$$

where L_sc is the Lipschitz constant and δ is the deformation magnitude.

**Implication:** Small variations in illumination structure do not drastically alter enhancement results.

---

## 5. References

1. Land, E. H., McCann, J. J. (1971). "Lightness and Retinex Theory." JOSA.
2. Mallat, S. (2012). "Group Invariant Scattering." Communications on Pure and Applied Mathematics.
3. Bruna, J., Mallat, S. (2013). "Invariant Scattering Convolution Networks." IEEE TPAMI.
