# Latent Surface Attribution (LSA)

Reference implementation of **Latent Surface Attribution**, a 2D surface-based feature attribution method inspired by the Nambu-Goto action in string theory. 

Instead of integrating gradients along a 1D path between a baseline and an input (as in Integrated Gradients), LSA computes attributions by integrating the model's gradient norm over a **2D latent surface** centered at the input. This mitigates pointwise noise, eliminates the need for a baseline, and respects the geometry of the latent data manifold.

---

## Table of Contents
- [Method](#method)
- [Mathematical Framework](#mathematical-framework)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Running the Pipeline](#running-the-pipeline)
- [Code Walkthrough](#code-walkthrough)
- [Axiomatic Properties](#axiomatic-properties)
- [Citation](#citation)

---

## Method

### The Attribution Functional
Let \(f: \mathbb{R}^n \to \mathbb{R}\) be a model, and \(D: \mathbb{R}^d \to \mathbb{R}^n\) be a latent decoder (e.g., a VAE decoder) mapping a low-dimensional latent space to the input space. We define a 2D latent surface \(z(\sigma, \tau): [0, 1]^2 \to \mathbb{R}^d\). 

The total attribution mass flowing through the surface is:
$$
S_{\text{attr}}[z] = \int_{[0,1]^2} \|\nabla f(D(z(\sigma, \tau)))\|_1 \sqrt{\det g(\sigma, \tau)} \, d\sigma d\tau
$$

where:
- \(\nabla f(D(z)) \in \mathbb{R}^n\) is the gradient of the model output with respect to the input.
- \(J = \frac{\partial D(z(\sigma, \tau))}{\partial(\sigma, \tau)} \in \mathbb{R}^{n \times 2}\) is the Jacobian of the decoded surface.
- \(g = J^\top J \in \mathbb{R}^{2 \times 2}\) is the induced Riemannian metric.
- \(\sqrt{\det g}\) measures the local surface area expansion in input space.

### Per-Feature Decomposition
The total score decomposes into per-feature attributions:
$$
S_{\text{attr}}(i) = \int_{[0,1]^2} \left| \frac{\partial f}{\partial x_i}(D(z(\sigma, \tau))) \right| \sqrt{\det g(\sigma, \tau)} \, d\sigma d\tau
$$

### Surface Constraints
To ensure the surface is meaningful, stable, and comparable across inputs, we optimize \(z(\sigma, \tau)\) subject to:
1. **Centering:** \(z(0.5, 0.5) = z_0\), where \(D(z_0) \approx x_0\) (the input of interest).
2. **Manifold:** The decoded surface \(D(z(\sigma, \tau))\) should lie on the data manifold (naturally enforced by decoding from a tight latent space).
3. **Fixed Area:** \(\int \sqrt{\det g} \, d\sigma d\tau = A_0\) (a fixed geometric scale, ensuring attribution magnitudes are comparable across different inputs).

### Physics Analogy (Weighted Nambu-Goto Action)
The method draws direct inspiration from the physics of string worldsheets.

| Weighted Nambu-Goto | Latent Surface Attribution |
| :--- | :--- |
| Worldsheet \(z(\sigma, \tau)\) | Latent surface \(z(\sigma, \tau) \in \mathbb{R}^d\) |
| Embedding \(X^\mu\) | Decoder map \(D(z(\sigma, \tau))\) |
| Induced metric \(g_{\alpha\beta}\) | \(g = J^\top J\) |
| Scalar Dilation Field \(\phi(X)\) | \(\|\nabla f(x)\|_1\) (gradient norm) |

---

## Repository Structure

```text
lsa-repo/
├── README.md
├── requirements.txt
├── lsa/
│   ├── __init__.py
│   ├── surface.py          # Latent surface parameterization & area constraint
│   └── attribution.py      # LSA computation & integration
├── models/
│   ├── __init__.py
│   ├── vae.py              # Variational Autoencoder for MNIST
│   └── classifier.py       # Simple CNN for MNIST classification
└── scripts/
    ├── train_models.py     # Trains the VAE and Classifier
    └── run_lsa.py          # End-to-end runnable demo for LSA
```

---

## Installation

1. Clone the repository and navigate into it:
```bash
git clone https://github.com/yourusername/lsa-repo.git
cd lsa-repo
```

2. Install the required dependencies:
```bash
pip install -r requirements.txt
```

The codebase requires `torch >= 2.0.0` for vectorized Jacobian computation via `torch.func`.

---

## Running the Pipeline

The repository includes a toy demo using the MNIST dataset. It trains a small VAE to learn the latent manifold and a CNN classifier. 

### Step 1: Train the Models
Run the training script. This will download the MNIST dataset, train the VAE and the Classifier for a few epochs, and save the weights in the `models/` directory.
```bash
python scripts/train_models.py
```
*Expected output:* It will print the VAE and Classifier loss per epoch and save `vae_mnist.pth` and `classifier_mnist.pth`.

### Step 2: Run LSA
Run the attribution script. It loads the trained models, encodes a sample image to find its latent center \(z_0\), optimizes a 2D surface to satisfy the fixed area constraint, and computes the LSA attributions.
```bash
python scripts/run_lsa.py
```
*Expected output:* 
1. Optimization progress (Area and Loss).
2. Total Attribution Mass.
3. A heatmap of the per-feature attributions saved as `lsa_attribution.png`.

---

## Code Walkthrough

### 1. Surface Parameterization (`lsa/surface.py`)
The latent surface is parameterized using a Multi-Layer Perceptron (MLP) that takes the 2D coordinates \((\sigma, \tau) \in [0, 1]^2\) and outputs a \(d\)-dimensional latent vector. To strictly enforce the centering constraint \(z(0.5, 0.5) = z_0\), we subtract the raw MLP output at the center:
\[
z(\sigma, \tau) = z_0 + \text{MLP}(\sigma, \tau) - \text{MLP}(0.5, 0.5)
\]

### 2. Attribution Computation (`lsa/attribution.py`)
We compute the surface area and attributions using a 2D grid. 
- The Jacobian \(J\) is computed using `torch.func.jacrev` and `torch.func.vmap` for highly efficient vectorized autograd.
- The induced metric \(g = J^\top J\) is computed via `torch.einsum`.
- The model gradients \(\nabla f(x)\) are computed on the decoded image \(D(z)\).
- The integral is approximated using the Riemann sum over the grid points.

### 3. Fixed Area Optimization (`scripts/run_lsa.py`)
To ensure the surface area is constant (e.g., \(A_0 = 1.0\)), we treat the surface parameters as learnable weights and optimize them using Adam:
\[
\mathcal{L} = (A[z] - A_0)^2
\]
This forces the surface to expand or contract locally to maintain a fixed geometric scale before attributions are calculated.

---

## Axiomatic Properties

Unlike path-based methods (like Integrated Gradients), LSA operates over a 2D surface rather than a 1D path. 

| Axiom | Latent Surface Attribution |
| :--- | :--- |
| **Sensitivity (a)** | Satisfies |
| **Sensitivity (b)** | Satisfies |
| **Implementation Invariance** | Satisfies |
| **Linearity** | Does not satisfy (due to absolute value/norm) |
| **Completeness** | Not explicitly enforced (captures local sensitivity, not \(f(x) - f(x')\)) |

**Why no Completeness?** Completeness requires \(\sum \phi_i = f(x) - f(x')\). LSA does not use a baseline \(x'\). Instead, it aggregates local sensitivity over a continuous neighborhood. It captures the *total local variation* rather than approximating the net prediction difference with a baseline.

---

## Citation

If you use this code, please cite the Latent Surface Attribution framework:

```bibtex
@misc{lsa2025,
  title={Latent Surface Attribution},
  author={Akanksha Das},
  year={2025},
  note={Inspired by the Nambu-Goto Action in String Theory}
}
```

## License
MIT
