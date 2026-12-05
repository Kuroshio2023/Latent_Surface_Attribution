# Latent Surface Attribution (LSA)

Reference implementation of **Latent Surface Attribution**, a 2D surface-based feature attribution method inspired by the Nambu-Goto action in string theory. 

Instead of integrating gradients along a 1D path between a baseline and an input (as in Integrated Gradients), LSA computes attributions by integrating the model's gradient norm over a **2D latent surface** centered at the input. This mitigates pointwise noise, eliminates the need for a baseline, and respects the geometry of the latent data manifold.

## Table of Contents
- [Mathematical Framework](#mathematical-framework)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Running the Pipeline](#running-the-pipeline)
- [Axiomatic Properties](#axiomatic-properties)
- [Citation](#citation)

---

## Mathematical Framework

### The Attribution Functional
Let \(f: \mathbb{R}^n \to \mathbb{R}\) be a model, and \(D: \mathbb{R}^d \to \mathbb{R}^n\) be a latent decoder mapping a low-dimensional latent space to the input space. We define a 2D latent surface \(z(\sigma, \tau): [0, 1]^2 \to \mathbb{R}^d\). 

The total attribution mass flowing through the surface is:
$$
S_{\text{attr}}[z] = \int_{[0,1]^2} \|\nabla f(D(z(\sigma, \tau)))\|_1 \sqrt{\det g(\sigma, \tau)} \, d\sigma d\tau
$$

where:
- \(\nabla f(D(z)) \in \mathbb{R}^n\) is the gradient of the model output with respect to the input.
- \(J = \frac{\partial D(z(\sigma, \tau))}{\partial(\sigma, \tau)} \in \mathbb{R}^{n \times 2}\) is the Jacobian of the decoded surface.
- \(g = J^\top J \in \mathbb{R}^{2 \times 2}\) is the induced Riemannian metric.
- \(\sqrt{\det g}\) measures the local surface area in input space.

### Per-Feature Decomposition
The total score decomposes into per-feature attributions:
$$
S_{\text{attr}}(i) = \int_{[0,1]^2} \left| \frac{\partial f}{\partial x_i}(D(z(\sigma, \tau))) \right| \sqrt{\det g(\sigma, \tau)} \, d\sigma d\tau
$$

### Surface Constraints
To ensure the surface is meaningful, stable, and comparable across inputs, we optimize \(z(\sigma, \tau)\) subject to:
1. **Centering:** \(z(0.5, 0.5) = z_0\), where \(D(z_0) \approx x_0\) (the input of interest).
2. **Manifold:** The decoded surface \(D(z(\sigma, \tau))\) should lie on the data manifold.
3. **Fixed Area:** \(\int \sqrt{\det g} \, d\sigma d\tau = A_0\) (a fixed geometric scale).

### Physics Analogy (Nambu-Goto Action)
| Weighted Nambu-Goto | Latent Surface Attribution |
| :--- | :--- |
| Worldsheet \(z(\sigma, \tau)\) | Latent surface \(z(\sigma, \tau) \in \mathbb{R}^d\) |
| Embedding \(X^\mu\) | Decoder map \(D(z(\sigma, \tau))\) |
| Induced metric \(g_{\alpha\beta}\) | \(g = J^\top J\) |
| Scalar Dilation Field \(\phi(X)\) | \(\|\nabla f(x)\|_1\) (gradient norm) |

---

## Repository Structure
