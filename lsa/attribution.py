import torch
from torch.func import jacrev, vmap

def compute_lsa_attribution(model, decoder, surface, grid_size=16):
    device = next(model.parameters()).device
    
    # Create 2D grid [0, 1] x [0, 1]
    x = torch.linspace(0, 1, grid_size, device=device)
    y = torch.linspace(0, 1, grid_size, device=device)
    S, T = torch.meshgrid(x, y, indexing='ij')
    
    S_flat = S.flatten()
    T_flat = T.flatten()
    
    # Define a scalar function to compute the Jacobian of the decoded surface
    def decode_fn(s, t):
        z = surface(s.unsqueeze(0), t.unsqueeze(0)).squeeze(0)
        return decoder(z.unsqueeze(0)).squeeze(0)
        
    # Compute Jacobian J = dX / d(S, T) using vectorized autograd
    jac_fn = jacrev(decode_fn, argnums=(0, 1))
    J_s, J_t = vmap(jac_fn)(S_flat, T_flat)
    
    # J is [N, D, 2] where D is the flattened input dimension
    J = torch.stack([J_s, J_t], dim=-1)
    N, D, _ = J.shape
    
    # Metric tensor g = J^T J -> [N, 2, 2]
    g = torch.einsum('ndi,ndj->nij', J, J)
    
    # sqrt(det g) measures local area expansion
    det_g = torch.linalg.det(g)
    sqrt_det_g = torch.sqrt(torch.clamp(det_g, min=1e-8)) # [N]
    
    # Decode and compute model gradients
    S_flat_col = S_flat.unsqueeze(1)
    T_flat_col = T_flat.unsqueeze(1)
    Z = surface(S_flat_col, T_flat_col)
    X = decoder(Z) # [N, C, H, W]
    X.requires_grad_(True)
    
    out = model(X)
    grads = torch.autograd.grad(out.sum(), X, create_graph=True)[0] # [N, C, H, W]
    grads_flat = grads.view(N, -1) # [N, D]
    
    # Integral approximation: dA = (1 / (grid_size - 1))^2
    dA = (1.0 / (grid_size - 1)) ** 2
    
    # S_attr(i) = \int |grad_i| * sqrt(det g) d_sigma d_tau
    attr_density = torch.abs(grads_flat) * sqrt_det_g.unsqueeze(1) # [N, D]
    feature_attr = attr_density.sum(dim=0) * dA # [D]
    feature_attr = feature_attr.view(X.shape[1:]) # [C, H, W]
    
    total_attr = feature_attr.sum()
    area = sqrt_det_g.sum() * dA
    
    return total_attr, feature_attr, area
