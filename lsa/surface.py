import torch
import torch.nn as nn

class LatentSurface(nn.Module):
    def __init__(self, z0, latent_dim, hidden_dim=64):
        super().__init__()
        self.z0 = z0
        self.latent_dim = latent_dim
        self.net = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, latent_dim)
        )
        
    def forward(self, sigma, tau):
        # sigma, tau: [N, 1] or [N]
        inputs = torch.cat([sigma, tau], dim=-1)
        raw_z = self.net(inputs)
        
        # Enforce centering: z(0.5, 0.5) = z0
        center_input = torch.tensor([[0.5, 0.5]], device=sigma.device)
        center_raw = self.net(center_input)
        
        # Shift the surface so it passes exactly through z0 at the center
        z = self.z0 + raw_z - center_raw
        return z
