import torch
import torch.optim as optim
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
import os
import sys

# Append parent directory to path to import modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from models.vae import VAE
from models.classifier import SimpleCNN
from lsa.surface import LatentSurface
from lsa.attribution import compute_lsa_attribution

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load Pre-trained Models
    vae = VAE(latent_dim=8).to(device)
    vae.load_state_dict(torch.load("models/vae_mnist.pth", map_location=device))
    vae.eval()
    for p in vae.parameters(): p.requires_grad = False

    classifier = SimpleCNN().to(device)
    classifier.load_state_dict(torch.load("models/classifier_mnist.pth", map_location=device))
    classifier.eval()
    for p in classifier.parameters(): p.requires_grad = False

    # 2. Get a sample image from the test set
    transform = transforms.Compose([transforms.ToTensor()])
    test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
    x0, y0 = test_dataset[0]
    x0 = x0.unsqueeze(0).to(device)

    # 3. Encode the image to get the latent center z0
    with torch.no_grad():
        mu, _ = vae.encode(x0)
        z0 = mu.squeeze(0)

    # 4. Initialize the Latent Surface
    surface = LatentSurface(z0, latent_dim=8).to(device)
    optimizer = optim.Adam(surface.parameters(), lr=0.01)

    # 5. Optimize surface for Fixed Area Constraint
    A_0 = 1.0  # Target Area
    print("Optimizing surface for Fixed Area Constraint...")
    for step in range(201):
        optimizer.zero_grad()
        _, _, area = compute_lsa_attribution(classifier, vae.decode, surface, grid_size=10)
        loss = (area - A_0)**2
        loss.backward()
        optimizer.step()
        if step % 50 == 0:
            print(f"Step {step:3d}, Area: {area.item():.4f}, Loss: {loss.item():.4f}")

    # 6. Compute Final Attribution
    print("\nComputing Latent Surface Attribution...")
    total, feat_attr, area = compute_lsa_attribution(classifier, vae.decode, surface, grid_size=20)
    print(f"Final Surface Area: {area.item():.4f}")
    print(f"Total Attribution Mass: {total.item():.4f}")

    # 7. Plot and Save Attribution Map
    plt.figure(figsize=(6, 5))
    plt.imshow(feat_attr.squeeze().cpu().detach().numpy(), cmap='hot')
    plt.colorbar(label='Attribution Mass')
    plt.title("Latent Surface Attribution (LSA)")
    plt.axis('off')
    plt.tight_layout()
    plt.savefig("lsa_attribution.png")
    print("Saved attribution map to lsa_attribution.png")

if __name__ == "__main__":
    main()
