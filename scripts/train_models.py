import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import os
import sys

# Append parent directory to path to import models
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from models.vae import VAE
from models.classifier import SimpleCNN

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs("models", exist_ok=True)

    # Load MNIST data
    transform = transforms.Compose([transforms.ToTensor()])
    train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)

    # --- Train VAE ---
    print("Training VAE...")
    vae = VAE(latent_dim=8).to(device)
    opt_vae = optim.Adam(vae.parameters(), lr=1e-3)

    for epoch in range(3):
        vae.train()
        total_loss = 0
        for x, _ in train_loader:
            x = x.to(device)
            opt_vae.zero_grad()
            x_recon, mu, logvar = vae(x)
            
            recon_loss = nn.functional.binary_cross_entropy(x_recon, x, reduction='sum')
            kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
            loss = recon_loss + kl_loss
            
            loss.backward()
            opt_vae.step()
            total_loss += loss.item()
        print(f"VAE Epoch {epoch+1} done. Loss: {total_loss/len(train_dataset):.4f}")
    torch.save(vae.state_dict(), "models/vae_mnist.pth")

    # --- Train Classifier ---
    print("Training Classifier...")
    classifier = SimpleCNN().to(device)
    opt_cls = optim.Adam(classifier.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(2):
        classifier.train()
        total_loss = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt_cls.zero_grad()
            out = classifier(x)
            loss = criterion(out, y)
            loss.backward()
            opt_cls.step()
            total_loss += loss.item()
        print(f"Classifier Epoch {epoch+1} done. Loss: {total_loss/len(train_dataset):.4f}")
    
    torch.save(classifier.state_dict(), "models/classifier_mnist.pth")
    print("Models saved in models/ directory.")

if __name__ == "__main__":
    main()
