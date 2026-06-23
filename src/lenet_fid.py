"""
LeNet-FID (MNIST-FID) Calculator

Computes Fréchet Distance using LeNet-5 features instead of Inception-v3.
This is more appropriate for MNIST since:
1. LeNet is trained on MNIST domain (better feature representation)
2. No need to resize 28x28 to 299x299 (Inception input size)
3. Results are more meaningful for digit generation quality

Reference: Many MNIST generation papers report FID with domain-specific classifiers.
"""

import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from PIL import Image
import numpy as np
from pathlib import Path
from tqdm import tqdm
import argparse

_NUM_WORKERS = 0 if sys.platform == 'win32' else 4
import json
import os
from scipy import linalg

class LeNet5(nn.Module):
    """
    LeNet-5 for MNIST feature extraction
    Architecture: Conv -> Pool -> Conv -> Pool -> FC -> FC -> Output
    We extract features from the second-to-last FC layer (84-dim or 120-dim)
    """
    def __init__(self, num_classes=10):
        super().__init__()

        self.conv1 = nn.Conv2d(1, 6, kernel_size=5, padding=2)   
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)              
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

    def forward(self, x):

        x = F.max_pool2d(F.relu(self.conv1(x)), 2)  
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)  
        x = x.view(x.size(0), -1)                    
        x = F.relu(self.fc1(x))                      
        x = F.relu(self.fc2(x))                      
        x = self.fc3(x)                              
        return x

    def extract_features(self, x, layer='fc2'):
        """
        Extract features from specified layer

        Args:
            x: Input tensor (B, 1, 28, 28) or (B, 3, 28, 28)
            layer: 'fc1' (120-dim), 'fc2' (84-dim), or 'conv2' (400-dim)

        Returns:
            Feature tensor
        """

        if x.shape[1] == 3:
            x = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]

        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)

        if layer == 'conv2':
            return x.view(x.size(0), -1)  

        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))

        if layer == 'fc1':
            return x  

        x = F.relu(self.fc2(x))
        return x  

class ImageFolderDataset(Dataset):
    """Dataset for loading images from a folder"""
    def __init__(self, folder_path, transform=None, max_samples=None):
        self.folder_path = Path(folder_path)
        self.transform = transform

        self.image_paths = sorted([
            p for p in self.folder_path.iterdir()
            if p.suffix.lower() in ['.png', '.jpg', '.jpeg', '.bmp']
        ])

        if max_samples is not None and len(self.image_paths) > max_samples:
            self.image_paths = self.image_paths[:max_samples]

        print(f"Found {len(self.image_paths)} images in {folder_path}")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        img = Image.open(img_path)

        if img.mode != 'L':
            img = img.convert('L')

        if self.transform:
            img = self.transform(img)

        return img

def train_lenet(save_path, device='cuda', epochs=10):
    """
    Train LeNet-5 on MNIST to ~98%+ accuracy

    Args:
        save_path: Path to save trained weights
        device: Device to use
        epochs: Number of training epochs

    Returns:
        Trained model
    """
    print("\n" + "="*60)
    print("Training LeNet-5 on MNIST")
    print("="*60)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))  
    ])

    train_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=_NUM_WORKERS)
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False, num_workers=_NUM_WORKERS)

    model = LeNet5().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    best_acc = 0
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for x, y in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                preds = logits.argmax(dim=1)
                correct += (preds == y).sum().item()
                total += y.size(0)

        acc = 100 * correct / total
        print(f"  Loss: {total_loss/len(train_loader):.4f}, Test Acc: {acc:.2f}%")

        if acc > best_acc:
            best_acc = acc
            torch.save({
                'model_state_dict': model.state_dict(),
                'accuracy': acc,
                'epoch': epoch
            }, save_path)

    print(f"\nBest accuracy: {best_acc:.2f}%")
    print(f"Model saved to: {save_path}")

    return model

def load_lenet(checkpoint_path, device='cuda'):
    """Load trained LeNet model"""
    model = LeNet5().to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print(f"Loaded LeNet with {checkpoint['accuracy']:.2f}% accuracy")
    return model

def extract_features_from_folder(model, folder_path, device, batch_size=256,
                                  feature_layer='fc2', max_samples=None):
    """
    Extract features from all images in a folder

    Args:
        model: LeNet model
        folder_path: Path to image folder
        device: Device to use
        batch_size: Batch size for processing
        feature_layer: Layer to extract features from ('fc1', 'fc2', 'conv2')
        max_samples: Maximum number of samples to use

    Returns:
        Feature matrix (N, D)
    """

    transform = transforms.Compose([
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    dataset = ImageFolderDataset(folder_path, transform=transform, max_samples=max_samples)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=_NUM_WORKERS)

    features_list = []
    model.eval()

    with torch.no_grad():
        for batch in tqdm(loader, desc=f"Extracting features ({feature_layer})"):
            batch = batch.to(device)
            feats = model.extract_features(batch, layer=feature_layer)
            features_list.append(feats.cpu())

    features = torch.cat(features_list, dim=0).numpy()
    print(f"Extracted features: {features.shape}")
    return features

def extract_features_from_mnist(model, device, train=False, batch_size=256,
                                 feature_layer='fc2', max_samples=None):
    """
    Extract features from MNIST dataset directly

    Args:
        model: LeNet model
        device: Device to use
        train: Use training set (True) or test set (False)
        batch_size: Batch size
        feature_layer: Layer to extract features from
        max_samples: Maximum samples

    Returns:
        Feature matrix (N, D)
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    dataset = datasets.MNIST(root='./data', train=train, download=True, transform=transform)

    if max_samples is not None and len(dataset) > max_samples:
        indices = list(range(max_samples))
        dataset = torch.utils.data.Subset(dataset, indices)

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=_NUM_WORKERS)

    features_list = []
    model.eval()

    desc = f"Extracting MNIST {'train' if train else 'test'} features ({feature_layer})"
    with torch.no_grad():
        for batch, _ in tqdm(loader, desc=desc):
            batch = batch.to(device)
            feats = model.extract_features(batch, layer=feature_layer)
            features_list.append(feats.cpu())

    features = torch.cat(features_list, dim=0).numpy()
    print(f"Extracted features: {features.shape}")
    return features

def extract_features_from_fashion_mnist(model, device, train=False, batch_size=256,
                                         feature_layer='fc2', max_samples=None):
    """
    Extract features from Fashion-MNIST dataset directly

    Args:
        model: LeNet model
        device: Device to use
        train: Use training set (True) or test set (False)
        batch_size: Batch size
        feature_layer: Layer to extract features from
        max_samples: Maximum samples

    Returns:
        Feature matrix (N, D)
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    dataset = datasets.FashionMNIST(root='./data', train=train, download=True, transform=transform)

    if max_samples is not None and len(dataset) > max_samples:
        indices = list(range(max_samples))
        dataset = torch.utils.data.Subset(dataset, indices)

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=_NUM_WORKERS)

    features_list = []
    model.eval()

    desc = f"Extracting Fashion-MNIST {'train' if train else 'test'} features ({feature_layer})"
    with torch.no_grad():
        for batch, _ in tqdm(loader, desc=desc):
            batch = batch.to(device)
            feats = model.extract_features(batch, layer=feature_layer)
            features_list.append(feats.cpu())

    features = torch.cat(features_list, dim=0).numpy()
    print(f"Extracted features: {features.shape}")
    return features

def compute_fid(features_real, features_fake):
    """
    Compute Fréchet Inception Distance (FID) between two sets of features

    FID = ||mu_r - mu_f||^2 + Tr(C_r + C_f - 2*sqrt(C_r * C_f))

    Args:
        features_real: Real features (N, D)
        features_fake: Fake features (M, D)

    Returns:
        FID score
    """

    mu_real = np.mean(features_real, axis=0)
    mu_fake = np.mean(features_fake, axis=0)

    sigma_real = np.cov(features_real, rowvar=False)
    sigma_fake = np.cov(features_fake, rowvar=False)

    diff = mu_real - mu_fake

    covmean, _ = linalg.sqrtm(sigma_real @ sigma_fake, disp=False)

    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            print(f"Warning: Imaginary component in covmean: {np.max(np.abs(covmean.imag))}")
        covmean = covmean.real

    fid = diff @ diff + np.trace(sigma_real) + np.trace(sigma_fake) - 2 * np.trace(covmean)

    return float(fid)

def main():
    parser = argparse.ArgumentParser(description='Compute LeNet-FID for MNIST')
    parser.add_argument('--fake_dir', type=str, required=True,
                        help='Directory containing generated images')
    parser.add_argument('--real_dir', type=str, default=None,
                        help='Directory containing real images (default: use MNIST test set)')
    parser.add_argument('--lenet_path', type=str, default='checkpoints/lenet_mnist.pt',
                        help='Path to LeNet checkpoint (will train if not exists)')
    parser.add_argument('--feature_layer', type=str, default='fc2',
                        choices=['fc1', 'fc2', 'conv2'],
                        help='Layer for feature extraction (fc1=120d, fc2=84d, conv2=400d)')
    parser.add_argument('--num_samples', type=int, default=20000,
                        help='Number of samples to use (default: 20000 for FID-20k)')
    parser.add_argument('--use_train', action='store_true',
                        help='Use MNIST training set as real (default: test set)')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use')
    parser.add_argument('--batch_size', type=int, default=256,
                        help='Batch size for feature extraction')
    parser.add_argument('--seed', type=int, default=0,
                        help='Random seed for reproducibility')
    parser.add_argument('--output', type=str, default=None,
                        help='Output JSON file for results')

    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    lenet_path = Path(args.lenet_path)
    lenet_path.parent.mkdir(parents=True, exist_ok=True)

    if lenet_path.exists():
        model = load_lenet(lenet_path, device)
    else:
        print(f"LeNet checkpoint not found at {lenet_path}")
        print("Training LeNet from scratch...")
        model = train_lenet(str(lenet_path), device, epochs=10)
        model = load_lenet(lenet_path, device)

    print(f"\n{'='*60}")
    print(f"LeNet-FID Calculation")
    print(f"{'='*60}")
    print(f"Feature layer: {args.feature_layer}")
    print(f"Num samples: {args.num_samples}")
    print(f"Fake dir: {args.fake_dir}")
    print(f"Real source: {'MNIST train' if args.use_train else 'MNIST test'}")
    print()

    features_fake = extract_features_from_folder(
        model, args.fake_dir, device,
        batch_size=args.batch_size,
        feature_layer=args.feature_layer,
        max_samples=args.num_samples
    )

    if args.real_dir:
        features_real = extract_features_from_folder(
            model, args.real_dir, device,
            batch_size=args.batch_size,
            feature_layer=args.feature_layer,
            max_samples=args.num_samples
        )
    else:
        features_real = extract_features_from_mnist(
            model, device,
            train=args.use_train,
            batch_size=args.batch_size,
            feature_layer=args.feature_layer,
            max_samples=args.num_samples
        )

    fid_value = compute_fid(features_real, features_fake)

    print(f"\n{'='*60}")
    print(f"LeNet-FID ({args.feature_layer}): {fid_value:.4f}")
    print(f"{'='*60}")

    results = {
        'lenet_fid': fid_value,
        'feature_layer': args.feature_layer,
        'feature_dim': {'fc1': 120, 'fc2': 84, 'conv2': 400}[args.feature_layer],
        'num_fake_samples': len(features_fake),
        'num_real_samples': len(features_real),
        'real_source': 'mnist_train' if args.use_train else 'mnist_test',
        'fake_dir': args.fake_dir,
        'seed': args.seed,
    }

    if args.output:
        output_path = args.output
    else:
        output_path = os.path.join(args.fake_dir, '..', 'lenet_fid_result.json')

    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {output_path}")

    return fid_value

if __name__ == '__main__':
    main()
