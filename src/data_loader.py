"""
Data loading utilities for T(N)SBG
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torchvision
import torchvision.transforms as transforms
from torchvision.transforms import InterpolationMode
from typing import Tuple, Optional, Dict, Any
import os
import numpy as np
from pathlib import Path
from PIL import Image

class BlockOutlierContamination:
    """
    Block Outlier Contamination for robustness testing.

    This class implements a contamination scheme that adds localized, high-amplitude
    outliers to a fraction of training images. The contamination is designed to
    simulate real-world artifacts like:
    - Sensor defects (dead pixels, hot spots)
    - Occlusions and reflections
    - Compression artifacts
    - Scanning stripes

    Key features:
    - Contamination is deterministic: the same images get the same corruption
      every epoch (controlled by seed)
    - The contamination is applied AFTER the standard transforms (ToTensor, Normalize)
    - Uses pre-computed contamination parameters for consistency

    Mathematical formulation:
        x' = clip(x + A * ξ, 0, 1) for pixels in the patch
        where ξ ∈ {+1, -1} is the impulse direction

    Args:
        num_samples: Total number of samples in the dataset
        image_size: Size of the image (H=W assumed)
        epsilon: Fraction of images to contaminate (0.0 to 1.0)
        patch_size: Size of the square patch (s × s)
        amplitude: Impulse amplitude A in [0, 1]
        seed: Random seed for reproducibility
        channels: Number of image channels (1 for grayscale, 3 for RGB)
    """

    def __init__(
        self,
        num_samples: int,
        image_size: int,
        epsilon: float = 0.0,
        patch_size: int = 4,
        amplitude: float = 0.5,
        seed: int = 42,
        channels: int = 1
    ):
        self.num_samples = num_samples
        self.image_size = image_size
        self.epsilon = epsilon
        self.patch_size = patch_size
        self.amplitude = amplitude
        self.seed = seed
        self.channels = channels

        self._precompute_contamination()

    def _precompute_contamination(self):
        """
        Pre-compute which images to contaminate and their contamination parameters.
        This ensures the SAME contamination is applied every epoch.
        """
        rng = np.random.RandomState(self.seed)

        num_contaminated = int(self.num_samples * self.epsilon)

        if num_contaminated == 0:
            self.contaminated_indices = set()
            self.contamination_params = {}
            return

        all_indices = np.arange(self.num_samples)
        rng.shuffle(all_indices)
        contaminated_indices = all_indices[:num_contaminated]
        self.contaminated_indices = set(contaminated_indices.tolist())

        self.contamination_params: Dict[int, Dict[str, Any]] = {}

        max_start = self.image_size - self.patch_size
        if max_start < 0:
            max_start = 0

        for idx in contaminated_indices:

            u = rng.randint(0, max_start + 1)  
            v = rng.randint(0, max_start + 1)  

            xi = 1 if rng.random() < 0.5 else -1

            self.contamination_params[int(idx)] = {
                'u': u,
                'v': v,
                'xi': xi
            }

        print(f"[Contamination] Pre-computed {num_contaminated}/{self.num_samples} "
              f"images ({self.epsilon*100:.1f}%) with block outlier noise")
        print(f"  Patch size: {self.patch_size}x{self.patch_size}, "
              f"Amplitude: {self.amplitude}, Seed: {self.seed}")

    def is_contaminated(self, index: int) -> bool:
        """Check if a given index should be contaminated."""
        return index in self.contaminated_indices

    def apply(self, image: torch.Tensor, index: int) -> torch.Tensor:
        """
        Apply block outlier contamination to an image if it's in the contamination set.

        Args:
            image: Input tensor of shape (C, H, W) in [0, 1] range
            index: Sample index in the dataset

        Returns:
            Contaminated image tensor (same shape as input)
        """
        if index not in self.contaminated_indices:
            return image

        params = self.contamination_params[index]
        u, v, xi = params['u'], params['v'], params['xi']

        contaminated = image.clone()

        s = self.patch_size
        contaminated[:, u:u+s, v:v+s] = contaminated[:, u:u+s, v:v+s] + self.amplitude * xi

        contaminated = torch.clamp(contaminated, 0.0, 1.0)

        return contaminated

    def get_stats(self) -> Dict[str, Any]:
        """Return contamination statistics."""
        if not self.contamination_params:
            return {
                'enabled': False,
                'num_contaminated': 0,
                'epsilon': 0.0
            }

        directions = [p['xi'] for p in self.contamination_params.values()]
        num_brighten = sum(1 for d in directions if d == 1)
        num_darken = len(directions) - num_brighten

        return {
            'enabled': True,
            'num_contaminated': len(self.contamination_params),
            'total_samples': self.num_samples,
            'epsilon': self.epsilon,
            'patch_size': self.patch_size,
            'amplitude': self.amplitude,
            'num_brighten': num_brighten,
            'num_darken': num_darken,
            'coverage': (self.patch_size ** 2) / (self.image_size ** 2)
        }

class RandomPixelContamination:
    """
    Random Pixel Contamination for robustness testing.

    This class implements a contamination scheme that randomly selects individual
    pixels across the image to corrupt, rather than using a localized patch.

    This creates a more distributed noise pattern that tests robustness to
    scattered outliers (e.g., salt-and-pepper noise, random sensor failures).

    Args:
        num_samples: Total number of samples in the dataset
        image_size: Size of the image (H=W assumed)
        epsilon: Fraction of images to contaminate (0.0 to 1.0)
        num_pixels: Number of pixels to corrupt per image
        amplitude: Impulse amplitude A in [0, 1]
        seed: Random seed for reproducibility
        channels: Number of image channels (1 for grayscale, 3 for RGB)
    """

    def __init__(
        self,
        num_samples: int,
        image_size: int,
        epsilon: float = 0.0,
        num_pixels: int = 36,  
        amplitude: float = 0.5,
        seed: int = 42,
        channels: int = 1
    ):
        self.num_samples = num_samples
        self.image_size = image_size
        self.epsilon = epsilon
        self.num_pixels = num_pixels
        self.amplitude = amplitude
        self.seed = seed
        self.channels = channels

        self._precompute_contamination()

    def _precompute_contamination(self):
        """Pre-compute which images to contaminate and their pixel locations."""
        rng = np.random.RandomState(self.seed)

        num_contaminated = int(self.num_samples * self.epsilon)

        if num_contaminated == 0:
            self.contaminated_indices = set()
            self.contamination_params = {}
            return

        all_indices = np.arange(self.num_samples)
        rng.shuffle(all_indices)
        contaminated_indices = all_indices[:num_contaminated]
        self.contaminated_indices = set(contaminated_indices.tolist())

        self.contamination_params: Dict[int, Dict[str, Any]] = {}

        for idx in contaminated_indices:

            rows = rng.randint(0, self.image_size, size=self.num_pixels)
            cols = rng.randint(0, self.image_size, size=self.num_pixels)

            directions = rng.choice([-1, 1], size=self.num_pixels)

            self.contamination_params[int(idx)] = {
                'rows': rows,
                'cols': cols,
                'directions': directions
            }

        coverage = self.num_pixels / (self.image_size ** 2)
        print(f"[Contamination] Pre-computed {num_contaminated}/{self.num_samples} "
              f"images ({self.epsilon*100:.1f}%) with random pixel noise")
        print(f"  Pixels per image: {self.num_pixels}, Coverage: {coverage*100:.2f}%, "
              f"Amplitude: {self.amplitude}, Seed: {self.seed}")

    def is_contaminated(self, index: int) -> bool:
        """Check if a given index should be contaminated."""
        return index in self.contaminated_indices

    def apply(self, image: torch.Tensor, index: int) -> torch.Tensor:
        """
        Apply random pixel contamination to an image.

        Args:
            image: Input tensor of shape (C, H, W) in [0, 1] range
            index: Sample index in the dataset

        Returns:
            Contaminated image tensor (same shape as input)
        """
        if index not in self.contaminated_indices:
            return image

        params = self.contamination_params[index]
        rows = params['rows']
        cols = params['cols']
        directions = params['directions']

        contaminated = image.clone()

        for r, c, d in zip(rows, cols, directions):
            contaminated[:, r, c] = contaminated[:, r, c] + self.amplitude * d

        contaminated = torch.clamp(contaminated, 0.0, 1.0)

        return contaminated

    def get_stats(self) -> Dict[str, Any]:
        """Return contamination statistics."""
        if not self.contamination_params:
            return {
                'enabled': False,
                'type': 'pixel',
                'num_contaminated': 0,
                'epsilon': 0.0
            }

        return {
            'enabled': True,
            'type': 'pixel',
            'num_contaminated': len(self.contamination_params),
            'total_samples': self.num_samples,
            'epsilon': self.epsilon,
            'num_pixels': self.num_pixels,
            'amplitude': self.amplitude,
            'coverage': self.num_pixels / (self.image_size ** 2)
        }

def dequantize(x: torch.Tensor) -> torch.Tensor:
    """
    Apply uniform dequantization (Yang Song's exact method)

    Converts discrete pixel values to continuous values using:
    X' = X / 256 * 255 + U(0, 1/256)

    This matches Yang Song's reference implementation exactly.

    Args:
        x: Tensor in [0, 1] with discrete values k/255
           (from ToTensor which does x/255)

    Returns:
        Continuous tensor in [0, 1] range

    Reference:
        Yang Song's anneal_runner.py:136
        X = X / 256. * 255. + torch.rand_like(X) / 256.
    """

    x_continuous = x / 256.0 * 255.0 + torch.rand_like(x) / 256.0

    return x_continuous

class IndexedDataset(Dataset):
    """
    Wrapper dataset that returns (data, label, index)
    This allows tracking which noise to use for each data sample.

    Optionally applies block outlier contamination for robustness testing.
    """
    def __init__(self, dataset, contamination: Optional[BlockOutlierContamination] = None):
        self.dataset = dataset
        self.contamination = contamination

    def __getitem__(self, index):
        data, label = self.dataset[index]

        if self.contamination is not None:
            data = self.contamination.apply(data, index)

        return data, label, index

    def __len__(self):
        return len(self.dataset)

class DatasetNormalizer:
    """Normalize datasets to [0, 1] range (Yang Song style)"""

    @staticmethod
    def get_normalization_params(dataset_name: str, normalize_to_01: bool = True) -> Tuple[list, list]:
        """
        Get normalization parameters for different datasets

        Args:
            dataset_name: Name of the dataset
            normalize_to_01: If True, use [0,1] range (Yang Song);
                           if False, use [-1,1] range

        Returns:
            Mean and std for normalization
        """
        if normalize_to_01:

            if dataset_name.lower() in ('mnist', 'fashion_mnist'):
                return ([0.0], [1.0])
            else:
                return ([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
        else:

            params = {
                'mnist': ([0.5], [0.5]),
                'fashion_mnist': ([0.5], [0.5]),
                'cifar10': ([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
                'cifar100': ([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
                'celeba': ([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
            }
            return params.get(dataset_name.lower(), ([0.5], [0.5]))

class _KaggleCelebA(Dataset):
    """CelebA loader for data prepared by prepare_celeba.py (Kaggle format)."""

    _SPLIT_MAP = {'train': 0, 'valid': 1, 'test': 2, 'all': None}

    def __init__(self, root: Path, split: str = 'train', transform=None, max_samples: int = None):
        self.img_dir = root / 'img_align_celeba'
        self.transform = transform
        split_id = self._SPLIT_MAP[split]

        with open(root / 'list_eval_partition.txt') as f:
            lines = [l.strip().split() for l in f if l.strip()]

        if split_id is None:
            self.filenames = [l[0] for l in lines]
        else:
            self.filenames = [l[0] for l in lines if int(l[1]) == split_id]

        if max_samples is not None:
            self.filenames = self.filenames[:max_samples]

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        img = Image.open(self.img_dir / self.filenames[idx]).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, 0

def get_dataset(config):
    """
    Get dataset based on configuration

    Args:
        config: DataConfig object

    Returns:
        train_dataset, test_dataset
    """
    dataset_name = config.dataset.lower()

    normalize_to_01 = getattr(config, 'normalize_to_01', True)  
    mean, std = DatasetNormalizer.get_normalization_params(dataset_name, normalize_to_01)

    transform_list = []

    if dataset_name == 'celeba':
        transform_list.append(transforms.Resize(config.image_size))
        transform_list.append(transforms.CenterCrop(config.image_size))
    elif dataset_name in ('mnist', 'fashion_mnist') and config.image_size != 28:
        transform_list.append(transforms.Resize(
            config.image_size,
            interpolation=InterpolationMode.BILINEAR
        ))

    if config.use_augmentation:
        if hasattr(config, 'horizontal_flip') and config.horizontal_flip:
            transform_list.append(transforms.RandomHorizontalFlip())
        if hasattr(config, 'random_crop') and config.random_crop and dataset_name not in ('mnist', 'fashion_mnist'):
            transform_list.append(transforms.RandomCrop(
                config.image_size, padding=4
            ))

    transform_list.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    transform = transforms.Compose(transform_list)
    

    if dataset_name == 'mnist':
        train_dataset = torchvision.datasets.MNIST(
            root=config.data_dir,
            train=True,
            transform=transform,
            download=True
        )
        test_dataset = torchvision.datasets.MNIST(
            root=config.data_dir,
            train=False,
            transform=transform,
            download=True
        )

    elif dataset_name == 'fashion_mnist':
        train_dataset = torchvision.datasets.FashionMNIST(
            root=config.data_dir,
            train=True,
            transform=transform,
            download=True
        )
        test_dataset = torchvision.datasets.FashionMNIST(
            root=config.data_dir,
            train=False,
            transform=transform,
            download=True
        )
    
    elif dataset_name == 'cifar10':
        train_dataset = torchvision.datasets.CIFAR10(
            root=config.data_dir,
            train=True,
            transform=transform,
            download=True
        )
        test_dataset = torchvision.datasets.CIFAR10(
            root=config.data_dir,
            train=False,
            transform=transform,
            download=True
        )
    
    elif dataset_name == 'cifar100':
        train_dataset = torchvision.datasets.CIFAR100(
            root=config.data_dir,
            train=True,
            transform=transform,
            download=True
        )
        test_dataset = torchvision.datasets.CIFAR100(
            root=config.data_dir,
            train=False,
            transform=transform,
            download=True
        )
    
    elif dataset_name == 'celeba':
        print("Loading CelebA dataset...")
        celeba_root = Path(config.data_dir) / 'celeba'
        partition_file = celeba_root / 'list_eval_partition.txt'
        img_dir = celeba_root / 'img_align_celeba'

        if not partition_file.exists() or not img_dir.exists():
            raise RuntimeError(
                f"CelebA data not found at {celeba_root}.\n"
                "Please run:  python prepare_celeba.py\n"
                "to prepare the dataset from archive.zip before training."
            )

        max_train = getattr(config, 'max_train_samples', None)
        train_dataset = _KaggleCelebA(celeba_root, split='train', transform=transform, max_samples=max_train)
        test_dataset  = _KaggleCelebA(celeba_root, split='valid',  transform=transform)
        print(f"  Train: {len(train_dataset)} images, Valid: {len(test_dataset)} images")
    
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
    return train_dataset, test_dataset

def get_data_loaders(
    config,
    batch_size: Optional[int] = None,
    num_workers: int = 4,
    pin_memory: bool = True,
    drop_last: bool = True,
    persistent_workers: bool = False
) -> Tuple[DataLoader, DataLoader]:
    """
    Get data loaders for training and testing

    Args:
        config: ExperimentConfig object
        batch_size: Override batch size from config
        num_workers: Number of data loading workers
        pin_memory: Pin memory for faster GPU transfer
        drop_last: Drop last incomplete batch

    Returns:
        train_loader, test_loader
    """
    import sys as _sys
    if _sys.platform == 'win32':
        num_workers = 0

    if batch_size is None:
        batch_size = config.training.batch_size

    train_dataset, test_dataset = get_dataset(config.data)

    contamination = None
    contamination_config = getattr(config.data, 'contamination', None)
    if contamination_config is not None:

        epsilon = getattr(contamination_config, 'epsilon', 0.0)
        if epsilon > 0:

            amplitude = getattr(contamination_config, 'amplitude', 0.5)
            cont_type = getattr(contamination_config, 'type', 'block')

            cont_seed = getattr(contamination_config, 'seed', None)
            if cont_seed is None:
                cont_seed = getattr(config, 'seed', 42)

            if cont_type == 'pixel':

                num_pixels = getattr(contamination_config, 'num_pixels', 36)
                contamination = RandomPixelContamination(
                    num_samples=len(train_dataset),
                    image_size=config.data.image_size,
                    epsilon=epsilon,
                    num_pixels=num_pixels,
                    amplitude=amplitude,
                    seed=cont_seed,
                    channels=config.data.channels
                )
            else:

                patch_size = getattr(contamination_config, 'patch_size', 6)
                contamination = BlockOutlierContamination(
                    num_samples=len(train_dataset),
                    image_size=config.data.image_size,
                    epsilon=epsilon,
                    patch_size=patch_size,
                    amplitude=amplitude,
                    seed=cont_seed,
                    channels=config.data.channels
                )

    train_dataset = IndexedDataset(train_dataset, contamination=contamination)

    

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory and config.device == 'cuda',
        drop_last=drop_last,
        persistent_workers=persistent_workers and num_workers > 0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory and config.device == 'cuda',
        drop_last=False,
        persistent_workers=persistent_workers and num_workers > 0
    )
    
    return train_loader, test_loader

class InfiniteDataLoader:
    """
    Wrapper for DataLoader that cycles infinitely
    """
    
    def __init__(self, dataloader: DataLoader):
        """
        Initialize infinite data loader
        
        Args:
            dataloader: PyTorch DataLoader
        """
        self.dataloader = dataloader
        self.iterator = iter(dataloader)
    
    def __iter__(self):
        return self
    
    def __next__(self):
        try:
            data = next(self.iterator)
        except StopIteration:
            self.iterator = iter(self.dataloader)
            data = next(self.iterator)
        return data
    
    def __len__(self):
        return len(self.dataloader)

def preprocess_batch(
    batch: torch.Tensor,
    device: torch.device,
    augment: bool = False
) -> torch.Tensor:
    """
    Preprocess a batch of data
    
    Args:
        batch: Batch of images
        device: Device to move data to
        augment: Apply additional augmentation
    
    Returns:
        Preprocessed batch
    """
    batch = batch.to(device)
    
    if augment:

        noise_level = 0.01
        batch = batch + noise_level * torch.randn_like(batch)
        batch = torch.clamp(batch, 0, 1)  
    
    return batch

def unnormalize(
    tensor: torch.Tensor,
    mean: list = [0.5],
    std: list = [0.5]
) -> torch.Tensor:
    """
    Unnormalize tensor from [-1, 1] to [0, 1]
    
    Args:
        tensor: Normalized tensor
        mean: Mean used for normalization
        std: Std used for normalization
    
    Returns:
        Unnormalized tensor in [0, 1]
    """
    for t, m, s in zip(tensor, mean, std):
        t.mul_(s).add_(m)
    return tensor

def save_image_grid(
    images: torch.Tensor,
    path: str,
    nrow: int = 8,
    normalize: bool = True,
    value_range: Tuple[float, float] = (0, 1)
):
    """
    Save images as a grid

    Args:
        images: Batch of images
        path: Path to save the grid
        nrow: Number of images per row
        normalize: Normalize to [0, 1] for saving
        value_range: Value range of input images (default: (0, 1) for Yang Song style)
    """
    import torchvision.utils as vutils
    
    os.makedirs(os.path.dirname(path), exist_ok=True)
    
    vutils.save_image(
        images,
        path,
        nrow=nrow,
        normalize=normalize,
        value_range=value_range
    )

def test_data_loading():
    """Test data loading functionality"""
    print("Testing Data Loading")
    print("-" * 40)
    
    from config import get_config
    

    print("Testing MNIST dataset:")
    config = get_config('mnist', 'TSMLD')
    try:
        train_loader, test_loader = get_data_loaders(config, batch_size=4)
        

        train_batch, train_labels = next(iter(train_loader))
        test_batch, test_labels = next(iter(test_loader))
        
        print(f"  Train batch shape: {train_batch.shape}")
        print(f"  Train batch range: [{train_batch.min():.2f}, {train_batch.max():.2f}]")
        print(f"  Test batch shape: {test_batch.shape}")
        print(f"  Number of training batches: {len(train_loader)}")
        print(f"  Number of test batches: {len(test_loader)}")
        

        infinite_loader = InfiniteDataLoader(train_loader)
        for i in range(10):
            batch, _ = next(infinite_loader)
        print(f"  Infinite loader working: Successfully loaded 10 batches")
        
    except Exception as e:
        print(f"  Error loading MNIST: {e}")
    
    print()
    

    print("Testing CIFAR-10 dataset:")
    config = get_config('cifar10', 'TNSBG')
    try:
        train_loader, test_loader = get_data_loaders(config, batch_size=4)
        

        train_batch, train_labels = next(iter(train_loader))
        
        print(f"  Train batch shape: {train_batch.shape}")
        print(f"  Train batch range: [{train_batch.min():.2f}, {train_batch.max():.2f}]")
        print(f"  Number of training batches: {len(train_loader)}")
        

        device = torch.device('cpu')
        preprocessed = preprocess_batch(train_batch, device, augment=True)
        print(f"  Preprocessed shape: {preprocessed.shape}")
        
    except Exception as e:
        print(f"  Error loading CIFAR-10: {e}")

if __name__ == "__main__":
    test_data_loading()

import numpy as np
from torch.utils.data import TensorDataset

class UCIVectorDataset(Dataset):
    """
    Wrapper for pre-processed UCI vector datasets (HAR / ISOLET).

    Expects .npy files prepared by prepare_uci_data.py:
        {data_dir}/uci_har/X_train.npy, y_train.npy, X_test.npy, y_test.npy
        {data_dir}/uci_isolet/X_train.npy, y_train.npy, X_test.npy, y_test.npy

    Each X_*.npy has shape (N, D), y_*.npy has shape (N,).
    Features are normalised to [0, 1] using per-feature min/max from the training set,
    matching the image pipeline (normalize_to_01=true, sigma_max=1.0).
    """

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(X.astype(np.float32))
        self.y = torch.from_numpy(y.astype(np.int64))

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

def _check_missing(X: np.ndarray, split_name: str, threshold: float = 0.5):
    """Print a summary of observations with many NaN/Inf values."""
    bad_mask  = ~np.isfinite(X)                          
    bad_count = bad_mask.sum(axis=1)                     
    n_bad_obs = int((bad_count > threshold * X.shape[1]).sum())
    n_any_bad = int((bad_count > 0).sum())
    total_bad = int(bad_mask.sum())
    if total_bad == 0:
        print(f"  [{split_name}] no NaN/Inf values found in {X.shape[0]} observations.")
    else:
        print(f"  [{split_name}] WARNING: {total_bad} NaN/Inf values across "
              f"{n_any_bad} observations "
              f"({n_bad_obs} with >{int(threshold*100)}% features missing).")
        worst_idx  = int(bad_count.argmax())
        worst_frac = bad_count[worst_idx] / X.shape[1]
        print(f"    Worst observation: index {worst_idx} "
              f"({bad_count[worst_idx]}/{X.shape[1]} features = {worst_frac:.1%} bad).")

def get_uci_datasets(
    dataset_name: str,
    data_dir: str,
    drop_spike_features: bool = False,
    spike_threshold: float = 0.5,
    corrupt_suffix: str = None,
):
    """
    Load UCI HAR or UCI ISOLET from pre-processed .npy files.

    Normalisation: QuantileTransformer → N(0,1), clipped to ±4.

    Args:
        dataset_name:        'uci_har' or 'uci_isolet'
        data_dir:            root data directory
        drop_spike_features: drop features where >spike_threshold fraction of
                             training samples pile up at the ±4 clip boundary.
                             These are bounded raw-space features whose QT
                             mapping produces a bimodal spike at ±clip.
                             The resulting feature_mask.npy is saved to disk
                             so load_uci_real() applies the same mask at eval.
        spike_threshold:     boundary-fraction threshold (default 0.5).

    Returns:
        train_dataset, test_dataset  (UCIVectorDataset instances)
    """

    _SKIP_QT = {'ff48', 'ff100', 'mktidx'}

    folder = Path(data_dir) / dataset_name
    expected = folder / 'X_train.npy'
    if not expected.exists():
        raise FileNotFoundError(
            f"Data not found at {folder}/\n"
            f"Run the preparation script first:\n"
            f"  python prepare_uci_data.py --dataset {dataset_name} --data_dir {data_dir}\n"
            f"  (for ff48: python prepare_ff48.py --data_dir {data_dir})"
        )
    X_train = np.load(folder / 'X_train.npy')
    y_train = np.load(folder / 'y_train.npy')
    X_test  = np.load(folder / 'X_test.npy')
    y_test  = np.load(folder / 'y_test.npy')

    print(f"[{dataset_name}] train={X_train.shape}, test={X_test.shape}")

    _check_missing(X_train, 'train')
    _check_missing(X_test,  'test')

    if dataset_name in _SKIP_QT:
        X_train = X_train.astype(np.float32)
        X_test  = X_test.astype(np.float32)
        print(f"  [{dataset_name}] Pre-normalised data — skipping QuantileTransformer")
        print(f"  Range: train [{X_train.min():.3f}, {X_train.max():.3f}], "
              f"test [{X_test.min():.3f}, {X_test.max():.3f}]")
        return UCIVectorDataset(X_train, y_train), UCIVectorDataset(X_test, y_test)

    import pickle
    from sklearn.preprocessing import QuantileTransformer as _QT

    qt_path = folder / 'qt_transformer.pkl'
    if qt_path.exists():
        with open(qt_path, 'rb') as f:
            qt = pickle.load(f)
        print(f"  [{dataset_name}] Loaded QuantileTransformer from {qt_path}")
    else:
        qt = _QT(
            n_quantiles=min(len(X_train), 1000),
            output_distribution='normal',
            random_state=0,
            subsample=int(1e9),
        )
        qt.fit(X_train)
        with open(qt_path, 'wb') as f:
            pickle.dump(qt, f)
        print(f"  [{dataset_name}] QuantileTransformer fitted and saved: {qt_path}")

    _CLIP = 4.0

    if corrupt_suffix is not None:
        corrupt_path = folder / f'X_train_{corrupt_suffix}.npy'
        if not corrupt_path.exists():
            raise FileNotFoundError(
                f"Corrupted training file not found: {corrupt_path}\n"
                f"Run first:  python prepare_corrupted_data.py --datasets {dataset_name}"
            )
        X_train = np.load(corrupt_path).astype(np.float32)
        print(f"  [{dataset_name}] Corrupted train ({corrupt_suffix}): {X_train.shape}")
    else:
        X_train = np.clip(qt.transform(X_train), -_CLIP, _CLIP).astype(np.float32)

    X_test = np.clip(qt.transform(X_test), -_CLIP, _CLIP).astype(np.float32)

    print(f"  Normalised ±{_CLIP}: "
          f"train [{X_train.min():.3f}, {X_train.max():.3f}], "
          f"test [{X_test.min():.3f}, {X_test.max():.3f}]")

    mask_path = folder / 'feature_mask.npy'
    if drop_spike_features:
        if corrupt_suffix is not None:

            if mask_path.exists():
                feat_mask = np.load(mask_path)
            else:
                feat_mask = np.ones(X_train.shape[1], dtype=bool)
        else:
            at_boundary   = np.abs(X_train) >= (_CLIP - 1e-6)
            boundary_frac = at_boundary.mean(axis=0)
            feat_mask     = boundary_frac <= spike_threshold
            np.save(mask_path, feat_mask)
        n_kept    = int(feat_mask.sum())
        n_dropped = int((~feat_mask).sum())
        print(f"  drop_spike_features: dropped {n_dropped}, kept {n_kept}/{len(feat_mask)}")
        X_train = X_train[:, feat_mask]
        X_test  = X_test[:,  feat_mask]
    else:
        if corrupt_suffix is None and mask_path.exists():
            mask_path.unlink()

    return UCIVectorDataset(X_train, y_train), UCIVectorDataset(X_test, y_test)

def get_uci_data_loaders(
    dataset_name: str,
    data_dir: str,
    batch_size: int = 256,
    num_workers: int = 2,
    drop_spike_features: bool = False,
    spike_threshold: float = 0.5,
    corrupt_suffix: str = None,
):
    """
    Get DataLoaders for UCI vector datasets.

    Returns:
        train_loader, test_loader
    """
    train_ds, test_ds = get_uci_datasets(
        dataset_name, data_dir,
        drop_spike_features=drop_spike_features,
        spike_threshold=spike_threshold,
        corrupt_suffix=corrupt_suffix,
    )

    import sys as _sys
    if _sys.platform == 'win32':
        num_workers = 0

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(num_workers > 0),
        drop_last=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(num_workers > 0),
    )
    return train_loader, test_loader
