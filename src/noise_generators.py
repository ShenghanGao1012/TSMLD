"""
Tsallis Gaussian Noise Generator - Element-wise Gaussian Scale Mixture (GSM)

Implements Algorithm 1 from TSNG paper:
    Sampling Element-wise Tsallis Gaussian via Gaussian Scale Mixture

For each data point X_i, to generate noisy version X_{i,j} = X_i + σ_j ε:
    1. Compute ν ← (3-q)/(q-1)
    2. For each pixel k = 1,...,m:
       - Sample U^(k) ~ χ²_ν
       - Set S^(k) ← √(ν/U^(k))
    3. Sample standard Gaussian field Z ~ N(0, I_m)
    4. Reshape Z and S to (C, H, W)
    5. Compute ε ← S ⊙ Z (element-wise product)

This gives each pixel independent Tsallis Gaussian noise with parameter q.
"""

import torch
import numpy as np
from typing import Union, Tuple, Optional

class TsallisGaussianNoiseGenerator:
    """
    Generate Tsallis Gaussian noise using Element-wise Gaussian Scale Mixture (Algorithm 1)

    This is the NEW and ONLY method for generating Tsallis Gaussian noise.
    """

    def __init__(self, epsilon: float = 1e-12):
        """
        Initialize Tsallis Gaussian noise generator

        Args:
            epsilon: Small value for numerical stability
        """
        self.epsilon = epsilon

    def sample_noise(
        self,
        shape: Tuple[int, ...],
        q: Union[float, torch.Tensor],
        device: torch.device = torch.device('cpu'),
        dtype: torch.dtype = torch.float32
    ) -> torch.Tensor:
        """
        Sample Tsallis Gaussian noise using element-wise GSM (Algorithm 1)

        For q = 1: Returns standard Gaussian N(0, I)
        For q ∈ (1, 3): Returns element-wise Tsallis Gaussian via GSM

        Args:
            shape: Shape of noise tensor (B, C, H, W) or (C, H, W)
            q: Nonextensivity parameter (scalar or tensor)
            device: Device for computation
            dtype: Data type

        Returns:
            Noise tensor of shape `shape`
        """

        if isinstance(q, (int, float)):
            q_val = float(q)

            if abs(q_val - 1.0) < self.epsilon:
                return torch.randn(shape, device=device, dtype=dtype)

            if q_val <= 1.0 or q_val >= 3.0:
                raise ValueError(f"q must be in (1, 3), got {q_val}")

            nu = (3.0 - q_val) / (q_val - 1.0)

            total_elements = int(np.prod(shape))

            alpha = torch.full((total_elements,), nu / 2, device=device, dtype=dtype)
            U = torch._standard_gamma(alpha) * 2.0  

            S = torch.sqrt(nu / (U + self.epsilon))  

            Z = torch.randn(total_elements, device=device, dtype=dtype)  

            epsilon = S * Z  

            epsilon = epsilon.reshape(shape)

            return epsilon

        else:

            if len(shape) != 4:
                raise ValueError(f"For tensor q, shape must be (B, C, H, W), got {shape}")

            batch_size = shape[0]
            q_tensor = q.to(device=device, dtype=dtype)

            if q_tensor.shape[0] != batch_size:
                raise ValueError(f"q tensor size {q_tensor.shape[0]} != batch size {batch_size}")

            noise_list = []
            for i in range(batch_size):
                q_i = q_tensor[i].item()
                noise_i = self.sample_noise(shape[1:], q_i, device, dtype)
                noise_list.append(noise_i)

            return torch.stack(noise_list, dim=0)

class TsallisGaussianBatchSampler:
    """
    Batch sampler for Tsallis Gaussian noise using element-wise GSM

    Convenience wrapper for generating batches of Tsallis Gaussian noise.
    """

    def __init__(self, generator: Optional[TsallisGaussianNoiseGenerator] = None):
        """
        Initialize batch sampler

        Args:
            generator: TsallisGaussianNoiseGenerator instance (creates new if None)
        """
        self.generator = generator if generator is not None else TsallisGaussianNoiseGenerator()

    def sample_batch(
        self,
        batch_size: int,
        shape: Tuple[int, ...],
        q: Union[float, torch.Tensor],
        device: torch.device = torch.device('cpu'),
        dtype: torch.dtype = torch.float32
    ) -> torch.Tensor:
        """
        Sample a batch of Tsallis Gaussian noise

        Args:
            batch_size: Number of samples in batch
            shape: Shape of each sample (C, H, W)
            q: Nonextensivity parameter (scalar or tensor of size (batch_size,))
            device: Device for computation
            dtype: Data type

        Returns:
            Batch of noise with shape (batch_size, *shape)
        """
        full_shape = (batch_size,) + tuple(shape)
        return self.generator.sample_noise(full_shape, q, device, dtype)

def test_noise_generator():
    """Test the new Tsallis Gaussian noise generator"""
    print("=" * 80)
    print("Testing Tsallis Gaussian Noise Generator (Element-wise GSM)")
    print("=" * 80)

    generator = TsallisGaussianNoiseGenerator()
    sampler = TsallisGaussianBatchSampler(generator)

    batch_size = 4
    shape = (3, 32, 32)
    device = torch.device('cpu')

    print("\nTest 1: Standard Gaussian (q=1.0)")
    print("-" * 80)
    noise_gaussian = sampler.sample_batch(batch_size, shape, q=1.0, device=device)
    print(f"Shape: {noise_gaussian.shape}")
    print(f"Mean: {noise_gaussian.mean():.6f} (expected ≈ 0)")
    print(f"Std:  {noise_gaussian.std():.6f} (expected ≈ 1)")

    print("\nTest 2: Tsallis Gaussian (q=1.5)")
    print("-" * 80)
    noise_q15 = sampler.sample_batch(batch_size, shape, q=1.5, device=device)
    print(f"Shape: {noise_q15.shape}")
    print(f"Mean: {noise_q15.mean():.6f}")
    print(f"Std:  {noise_q15.std():.6f}")
    print(f"Max:  {noise_q15.max():.6f}")
    print(f"Min:  {noise_q15.min():.6f}")

    print("\nTest 3: Heavy-tailed (q=2.0)")
    print("-" * 80)
    noise_q20 = sampler.sample_batch(batch_size, shape, q=2.0, device=device)
    print(f"Shape: {noise_q20.shape}")
    print(f"Mean: {noise_q20.mean():.6f}")
    print(f"Std:  {noise_q20.std():.6f}")
    print(f"Max:  {noise_q20.max():.6f}")
    print(f"Min:  {noise_q20.min():.6f}")
    print(f"(Heavy tail: larger max/min than q=1.5)")

    print("\nTest 4: Batch with different q values")
    print("-" * 80)
    q_values = torch.tensor([1.1, 1.3, 1.5, 1.7])
    noise_varied = sampler.sample_batch(batch_size, shape, q=q_values, device=device)
    print(f"Shape: {noise_varied.shape}")
    for i, q_val in enumerate(q_values):
        print(f"  Sample {i} (q={q_val:.1f}): "
              f"mean={noise_varied[i].mean():.4f}, "
              f"std={noise_varied[i].std():.4f}, "
              f"max={noise_varied[i].max():.4f}")

    print("\n" + "=" * 80)
    print("✓ All tests completed!")
    print("=" * 80)

if __name__ == "__main__":
    test_noise_generator()
