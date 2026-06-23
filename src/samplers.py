"""
Tempered Nonextensive SMLD - Samplers
Implements TSMLD and TNSBG sampling algorithms
"""

import math
import torch
import numpy as np
from typing import Optional, Callable, Union, List, Tuple, Any
from tqdm import tqdm

from tsallis_distributions import TsallisDistribution
from noise_generators import TsallisGaussianNoiseGenerator

class LangevinSampler:
    """
    Base Langevin dynamics sampler for SMLD
    """
    
    def __init__(
        self,
        score_fn: Callable,
        base_step_size: float = 2e-5,
        D0: float = 0.5,
        device: torch.device = torch.device('cpu'),
        step_scaling: str = 'sigma_ratio_squared',
        prediction_target: str = 'score',
        tsallis_dist: Optional[Any] = None,

        update_clip_enabled: bool = False,
        update_clip_rms: float = 0.1,  

        dynamic_thresh_enabled: bool = False,
        dynamic_thresh_quantile: float = 0.995,  
        dynamic_thresh_at_level_end: bool = True,  

        langevin_clamp_enabled: bool = False,
        langevin_clamp_min: float = 0.0,
        langevin_clamp_max: float = 1.0,
        langevin_clamp_mode: str = 'every_step',  
    ):
        """
        Initialize Langevin sampler

        Args:
            score_fn: Model function (predicts score or unconditional ψ depending on prediction_target)
            base_step_size: Base Langevin step size η from reference implementation
            D0: Diffusion coefficient used in stochastic term
            device: Device for computations
            step_scaling: Strategy for scaling per-level step sizes
            prediction_target: 'score' or 'unconditional' - what the model predicts
            tsallis_dist: TsallisDistribution instance (not required currently)
            update_clip_enabled: Enable RMS-based update clipping (prevents extreme Δx)
            update_clip_rms: RMS threshold for update clipping (e.g., 0.05-0.1 for [-1,1] range)
            dynamic_thresh_enabled: Enable dynamic thresholding on x̂₀
            dynamic_thresh_quantile: Quantile for dynamic thresholding (0.995 or 0.999)
            dynamic_thresh_at_level_end: Apply dynamic thresholding at end of each noise level
            langevin_clamp_enabled: Enable clamping x to valid pixel range during sampling
            langevin_clamp_min: Minimum value for clamping (0.0 for [0,1] range)
            langevin_clamp_max: Maximum value for clamping (1.0 for [0,1] range)
            langevin_clamp_mode: When to apply clamp:
                - 'every_step': clamp after every Langevin step
                - 'level_end': clamp only at the end of each noise level
                - 'last_30pct': clamp only in the last 30% of noise levels (every step)
                - 'hybrid': 'level_end' for first 70%, 'every_step' for last 30%
        """
        self.score_fn = score_fn
        self.base_step_size = base_step_size
        self.D0 = D0
        self.device = device
        self.step_scaling = step_scaling
        self.prediction_target = prediction_target
        self.tsallis_dist = tsallis_dist

        self.update_clip_enabled = update_clip_enabled
        self.update_clip_rms = update_clip_rms

        self.dynamic_thresh_enabled = dynamic_thresh_enabled
        self.dynamic_thresh_quantile = dynamic_thresh_quantile
        self.dynamic_thresh_at_level_end = dynamic_thresh_at_level_end

        self.langevin_clamp_enabled = langevin_clamp_enabled
        self.langevin_clamp_min = langevin_clamp_min
        self.langevin_clamp_max = langevin_clamp_max
        self.langevin_clamp_mode = langevin_clamp_mode
    
    def compute_step_size(self, sigma: float, sigma_min: float, sigma_max: float = None) -> float:
        """
        Compute annealed step size γ_j using configured scaling

        Args:
            sigma: Current noise level σ_j
            sigma_min: Smallest noise level σ_L (last in schedule)
            sigma_max: Largest noise level (first in schedule, used for some scaling strategies)

        Returns:
            Annealed step size γ_j

        Available strategies:
            - 'sigma_ratio_squared': γ = η × (σ/σ_min)²  [Original Yang Song, NCSNv2]
            - 'sigma_ratio_linear': γ = η × (σ/σ_min)    [NEW: without square]
            - 'sigma_inverse_squared': γ = η × (σ_max/σ)²
            - 'sigma_inverse_linear': γ = η × (σ_max/σ)  [NEW]
            - 'constant': γ = η                          [NEW: no scaling]
            - 'tsmld_hybrid': Hybrid strategy for TSMLD
        """
        eps = 1e-12

        if self.step_scaling == 'sigma_ratio_squared':

            return self.base_step_size * (sigma / (sigma_min + eps)) ** 2

        elif self.step_scaling == 'sigma_ratio_linear':

            return self.base_step_size * (sigma / (sigma_min + eps))

        elif self.step_scaling == 'sigma_inverse_squared':

            if sigma_max is None:
                raise ValueError("sigma_max is required for sigma_inverse_squared scaling")
            return self.base_step_size * ((sigma_max + eps) / (sigma + eps)) ** 2

        elif self.step_scaling == 'sigma_inverse_linear':

            if sigma_max is None:
                raise ValueError("sigma_max is required for sigma_inverse_linear scaling")
            return self.base_step_size * ((sigma_max + eps) / (sigma + eps))

        elif self.step_scaling == 'tsmld_hybrid':

            if sigma < 0.1:
                return self.base_step_size * 10.0
            else:
                return self.base_step_size * (sigma / (sigma_min + eps)) ** 2

        elif self.step_scaling == 'constant' or self.step_scaling == 'none':

            return self.base_step_size

        else:
            raise ValueError(f"Unknown step scaling strategy: {self.step_scaling}")
    
    def langevin_step(
        self,
        x: torch.Tensor,
        sigma: float,
        q: float,
        gamma: Optional[float] = None
    ) -> torch.Tensor:
        """
        Single Langevin dynamics step

        X_{t+1} = X_t + γ_j s_θ(X_t, σ_j, q_j) + √(2 γ_j D₀) ξ
        where ξ ~ N(0, I) and γ_j follows the reference annealing schedule.

        IMPORTANT: ξ ~ N(0, I) is standard Gaussian noise, NOT q-Gaussian!
        - Training uses q-Gaussian noise for data perturbation
        - Sampling uses standard Gaussian in Langevin dynamics

        Supports two modes:
        - prediction_target='score': model directly outputs score
        - prediction_target='unconditional': model outputs ψ_q(ε), convert to score by dividing by σ

        Args:
            x: Current state
            sigma: Noise scale
            q: Nonextensivity parameter
            gamma: Step size (computed from sigma if not provided)

        Returns:
            Updated state
        """
        if gamma is None:
            raise ValueError("gamma must be provided explicitly for Langevin updates")

        with torch.no_grad():
            model_output = self.score_fn(x, sigma, q)

            if self.prediction_target == 'unconditional':

                if isinstance(sigma, torch.Tensor):
                    if sigma.dim() == 0:
                        sigma_expand = sigma.view(1, 1, 1, 1)
                    else:
                        batch_size = sigma.shape[0]
                        sigma_expand = sigma.view(batch_size, 1, 1, 1)
                else:

                    sigma_expand = sigma

                score = model_output / sigma_expand
            else:

                score = model_output

        noise = torch.randn_like(x, device=x.device)  
        noise_scale = math.sqrt(2.0 * gamma * self.D0)
        delta = gamma * self.D0 * score + noise_scale * noise

        if self.update_clip_enabled:
            delta = self._rms_clip(delta, self.update_clip_rms)

        x_new = x + delta

        return x_new

    def _rms_clip(self, delta: torch.Tensor, threshold: float) -> torch.Tensor:
        """
        RMS-based update clipping: scale delta so that RMS <= threshold

        Args:
            delta: Update tensor [B, C, H, W]
            threshold: Maximum RMS value

        Returns:
            Clipped delta tensor
        """

        rms = delta.pow(2).mean(dim=(1, 2, 3), keepdim=True).sqrt()  

        scale = torch.minimum(torch.ones_like(rms), threshold / (rms + 1e-12))
        return delta * scale

    def _dynamic_threshold(self, x0_hat: torch.Tensor, quantile: float = 0.995) -> torch.Tensor:
        """
        Dynamic thresholding: clip x̂₀ using quantile-based threshold

        For each sample, compute s = quantile(|x̂₀|, p), then:
        x̂₀_thr = clip(x̂₀, -s, s) / s

        This pulls extreme values back to [-1, 1] range.

        Args:
            x0_hat: Denoised estimate [B, C, H, W]
            quantile: Quantile for threshold (e.g., 0.995 or 0.999)

        Returns:
            Thresholded x̂₀
        """
        batch_size = x0_hat.shape[0]

        abs_flat = x0_hat.abs().flatten(1)  
        s = torch.quantile(abs_flat, quantile, dim=1).view(batch_size, 1, 1, 1)  

        s = torch.maximum(s, torch.ones_like(s))

        x0_hat_thr = torch.clamp(x0_hat, -s, s) / s
        return x0_hat_thr

    def _compute_x0_hat(self, x: torch.Tensor, score: torch.Tensor, sigma: float) -> torch.Tensor:
        """
        Compute denoised estimate x̂₀ using Tweedie's formula (VE/SMLD style)

        x̂₀ ≈ x + σ² * score

        Args:
            x: Current noisy sample
            score: Score function output
            sigma: Current noise level

        Returns:
            Denoised estimate x̂₀
        """
        return x + (sigma ** 2) * score

    def _clamp_x(self, x: torch.Tensor) -> torch.Tensor:
        """
        Clamp x to valid pixel range [langevin_clamp_min, langevin_clamp_max]

        Args:
            x: Current sample tensor

        Returns:
            Clamped tensor
        """
        return torch.clamp(x, self.langevin_clamp_min, self.langevin_clamp_max)

    def _should_clamp(self, level_idx: int, num_levels: int, is_level_end: bool) -> bool:
        """
        Determine whether to apply clamp based on mode and current position

        Args:
            level_idx: Current noise level index (0 = highest σ)
            num_levels: Total number of noise levels
            is_level_end: Whether this is the last step of the current level

        Returns:
            True if clamp should be applied
        """
        if not self.langevin_clamp_enabled:
            return False

        mode = self.langevin_clamp_mode
        last_30pct_start = int(0.7 * num_levels)

        if mode == 'every_step':
            return True
        elif mode == 'level_end':
            return is_level_end
        elif mode == 'last_30pct':

            return level_idx >= last_30pct_start
        elif mode == 'hybrid':

            if level_idx >= last_30pct_start:
                return True  
            else:
                return is_level_end  
        else:
            return False

class TSMLDSampler(LangevinSampler):
    """
    Sampler for TSMLD (fixed q) algorithm
    """

    def __init__(
        self,
        score_fn: Callable,
        q0: float = 1.0,
        base_step_size: float = 2e-5,
        D0: float = 0.5,
        device: torch.device = torch.device('cpu'),
        step_scaling: str = 'sigma_ratio_squared',
        prediction_target: str = 'score',
        tsallis_dist: Optional[Any] = None,

        update_clip_enabled: bool = False,
        update_clip_rms: float = 0.1,

        dynamic_thresh_enabled: bool = False,
        dynamic_thresh_quantile: float = 0.995,
        dynamic_thresh_at_level_end: bool = True,

        langevin_clamp_enabled: bool = False,
        langevin_clamp_min: float = 0.0,
        langevin_clamp_max: float = 1.0,
        langevin_clamp_mode: str = 'every_step',
    ):
        """
        Initialize TSMLD sampler

        Args:
            score_fn: Model function (predicts score or unconditional ψ)
            q0: Fixed nonextensivity parameter
            base_step_size: Base Langevin step size η
            D0: Diffusion coefficient
            device: Device for computations
            step_scaling: Step size scaling strategy
            prediction_target: 'score' or 'unconditional'
            tsallis_dist: TsallisDistribution instance (not required currently)
            update_clip_enabled: Enable RMS-based update clipping
            update_clip_rms: RMS threshold for update clipping
            dynamic_thresh_enabled: Enable dynamic thresholding on x̂₀
            dynamic_thresh_quantile: Quantile for dynamic thresholding
            dynamic_thresh_at_level_end: Apply dynamic thresholding at end of each noise level
            langevin_clamp_enabled: Enable clamping x to valid pixel range
            langevin_clamp_min: Minimum value for clamping
            langevin_clamp_max: Maximum value for clamping
            langevin_clamp_mode: When to apply clamp ('every_step', 'level_end', 'last_30pct', 'hybrid')
        """
        super().__init__(
            score_fn, base_step_size, D0, device, step_scaling, prediction_target, tsallis_dist,
            update_clip_enabled, update_clip_rms,
            dynamic_thresh_enabled, dynamic_thresh_quantile, dynamic_thresh_at_level_end,
            langevin_clamp_enabled, langevin_clamp_min, langevin_clamp_max, langevin_clamp_mode
        )
        self.q0 = q0

    def _get_score(self, x: torch.Tensor, sigma: float) -> torch.Tensor:
        """Get score from model output"""
        with torch.no_grad():
            model_output = self.score_fn(x, sigma, self.q0)
            if self.prediction_target == 'unconditional':
                return model_output / sigma
            return model_output

    def sample(
        self,
        x_init: torch.Tensor,
        sigma_schedule: List[float],
        num_steps_per_level: int = 200,
        verbose: bool = True,
        denoise: bool = True
    ) -> torch.Tensor:
        """
        Generate samples using TSMLD algorithm

        Args:
            x_init: Initial state (typically random noise)
            sigma_schedule: List of noise scales (high to low)
            num_steps_per_level: Number of Langevin steps per noise level
            verbose: Show progress bar
            denoise: Apply final denoising step using Tweedie's formula

        Returns:
            Generated samples
        """
        x = x_init.to(self.device)
        sigma_min = sigma_schedule[-1]
        sigma_max = sigma_schedule[0]
        num_levels = len(sigma_schedule)

        iterator = enumerate(sigma_schedule)
        if verbose:
            iterator = tqdm(iterator, total=len(sigma_schedule), desc="TSMLD Sampling")

        for level_idx, sigma in iterator:

            gamma = self.compute_step_size(sigma, sigma_min, sigma_max)
            for step in range(num_steps_per_level):
                x = self.langevin_step(x, sigma, self.q0, gamma=gamma)

                is_level_end = (step == num_steps_per_level - 1)
                if self._should_clamp(level_idx, num_levels, is_level_end=False):
                    x = self._clamp_x(x)

            if self._should_clamp(level_idx, num_levels, is_level_end=True):
                x = self._clamp_x(x)

            if self.dynamic_thresh_enabled and self.dynamic_thresh_at_level_end:

                if level_idx < int(0.5 * num_levels):
                    with torch.no_grad():
                        score = self._get_score(x, sigma)
                        x0_hat = self._compute_x0_hat(x, score, sigma)
                        x0_hat_thr = self._dynamic_threshold(x0_hat, self.dynamic_thresh_quantile)

                        x = x0_hat_thr + sigma * torch.randn_like(x)

        if denoise:
            with torch.no_grad():
                score = self._get_score(x, sigma_min)
                x = self._compute_x0_hat(x, score, sigma_min)

                if self.dynamic_thresh_enabled:
                    x = self._dynamic_threshold(x, self.dynamic_thresh_quantile)

            if verbose:
                print(f"\nApplied Tweedie's denoising: σ_min={sigma_min:.4f}, q={self.q0:.3f}")

        return x

class TNSBGSampler(LangevinSampler):
    """
    Sampler for TNSBG (tempered q(σ)) algorithm
    """

    def __init__(
        self,
        score_fn: Callable,
        sigma_min: float,
        sigma_max: float,
        lambda_param: float = 0.6,
        kappa: float = 0.9,
        base_step_size: float = 2e-5,
        D0: float = 0.5,
        device: torch.device = torch.device('cpu'),
        step_scaling: str = 'sigma_ratio_squared',
        prediction_target: str = 'score',
        tsallis_dist_instance: Optional[Any] = None,

        update_clip_enabled: bool = False,
        update_clip_rms: float = 0.1,

        dynamic_thresh_enabled: bool = False,
        dynamic_thresh_quantile: float = 0.995,
        dynamic_thresh_at_level_end: bool = True,

        langevin_clamp_enabled: bool = False,
        langevin_clamp_min: float = 0.0,
        langevin_clamp_max: float = 1.0,
        langevin_clamp_mode: str = 'every_step',
    ):
        """
        Initialize TNSBG sampler

        Args:
            score_fn: Model function (predicts score or unconditional ψ)
            sigma_min: Minimum noise scale
            sigma_max: Maximum noise scale
            lambda_param: q-schedule strength
            kappa: q-schedule shape
            base_step_size: Base Langevin step size η
            D0: Diffusion coefficient
            device: Device for computations
            step_scaling: Strategy for per-level step scaling
            prediction_target: 'score' or 'unconditional'
            tsallis_dist_instance: External TsallisDistribution instance (optional)
            update_clip_enabled: Enable RMS-based update clipping
            update_clip_rms: RMS threshold for update clipping
            dynamic_thresh_enabled: Enable dynamic thresholding on x̂₀
            dynamic_thresh_quantile: Quantile for dynamic thresholding
            dynamic_thresh_at_level_end: Apply dynamic thresholding at end of each noise level
            langevin_clamp_enabled: Enable clamping x to valid pixel range
            langevin_clamp_min: Minimum value for clamping
            langevin_clamp_max: Maximum value for clamping
            langevin_clamp_mode: When to apply clamp ('every_step', 'level_end', 'last_30pct', 'hybrid')
        """

        if tsallis_dist_instance is not None:
            self.tsallis_dist = tsallis_dist_instance
        else:
            self.tsallis_dist = TsallisDistribution()

        super().__init__(
            score_fn, base_step_size, D0, device, step_scaling, prediction_target, self.tsallis_dist,
            update_clip_enabled, update_clip_rms,
            dynamic_thresh_enabled, dynamic_thresh_quantile, dynamic_thresh_at_level_end,
            langevin_clamp_enabled, langevin_clamp_min, langevin_clamp_max, langevin_clamp_mode
        )
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.lambda_param = lambda_param
        self.kappa = kappa

    def compute_q(self, sigma: float) -> float:
        """
        Compute q value for given sigma using tempered schedule

        Args:
            sigma: Noise scale

        Returns:
            Corresponding q value
        """
        sigma_tensor = torch.tensor([sigma], device=self.device)
        q_tensor = self.tsallis_dist.q_schedule(
            sigma_tensor, self.sigma_min, self.sigma_max,
            self.lambda_param, self.kappa
        )
        return q_tensor.item()

    def _get_score(self, x: torch.Tensor, sigma: float, q: float) -> torch.Tensor:
        """Get score from model output"""
        with torch.no_grad():
            model_output = self.score_fn(x, sigma, q)
            if self.prediction_target == 'unconditional':
                return model_output / sigma
            return model_output

    def sample(
        self,
        x_init: torch.Tensor,
        sigma_schedule: List[float],
        num_steps_per_level: int = 200,
        verbose: bool = True,
        denoise: bool = True
    ) -> torch.Tensor:
        """
        Generate samples using TNSBG algorithm

        Args:
            x_init: Initial state (typically random noise)
            sigma_schedule: List of noise scales (high to low)
            num_steps_per_level: Number of Langevin steps per noise level
            verbose: Show progress bar
            denoise: Apply final denoising step using Tweedie's formula

        Returns:
            Generated samples
        """
        x = x_init.to(self.device)
        sigma_min = sigma_schedule[-1]
        sigma_max = sigma_schedule[0]
        num_levels = len(sigma_schedule)

        iterator = enumerate(sigma_schedule)
        if verbose:
            iterator = tqdm(iterator, total=len(sigma_schedule), desc="TNSBG Sampling")

        for level_idx, sigma in iterator:

            q = self.compute_q(sigma)

            gamma = self.compute_step_size(sigma, sigma_min, sigma_max)
            for step in range(num_steps_per_level):
                x = self.langevin_step(x, sigma, q, gamma=gamma)

                is_level_end = (step == num_steps_per_level - 1)
                if self._should_clamp(level_idx, num_levels, is_level_end=False):
                    x = self._clamp_x(x)

            if self._should_clamp(level_idx, num_levels, is_level_end=True):
                x = self._clamp_x(x)

            if self.dynamic_thresh_enabled and self.dynamic_thresh_at_level_end:
                if level_idx < int(0.5 * num_levels):
                    with torch.no_grad():
                        score = self._get_score(x, sigma, q)
                        x0_hat = self._compute_x0_hat(x, score, sigma)
                        x0_hat_thr = self._dynamic_threshold(x0_hat, self.dynamic_thresh_quantile)

                        x = x0_hat_thr + sigma * torch.randn_like(x)

            if verbose:
                iterator.set_postfix({'sigma': f'{sigma:.4f}', 'q': f'{q:.3f}'})

        if denoise:
            q_min = self.compute_q(sigma_min)
            with torch.no_grad():
                score = self._get_score(x, sigma_min, q_min)
                x = self._compute_x0_hat(x, score, sigma_min)

                if self.dynamic_thresh_enabled:
                    x = self._dynamic_threshold(x, self.dynamic_thresh_quantile)

            if verbose:
                print(f"\nApplied Tweedie's denoising: σ_min={sigma_min:.4f}, q={q_min:.3f}")

        return x

class AnnealedSampler:
    """
    Annealed sampling with multiple noise levels
    """
    
    def __init__(
        self,
        sampler: Union[TSMLDSampler, TNSBGSampler],
        num_levels: int,
        sigma_min: float,
        sigma_max: float
    ):
        """
        Initialize annealed sampler
        
        Args:
            sampler: TSMLD or TNSBG sampler
            num_levels: Number of noise levels
            sigma_min: Minimum noise scale
            sigma_max: Maximum noise scale
        """
        self.sampler = sampler
        self.num_levels = num_levels
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        

        self.sigma_schedule = self._create_sigma_schedule()
    
    def _create_sigma_schedule(self) -> List[float]:
        """
        Create log-spaced sigma schedule from high to low
        
        Returns:
            List of sigma values
        """
        log_sigma_min = np.log(self.sigma_min)
        log_sigma_max = np.log(self.sigma_max)
        log_sigmas = np.linspace(log_sigma_max, log_sigma_min, self.num_levels)
        sigmas = np.exp(log_sigmas).tolist()
        return sigmas
    
    def sample_batch(
        self,
        batch_size: int,
        shape: Tuple[int, ...],
        num_steps_per_level: int = 200,
        verbose: bool = True,
        denoise: bool = True,
        init_method: str = 'tsallis',
        chaotic_burnin: int = 1000,
        chaotic_d: int = 8,
        chaotic_l: int = 2,
        chaotic_c: int = 1,
        use_deterministic_seed: bool = False
    ) -> torch.Tensor:
        """
        Sample a batch of images using Element-wise GSM for initialization

        Initialization: Element-wise Tsallis Gaussian × sigma_max (matching the q at sigma_max)
        Langevin noise: standard Gaussian

        Args:
            batch_size: Number of samples to generate
            shape: Shape of each sample (C, H, W)
            num_steps_per_level: Langevin steps per noise level
            verbose: Show progress
            denoise: Apply Tweedie's final denoising step
            init_method: 'tsallis' (use q-Gaussian matching sigma_max) or 'gaussian' (standard Gaussian)
            chaotic_burnin: Deprecated, kept for compatibility (ignored)
            chaotic_d: Deprecated, kept for compatibility (ignored)
            chaotic_l: Deprecated, kept for compatibility (ignored)
            chaotic_c: Deprecated, kept for compatibility (ignored)
            use_deterministic_seed: Deprecated, kept for compatibility (ignored)

        Returns:
            Batch of generated samples
        """
        if init_method == 'tsallis':

            if isinstance(self.sampler, TSMLDSampler):
                q_init = self.sampler.q0
            elif isinstance(self.sampler, TNSBGSampler):
                q_init = self.sampler.compute_q(self.sigma_max)
            else:
                q_init = 1.0  

            noise_gen = TsallisGaussianNoiseGenerator()

            if abs(q_init - 1.0) < 1e-6:

                x_init = self.sigma_max * torch.randn(batch_size, *shape, device=self.sampler.device)
            else:
                tsallis_noise = noise_gen.sample_noise(
                    (batch_size, *shape), q=q_init, device=self.sampler.device
                )
                x_init = self.sigma_max * tsallis_noise

            if verbose:
                print(f"Initialization: Tsallis Gaussian with q={q_init:.3f}, scaled by σ_max={self.sigma_max:.4f}")
        else:

            x_init = self.sigma_max * torch.randn(batch_size, *shape, device=self.sampler.device)
            if verbose:
                print(f"Initialization: Standard Gaussian, scaled by σ_max={self.sigma_max:.4f}")

        samples = self.sampler.sample(
            x_init, self.sigma_schedule,
            num_steps_per_level, verbose,
            denoise=denoise
        )

        return samples

def test_samplers():
    """Test the sampling algorithms"""
    print("Testing Samplers")
    print("-" * 40)
    

    def mock_score_fn(x, sigma, q):

        return -x / (1 + sigma ** 2)
    
    device = torch.device('cpu')
    batch_size = 2
    shape = (3, 32, 32)
    

    print("Testing TSMLD Sampler:")
    tsmld_sampler = TSMLDSampler(
        score_fn=mock_score_fn,
        q0=1.3,
        device=device
    )
    
    annealed_tsmld = AnnealedSampler(
        tsmld_sampler,
        num_levels=5,  
        sigma_min=0.01,
        sigma_max=1.0
    )
    
    samples_tsmld = annealed_tsmld.sample_batch(
        batch_size, shape,
        num_steps_per_level=10,  
        verbose=False
    )
    print(f"  Output shape: {samples_tsmld.shape}")
    print(f"  Output range: [{samples_tsmld.min():.3f}, {samples_tsmld.max():.3f}]")
    print()
    

    print("Testing TNSBG Sampler:")
    tnsbg_sampler = TNSBGSampler(
        score_fn=mock_score_fn,
        sigma_min=0.01,
        sigma_max=1.0,
        device=device
    )
    
    annealed_tnsbg = AnnealedSampler(
        tnsbg_sampler,
        num_levels=5,  
        sigma_min=0.01,
        sigma_max=1.0
    )
    
    samples_tnsbg = annealed_tnsbg.sample_batch(
        batch_size, shape,
        num_steps_per_level=10,  
        verbose=False
    )
    print(f"  Output shape: {samples_tnsbg.shape}")
    print(f"  Output range: [{samples_tnsbg.min():.3f}, {samples_tnsbg.max():.3f}]")
    

    print("\nTNSBG q-schedule:")
    for sigma in annealed_tnsbg.sigma_schedule:
        q = tnsbg_sampler.compute_q(sigma)
        print(f"  σ={sigma:.4f}: q={q:.3f}")

if __name__ == "__main__":
    test_samplers()
