"""
Tempered Nonextensive SMLD - Tsallis Distributions
Implements Tsallis distribution and teaching score computations
"""

import torch
from typing import Optional, Union

class TsallisDistribution:
    """
    Tsallis distribution and related computations for TSMLD/TNSBG
    """
    
    def __init__(self, epsilon: float = 1e-12, score_clip: Optional[float] = None):
        """
        Initialize Tsallis distribution

        Args:
            epsilon: Small value for numerical stability
            score_clip: Deprecated. Maintained for backward compatibility (no clipping applied).
        """
        self.epsilon = epsilon
        self.score_clip = score_clip

    def unconditional_target(
        self,
        x_tilde: torch.Tensor,
        x_clean: torch.Tensor,
        sigma: Union[float, torch.Tensor],
        q: Union[float, torch.Tensor]
    ) -> torch.Tensor:
        """
        Compute the unconditional teaching target ψ_q(ε)

        The network learns the noise-level-independent part:
        ψ_q(ε) = -2ε / [(3-q) + (q-1)ε²]

        where ε = (x̃ - x) / σ (element-wise normalized noise)

        The full score is then: ∇log q(x̃|x) = ψ_q(ε) / σ

        **PIXEL-WISE INDEPENDENT** formulation:
        For each pixel i: ψ_q(ε_i) = -2ε_i / [(3-q) + (q-1)ε_i²]

        Args:
            x_tilde: Perturbed samples (B, C, H, W)
            x_clean: Clean samples (B, C, H, W)
            sigma: Noise scale(s) (B,) or scalar
            q: Nonextensivity parameter(s) (B,) or scalar

        Returns:
            Unconditional target ψ_q(ε) (B, C, H, W)
        """

        diff = x_tilde - x_clean  
        batch_size = diff.shape[0]

        def _prepare(param):
            if isinstance(param, (int, float)):
                param = torch.tensor([param], device=diff.device, dtype=diff.dtype)
            param = param.to(device=diff.device, dtype=diff.dtype)
            if param.dim() == 0:
                param = param.view(1)
            if param.shape[0] == 1 and batch_size > 1:
                param = param.expand(batch_size)
            if param.shape[0] != batch_size:
                param = param.view(batch_size)
            return param

        sigma = _prepare(sigma)  
        q = _prepare(q)          

        sigma_expand = sigma.view(batch_size, 1, 1, 1)  
        epsilon = diff / sigma_expand  

        epsilon_sq = epsilon ** 2  

        q_expand = q.view(batch_size, 1, 1, 1)  

        denominator = (3.0 - q_expand) + (q_expand - 1.0) * epsilon_sq
        denominator = denominator + self.epsilon  

        psi = -2.0 * epsilon / denominator  

        return psi

    def teaching_score(
        self,
        x_tilde: torch.Tensor,
        x_clean: torch.Tensor,
        sigma: Union[float, torch.Tensor],
        q: Union[float, torch.Tensor]
    ) -> torch.Tensor:
        """
        Compute the teaching score (analytic score of perturbation kernel)

        **PIXEL-WISE INDEPENDENT Tsallis Gaussian** (Updated):
        Each pixel follows independent 1D Tsallis Gaussian:
        g_q(z_i) = C_q × [1 + (q-1)/(3-q) × z_i²]^(1/(1-q))

        Score for pixel i:
        ∇log g_q(z_i) = -2z_i / [(3-q) + (q-1)z_i²]

        For noisy data x̃_i = x_i + σz_i:
        score_i = -2(x̃_i - x_i) / [σ²(3-q) + (q-1)(x̃_i - x_i)²]

        Note: Denominator is pixel-wise, NOT global norm!

        Args:
            x_tilde: Perturbed samples (batch_size, C, H, W)
            x_clean: Clean samples (batch_size, C, H, W)
            sigma: Noise scale(s)
            q: Nonextensivity parameter(s)

        Returns:
            Teaching score tensor (batch_size, C, H, W)
        """

        diff = x_tilde - x_clean  
        batch_size = diff.shape[0]

        def _prepare(param):
            if isinstance(param, (int, float)):
                param = torch.tensor([param], device=diff.device, dtype=diff.dtype)
            param = param.to(device=diff.device, dtype=diff.dtype)
            if param.dim() == 0:
                param = param.view(1)
            if param.shape[0] == 1 and batch_size > 1:
                param = param.expand(batch_size)
            if param.shape[0] != batch_size:
                param = param.view(batch_size)
            return param

        sigma = _prepare(sigma)  
        q = _prepare(q)          

        sigma_sq = sigma ** 2  

        diff_sq = diff ** 2  

        sigma_sq_expand = sigma_sq.view(batch_size, 1, 1, 1)  
        q_expand = q.view(batch_size, 1, 1, 1)                

        denominator = sigma_sq_expand * (3.0 - q_expand) + (q_expand - 1.0) * diff_sq
        denominator = denominator + self.epsilon  

        score = -2.0 * diff / denominator  

        return score

    def q_log_teaching_score(
        self,
        x_tilde: torch.Tensor,
        x_clean: torch.Tensor,
        sigma: Union[float, torch.Tensor],
        q: Union[float, torch.Tensor]
    ) -> torch.Tensor:
        """
        Compute the q-log teaching score (q-logarithm score of perturbation kernel)

        From TSNG paper Equation 35:
        ∇log_q k_σj = -2Δ / ((3-q)σ_j²)

        This is a LINEAR function of Δ, unlike the standard log-score.
        Used for the auxiliary q-log-score head in dual-head network.

        Args:
            x_tilde: Perturbed samples (batch_size, C, H, W)
            x_clean: Clean samples (batch_size, C, H, W)
            sigma: Noise scale(s)
            q: Nonextensivity parameter(s)

        Returns:
            Q-log teaching score tensor (batch_size, C, H, W)
        """

        diff = x_tilde - x_clean  
        batch_size = diff.shape[0]

        def _prepare(param):
            if isinstance(param, (int, float)):
                param = torch.tensor([param], device=diff.device, dtype=diff.dtype)
            param = param.to(device=diff.device, dtype=diff.dtype)
            if param.dim() == 0:
                param = param.view(1)
            if param.shape[0] == 1 and batch_size > 1:
                param = param.expand(batch_size)
            if param.shape[0] != batch_size:
                param = param.view(batch_size)
            return param

        sigma = _prepare(sigma)  
        q = _prepare(q)          

        sigma_sq = sigma ** 2  

        sigma_sq_expand = sigma_sq.view(batch_size, 1, 1, 1)  
        q_expand = q.view(batch_size, 1, 1, 1)                

        denominator = (3.0 - q_expand) * sigma_sq_expand
        denominator = denominator + self.epsilon  

        q_log_score = -2.0 * diff / denominator  

        return q_log_score

    def q_schedule(
        self,
        sigma: torch.Tensor,
        sigma_min: float,
        sigma_max: float,
        lambda_param: float = 0.6,
        kappa: float = 0.9
    ) -> torch.Tensor:
        """
        Compute tempered q schedule for TNSBG
        
        q_j = 1 + λ * ((σ_max - σ_j) / (σ_max - σ_min))^κ
        
        Args:
            sigma: Noise scales
            sigma_min: Minimum noise scale
            sigma_max: Maximum noise scale
            lambda_param: Schedule strength parameter
            kappa: Schedule shape parameter
        
        Returns:
            q values corresponding to sigma values
        """
        normalized = (sigma_max - sigma) / (sigma_max - sigma_min + self.epsilon)
        q_values = 1 + lambda_param * torch.pow(normalized, kappa)
        return q_values

class DenoisingScoreMatching:
    """
    Denoising score matching loss for TSMLD/TNSBG

    Supports two modes:
    1. Score prediction (default): model predicts score directly
       Loss: ||S_θ(x̃, σ) - ∇log q(x̃|x)||²

    2. Unconditional prediction: model predicts noise-level-independent part ψ_q(ε)
       Loss: ||S_θ(x̃)/σ - ψ_q(ε)/σ||² = ||S_θ(x̃)/σ + 2Δ/[(3-q)σ² + (q-1)Δ²]||²
       where ψ_q(ε) = -2ε/[(3-q) + (q-1)ε²] and score = S_θ(x̃)/σ
    """

    def __init__(
        self,
        tsallis_dist: TsallisDistribution,
        loss_weight_fn: Optional[callable] = None,
        prediction_target: str = 'score'
    ):
        """
        Initialize denoising score matching

        Args:
            tsallis_dist: TsallisDistribution instance
            loss_weight_fn: Optional function to compute loss weights λ(σ)
            prediction_target: 'score' or 'unconditional'
        """
        self.tsallis_dist = tsallis_dist
        self.loss_weight_fn = loss_weight_fn
        self.prediction_target = prediction_target
    
    def compute_loss(
        self,
        model_output: torch.Tensor,
        x_tilde: torch.Tensor,
        x_clean: torch.Tensor,
        sigma: torch.Tensor,
        q: Union[float, torch.Tensor],
        reduction: str = 'mean'
    ) -> torch.Tensor:
        """
        Compute denoising score matching loss

        Supports two modes:
        1. Score prediction: L = E[λ(σ) * ||S_θ(x̃, σ) - ∇log q(x̃|x)||²]
           where ∇log q(x̃|x) = -2Δ / [(3-q)σ² + (q-1)Δ²]

        2. Unconditional prediction: L = E[λ(σ) * ||S_θ(x̃)/σ - ψ_q(ε)/σ||²]
           where ψ_q(ε) = -2ε / [(3-q) + (q-1)ε²]
           Equivalently: L = E[λ(σ) * ||S_θ(x̃)/σ + 2Δ/[(3-q)σ² + (q-1)Δ²]||²]

        Args:
            model_output: Model prediction (score or unconditional ψ, depending on prediction_target)
            x_tilde: Perturbed samples (B, C, H, W)
            x_clean: Clean samples (B, C, H, W)
            sigma: Noise scales (B,)
            q: Nonextensivity parameter(s) (B,) or scalar
            reduction: 'mean', 'sum', or 'none'

        Returns:
            Loss value(s)
        """
        if self.prediction_target == 'unconditional':

            batch_size = x_tilde.shape[0]
            sigma_expand = sigma.view(batch_size, 1, 1, 1)

            predicted_score = model_output / sigma_expand

            teaching_score = self.tsallis_dist.teaching_score(x_tilde, x_clean, sigma, q)

            error = predicted_score - teaching_score
            per_pixel_loss = error ** 2

        else:

            teaching_score = self.tsallis_dist.teaching_score(x_tilde, x_clean, sigma, q)

            error = model_output - teaching_score
            per_pixel_loss = error ** 2

        per_image_loss = 0.5 * per_pixel_loss.sum(dim=[1, 2, 3])

        if self.loss_weight_fn is not None:
            weights = self.loss_weight_fn(sigma)  
            per_image_loss = per_image_loss * weights

        if reduction == 'mean':
            return torch.mean(per_image_loss)
        elif reduction == 'sum':
            return torch.sum(per_image_loss)
        elif reduction == 'none':
            return per_image_loss
        else:
            raise ValueError(f"Unknown reduction: {reduction}")

    def compute_per_sample_loss(
        self,
        model_output: torch.Tensor,
        x_tilde: torch.Tensor,
        x_clean: torch.Tensor,
        sigma: torch.Tensor,
        q: Union[float, torch.Tensor]
    ) -> torch.Tensor:
        """
        Compute per-sample loss (summed over spatial dimensions and channels)

        Args:
            model_output: Model prediction (score or noise) (B, C, H, W)
            x_tilde: Perturbed samples (B, C, H, W)
            x_clean: Clean samples (B, C, H, W)
            sigma: Noise scales (B,)
            q: Nonextensivity parameter(s)

        Returns:
            Per-sample loss (B,) - sum of squared errors over entire image
        """

        per_sample_loss = self.compute_loss(
            model_output, x_tilde, x_clean, sigma, q, reduction='none'
        )  

        return per_sample_loss

class TSMLDLoss(DenoisingScoreMatching):
    """
    Loss function for TSMLD (fixed q)
    """

    def __init__(
        self,
        q0: float = 1.0,
        epsilon: float = 1e-12,
        score_clip: Optional[float] = None,
        loss_weight_fn: Optional[callable] = None,
        prediction_target: str = 'score'
    ):
        """
        Initialize TSMLD loss

        Args:
            q0: Fixed nonextensivity parameter
            epsilon: Numerical stability parameter
            score_clip: Deprecated; kept for backward compatibility (ignored)
            loss_weight_fn: Optional loss weighting function
            prediction_target: 'score' or 'unconditional'
        """
        tsallis_dist = TsallisDistribution(epsilon, score_clip)
        super().__init__(tsallis_dist, loss_weight_fn, prediction_target)
        self.q0 = q0

    def forward(
        self,
        model_score: torch.Tensor,
        x_tilde: torch.Tensor,
        x_clean: torch.Tensor,
        sigma: torch.Tensor,
        reduction: str = 'mean'
    ) -> torch.Tensor:
        """
        Compute TSMLD loss with fixed q
        """
        return self.compute_loss(
            model_score, x_tilde, x_clean, sigma, self.q0, reduction
        )

    def __call__(
        self,
        model_score: torch.Tensor,
        x_tilde: torch.Tensor,
        x_clean: torch.Tensor,
        sigma: torch.Tensor,
        reduction: str = 'mean'
    ) -> torch.Tensor:
        """Make loss callable"""
        return self.forward(model_score, x_tilde, x_clean, sigma, reduction)

    def compute_per_sample_loss(
        self,
        model_score: torch.Tensor,
        x_tilde: torch.Tensor,
        x_clean: torch.Tensor,
        sigma: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute per-sample loss for TSMLD (with fixed q0)

        Returns:
            Per-sample loss (B,)
        """
        return super().compute_per_sample_loss(
            model_score, x_tilde, x_clean, sigma, self.q0
        )

class TNSBGLoss(DenoisingScoreMatching):
    """
    Loss function for TNSBG (tempered q(σ))
    """

    def __init__(
        self,
        sigma_min: float,
        sigma_max: float,
        lambda_param: float = 0.6,
        kappa: float = 0.9,
        epsilon: float = 1e-12,
        score_clip: Optional[float] = None,
        loss_weight_fn: Optional[callable] = None,
        prediction_target: str = 'score'
    ):
        """
        Initialize TNSBG loss

        Args:
            sigma_min: Minimum noise scale
            sigma_max: Maximum noise scale
            lambda_param: q-schedule strength
            kappa: q-schedule shape
            epsilon: Numerical stability parameter
            score_clip: Deprecated; kept for backward compatibility (ignored)
            loss_weight_fn: Optional loss weighting function
            prediction_target: 'score' or 'unconditional'
        """
        tsallis_dist = TsallisDistribution(epsilon, score_clip)
        super().__init__(tsallis_dist, loss_weight_fn, prediction_target)
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.lambda_param = lambda_param
        self.kappa = kappa

    def forward(
        self,
        model_score: torch.Tensor,
        x_tilde: torch.Tensor,
        x_clean: torch.Tensor,
        sigma: torch.Tensor,
        reduction: str = 'mean'
    ) -> torch.Tensor:
        """
        Compute TNSBG loss with tempered q(σ)
        """

        q_values = self.tsallis_dist.q_schedule(
            sigma, self.sigma_min, self.sigma_max,
            self.lambda_param, self.kappa
        )

        return self.compute_loss(
            model_score, x_tilde, x_clean, sigma, q_values, reduction
        )

    def __call__(
        self,
        model_score: torch.Tensor,
        x_tilde: torch.Tensor,
        x_clean: torch.Tensor,
        sigma: torch.Tensor,
        reduction: str = 'mean'
    ) -> torch.Tensor:
        """Make loss callable"""
        return self.forward(model_score, x_tilde, x_clean, sigma, reduction)

    def compute_per_sample_loss(
        self,
        model_score: torch.Tensor,
        x_tilde: torch.Tensor,
        x_clean: torch.Tensor,
        sigma: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute per-sample loss for TNSBG (with adaptive q(σ))

        Returns:
            Per-sample loss (B,)
        """

        q_values = self.tsallis_dist.q_schedule(
            sigma, self.sigma_min, self.sigma_max,
            self.lambda_param, self.kappa
        )

        return super().compute_per_sample_loss(
            model_score, x_tilde, x_clean, sigma, q_values
        )

class SMLDLoss:
    """
    Classic Score Matching with Langevin Dynamics (SMLD) loss

    This is the original NCSN/NCSNv2 formulation with:
    - Standard Gaussian noise (not Tsallis)
    - Score target: -Δ/σ² where Δ = x̃ - x
    - Loss weight: σ² (anneal_power=2)

    Loss: L = E[σ² * ||S_θ(x̃) - (-Δ/σ²)||²]
        = E[σ² * ||S_θ(x̃) + Δ/σ²||²]

    For unconditional mode (prediction_target='unconditional'):
    - Network predicts ψ(ε) = -ε where ε = Δ/σ
    - Score = ψ(ε)/σ = -ε/σ = -Δ/σ²
    - Loss: L = E[σ² * ||S_θ(x̃)/σ + Δ/σ²||²]
    """

    def __init__(
        self,
        epsilon: float = 1e-12,
        loss_weight_fn: Optional[callable] = None,
        prediction_target: str = 'score',
        anneal_power: float = 2.0
    ):
        """
        Initialize SMLD loss

        Args:
            epsilon: Small value for numerical stability
            loss_weight_fn: Optional function to compute loss weights λ(σ)
            prediction_target: 'score' or 'unconditional'
            anneal_power: Power for sigma weighting (default 2.0 = σ²)
        """
        self.epsilon = epsilon
        self.loss_weight_fn = loss_weight_fn
        self.prediction_target = prediction_target
        self.anneal_power = anneal_power

    def gaussian_score(
        self,
        x_tilde: torch.Tensor,
        x_clean: torch.Tensor,
        sigma: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute the score of Gaussian perturbation kernel

        For Gaussian: p(x̃|x) = N(x, σ²I)
        Score: ∇log p(x̃|x) = -Δ/σ² where Δ = x̃ - x

        Args:
            x_tilde: Perturbed samples (B, C, H, W)
            x_clean: Clean samples (B, C, H, W)
            sigma: Noise scales (B,)

        Returns:
            Score tensor (B, C, H, W)
        """
        diff = x_tilde - x_clean  
        batch_size = diff.shape[0]

        sigma_sq = sigma.view(batch_size, 1, 1, 1) ** 2
        score = -diff / (sigma_sq + self.epsilon)

        return score

    def unconditional_target(
        self,
        x_tilde: torch.Tensor,
        x_clean: torch.Tensor,
        sigma: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute the unconditional teaching target ψ(ε) for Gaussian

        For Gaussian: ψ(ε) = -ε where ε = Δ/σ
        Full score: ∇log p(x̃|x) = ψ(ε)/σ = -ε/σ = -Δ/σ²

        Args:
            x_tilde: Perturbed samples (B, C, H, W)
            x_clean: Clean samples (B, C, H, W)
            sigma: Noise scales (B,)

        Returns:
            Unconditional target ψ(ε) = -ε (B, C, H, W)
        """
        diff = x_tilde - x_clean
        batch_size = diff.shape[0]

        sigma_expand = sigma.view(batch_size, 1, 1, 1)
        epsilon = diff / (sigma_expand + self.epsilon)  

        return -epsilon  

    def __call__(
        self,
        model_score: torch.Tensor,
        x_tilde: torch.Tensor,
        x_clean: torch.Tensor,
        sigma: torch.Tensor,
        reduction: str = 'mean'
    ) -> torch.Tensor:
        """
        Compute SMLD loss

        Args:
            model_score: Network output (B, C, H, W)
            x_tilde: Perturbed samples (B, C, H, W)
            x_clean: Clean samples (B, C, H, W)
            sigma: Noise scales (B,)
            reduction: 'mean', 'sum', or 'none'

        Returns:
            Loss value
        """
        batch_size = x_tilde.shape[0]
        sigma_expand = sigma.view(batch_size, 1, 1, 1)

        if self.prediction_target == 'unconditional':

            model_score_converted = model_score / sigma_expand
            teaching_score = self.gaussian_score(x_tilde, x_clean, sigma)
        else:

            model_score_converted = model_score
            teaching_score = self.gaussian_score(x_tilde, x_clean, sigma)

        error = model_score_converted - teaching_score

        loss_per_sample = 0.5 * (error ** 2).sum(dim=[1, 2, 3])

        if self.loss_weight_fn is not None:
            weights = self.loss_weight_fn(sigma)
        else:

            weights = sigma ** self.anneal_power

        weighted_loss = loss_per_sample * weights

        if reduction == 'mean':
            return weighted_loss.mean()
        elif reduction == 'sum':
            return weighted_loss.sum()
        else:
            return weighted_loss

    def compute_per_sample_loss(
        self,
        model_score: torch.Tensor,
        x_tilde: torch.Tensor,
        x_clean: torch.Tensor,
        sigma: torch.Tensor
    ) -> torch.Tensor:
        """Compute per-sample loss without reduction"""
        return self(model_score, x_tilde, x_clean, sigma, reduction='none')

class DualHeadTSMLDLoss:
    """
    Dual-head loss function for TSMLD with Tsallis weight reweighting

    From TSNG paper:
    L_batch = Σ α_i * ℓ_i^log(θ) + λ_q * Σ ℓ_i^(q)(θ)

    Where:
    - ℓ_i^log: Primary log-score matching loss
    - ℓ_i^(q): Auxiliary q-log-score matching loss
    - α_i: Tsallis importance weights (computed from q-log-score head with stop-gradient)
    - λ_q: Auxiliary loss coefficient (typically λ_q << 1)

    MANDATORY FEATURES (always enabled):
    1. Batch Normalization: Weights are normalized via stable softmax (Σα_i = 1)
    2. Warm-up: Gradual transition from uniform weights to Tsallis weights
    """

    MIN_WARMUP_STEPS = 100

    def __init__(
        self,
        q0: float = 1.0,
        lambda_q: float = 0.01,
        delay_steps: int = 0,
        warmup_steps: int = 1000,
        epsilon: float = 1e-12,
        loss_weight_fn: Optional[callable] = None,
        log_weight_clip: tuple = (-10.0, 10.0),
        prediction_target: str = 'score',
        weight_uniform_mix: float = 0.0
    ):
        """
        Initialize dual-head TSMLD loss

        Args:
            q0: Fixed nonextensivity parameter
            lambda_q: Auxiliary q-log-score loss coefficient
            delay_steps: Steps before starting warmup (pure uniform phase)
            warmup_steps: Number of steps for weight warm-up (minimum: 100)
            epsilon: Numerical stability parameter
            loss_weight_fn: Optional loss weighting function λ(σ)
            log_weight_clip: (min, max) for clipping log weights before softmax
            prediction_target: 'score' (direct score prediction) or
                               'unconditional' (ψ_q(ε) prediction, divide by σ to get score)
            weight_uniform_mix: Mix ratio with uniform weights (0=pure Tsallis, 1=pure uniform)

        Weight scheduling phases:
            Phase 1 (delay): steps 0 to delay_steps - pure uniform weights
            Phase 2 (warmup): steps delay_steps to delay_steps + warmup_steps - gradual transition
            Phase 3 (full): steps > delay_steps + warmup_steps - full Tsallis weights
        """
        self.tsallis_dist = TsallisDistribution(epsilon)
        self.q0 = q0
        self.lambda_q = lambda_q
        self.delay_steps = delay_steps

        self.warmup_steps = max(warmup_steps, self.MIN_WARMUP_STEPS)
        self.epsilon = epsilon
        self.loss_weight_fn = loss_weight_fn
        self.log_weight_clip = log_weight_clip
        self.prediction_target = prediction_target
        self.weight_uniform_mix = weight_uniform_mix
        self.current_step = 0

        print(f"[DualHeadTSMLDLoss] Initialized with MANDATORY features:")
        print(f"  - Batch normalization: enabled (stable softmax, Σα_i = 1)")
        if delay_steps > 0:
            print(f"  - Delay: {delay_steps} steps (pure uniform phase)")
        print(f"  - Warm-up: {self.warmup_steps} steps (uniform → Tsallis weights)")
        print(f"  - Weight uniform mix: {weight_uniform_mix}")
        print(f"  - Prediction target: {prediction_target}")

    def compute_tsallis_weights(
        self,
        score_log: torch.Tensor,
        score_qlog: torch.Tensor,
        x_tilde: torch.Tensor,
        x_clean: torch.Tensor,
        sigma: torch.Tensor,
        q: Union[float, torch.Tensor],
        log_weight_clip: Optional[tuple] = (-10.0, 10.0)
    ) -> torch.Tensor:
        """
        Compute Tsallis importance weights α_i from dual-head outputs

        From paper:
        w_{i,j} = p_σ(X_i)^{1-q} / p_θ(X_i|σ)^{1-q}

        Steps:
        1. Estimate p_θ^{1-q} via projection: <s^(q), s^log> / ||s^log||²
        2. Compute kernel log-density: log k_σ(x̃|x)
        3. Compute log weight: (1-q) * log k - log p_θ^{1-q}
        4. Normalize via softmax

        Args:
            score_log: Log-score output from network (B, C, H, W)
            score_qlog: Q-log-score output from network (B, C, H, W)
            x_tilde: Perturbed samples (B, C, H, W)
            x_clean: Clean samples (B, C, H, W)
            sigma: Noise scales (B,)
            q: Nonextensivity parameter
            log_weight_clip: Optional (min, max) for clipping log weights

        Returns:
            Normalized importance weights α_i (B,), sum to 1
        """
        batch_size = score_log.shape[0]

        if isinstance(q, (int, float)):
            q_tensor = torch.full((batch_size,), q, device=score_log.device, dtype=score_log.dtype)
        else:
            q_tensor = q.to(score_log.device)

        score_log_detach = score_log.detach()
        score_qlog_detach = score_qlog.detach()

        score_log_flat = score_log_detach.view(batch_size, -1)
        score_qlog_flat = score_qlog_detach.view(batch_size, -1)

        inner_product = (score_qlog_flat * score_log_flat).sum(dim=1)  

        norm_sq_log = (score_log_flat ** 2).sum(dim=1)  

        p_theta_1_minus_q = inner_product / (norm_sq_log + self.epsilon)  

        p_theta_1_minus_q = torch.clamp(p_theta_1_minus_q, min=self.epsilon)

        log_p_theta_1_minus_q = torch.log(p_theta_1_minus_q)  

        diff = x_tilde - x_clean  

        diff_sq_sum = (diff ** 2).sum(dim=[1, 2, 3])  

        sigma_sq = sigma ** 2  

        q_expand = q_tensor  
        ratio = (q_expand - 1.0) / (3.0 - q_expand + self.epsilon)  
        log_arg = 1.0 + ratio * diff_sq_sum / (sigma_sq + self.epsilon)  

        log_arg = torch.clamp(log_arg, min=self.epsilon)

        log_kernel = torch.log(log_arg) / (1.0 - q_expand + self.epsilon)  

        log_weight_unnorm = (1.0 - q_expand) * log_kernel - log_p_theta_1_minus_q  

        if log_weight_clip is not None:
            log_weight_unnorm = torch.clamp(
                log_weight_unnorm,
                min=log_weight_clip[0],
                max=log_weight_clip[1]
            )

        log_weight_max = log_weight_unnorm.max()
        exp_weights = torch.exp(log_weight_unnorm - log_weight_max)
        alpha = exp_weights / (exp_weights.sum() + self.epsilon)  

        alpha = alpha.detach()

        return alpha

    def forward(
        self,
        score_log: torch.Tensor,
        score_qlog: torch.Tensor,
        x_tilde: torch.Tensor,
        x_clean: torch.Tensor,
        sigma: torch.Tensor,
        reduction: str = 'mean'
    ) -> torch.Tensor:
        """
        Compute dual-head TSMLD loss

        Args:
            score_log: Log-score output from network (B, C, H, W)
            score_qlog: Q-log-score output from network (B, C, H, W)
            x_tilde: Perturbed samples (B, C, H, W)
            x_clean: Clean samples (B, C, H, W)
            sigma: Noise scales (B,)
            reduction: 'mean', 'sum', or 'none'

        Returns:
            Combined loss value
        """
        batch_size = x_tilde.shape[0]
        sigma_expand = sigma.view(batch_size, 1, 1, 1)  

        if self.prediction_target == 'unconditional':

            score_log_converted = score_log / sigma_expand
            score_qlog_converted = score_qlog / sigma_expand
        else:

            score_log_converted = score_log
            score_qlog_converted = score_qlog

        teaching_score_log = self.tsallis_dist.teaching_score(
            x_tilde, x_clean, sigma, self.q0
        )
        teaching_score_qlog = self.tsallis_dist.q_log_teaching_score(
            x_tilde, x_clean, sigma, self.q0
        )

        error_log = score_log_converted - teaching_score_log
        loss_log_per_sample = 0.5 * (error_log ** 2).sum(dim=[1, 2, 3])  

        error_qlog = score_qlog_converted - teaching_score_qlog
        loss_qlog_per_sample = 0.5 * (error_qlog ** 2).sum(dim=[1, 2, 3])  

        if self.loss_weight_fn is not None:
            weights = self.loss_weight_fn(sigma)  
            loss_log_per_sample = loss_log_per_sample * weights
            loss_qlog_per_sample = loss_qlog_per_sample * weights

        alpha_uniform = torch.ones(batch_size, device=sigma.device) / batch_size

        if self.current_step < self.delay_steps:
            warmup_factor = 0.0
            alpha = alpha_uniform  
        else:

            steps_since_delay = self.current_step - self.delay_steps
            warmup_factor = min(1.0, steps_since_delay / self.warmup_steps)

            alpha_tsallis = self.compute_tsallis_weights(
                score_log_converted, score_qlog_converted, x_tilde, x_clean, sigma, self.q0,
                log_weight_clip=self.log_weight_clip
            )

            alpha_mixed = (1.0 - self.weight_uniform_mix) * alpha_tsallis + self.weight_uniform_mix * alpha_uniform

            alpha = (1.0 - warmup_factor) * alpha_uniform + warmup_factor * alpha_mixed
            alpha = alpha.detach()

        weighted_loss_log = alpha * loss_log_per_sample  

        if reduction == 'mean':

            loss_log = weighted_loss_log.sum()
            loss_qlog = loss_qlog_per_sample.mean()
        elif reduction == 'sum':
            loss_log = weighted_loss_log.sum()
            loss_qlog = loss_qlog_per_sample.sum()
        else:

            return weighted_loss_log + self.lambda_q * loss_qlog_per_sample

        total_loss = loss_log + self.lambda_q * loss_qlog

        self.last_loss_log = loss_log.detach()
        self.last_loss_qlog = loss_qlog.detach()
        self.last_total_loss = total_loss.detach()
        self.last_warmup_factor = warmup_factor

        self.current_step += 1

        return total_loss

    def get_loss_components(self) -> dict:
        """
        Get the last computed loss components for monitoring

        Returns:
            Dictionary with loss components:
            - 'loss_log': Weighted log-score loss
            - 'loss_qlog': Q-log-score loss (before λ_q scaling)
            - 'loss_qlog_scaled': Q-log-score loss (after λ_q scaling)
            - 'total_loss': Total combined loss
            - 'warmup_factor': Current warm-up factor (0→1)
        """
        return {
            'loss_log': getattr(self, 'last_loss_log', torch.tensor(0.0)).item(),
            'loss_qlog': getattr(self, 'last_loss_qlog', torch.tensor(0.0)).item(),
            'loss_qlog_scaled': getattr(self, 'last_loss_qlog', torch.tensor(0.0)).item() * self.lambda_q,
            'total_loss': getattr(self, 'last_total_loss', torch.tensor(0.0)).item(),
            'warmup_factor': getattr(self, 'last_warmup_factor', 0.0),
        }

    def __call__(
        self,
        score_log: torch.Tensor,
        score_qlog: torch.Tensor,
        x_tilde: torch.Tensor,
        x_clean: torch.Tensor,
        sigma: torch.Tensor,
        reduction: str = 'mean'
    ) -> torch.Tensor:
        """Make loss callable"""
        return self.forward(score_log, score_qlog, x_tilde, x_clean, sigma, reduction)

class DualHeadTNSBGLoss:
    """
    Dual-head loss function for TNSBG with Tsallis weight reweighting

    Similar to DualHeadTSMLDLoss but with tempered q(σ) schedule

    MANDATORY FEATURES (always enabled):
    1. Batch Normalization: Weights are normalized via stable softmax (Σα_i = 1)
    2. Warm-up: Gradual transition from uniform weights to Tsallis weights
    """

    MIN_WARMUP_STEPS = 100

    def __init__(
        self,
        sigma_min: float,
        sigma_max: float,
        lambda_param: float = 0.6,
        kappa: float = 0.9,
        lambda_q: float = 0.01,
        delay_steps: int = 0,
        warmup_steps: int = 1000,
        epsilon: float = 1e-12,
        loss_weight_fn: Optional[callable] = None,
        log_weight_clip: tuple = (-10.0, 10.0),
        prediction_target: str = 'score',
        weight_uniform_mix: float = 0.0
    ):
        """
        Initialize dual-head TNSBG loss

        Args:
            sigma_min: Minimum noise scale
            sigma_max: Maximum noise scale
            lambda_param: q-schedule strength
            kappa: q-schedule shape
            lambda_q: Auxiliary q-log-score loss coefficient
            delay_steps: Steps before starting warmup (pure uniform phase)
            warmup_steps: Number of steps for weight warm-up (minimum: 100)
            epsilon: Numerical stability parameter
            loss_weight_fn: Optional loss weighting function λ(σ)
            log_weight_clip: (min, max) for clipping log weights before softmax
            prediction_target: 'score' (direct score prediction) or
                               'unconditional' (ψ_q(ε) prediction, divide by σ to get score)
            weight_uniform_mix: Mix ratio with uniform weights (0=pure Tsallis, 1=pure uniform)
        """
        self.tsallis_dist = TsallisDistribution(epsilon)
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.lambda_param = lambda_param
        self.kappa = kappa
        self.lambda_q = lambda_q
        self.delay_steps = delay_steps

        self.warmup_steps = max(warmup_steps, self.MIN_WARMUP_STEPS)
        self.epsilon = epsilon
        self.loss_weight_fn = loss_weight_fn
        self.log_weight_clip = log_weight_clip
        self.prediction_target = prediction_target
        self.weight_uniform_mix = weight_uniform_mix
        self.current_step = 0

        print(f"[DualHeadTNSBGLoss] Initialized with MANDATORY features:")
        print(f"  - Batch normalization: enabled (stable softmax, Σα_i = 1)")
        print(f"  - Warm-up: {self.warmup_steps} steps (uniform → Tsallis weights)")
        print(f"  - Weight uniform mix: {weight_uniform_mix}")
        print(f"  - Prediction target: {prediction_target}")

    def compute_tsallis_weights(
        self,
        score_log: torch.Tensor,
        score_qlog: torch.Tensor,
        x_tilde: torch.Tensor,
        x_clean: torch.Tensor,
        sigma: torch.Tensor,
        q: torch.Tensor,
        log_weight_clip: Optional[tuple] = (-10.0, 10.0)
    ) -> torch.Tensor:
        """
        Compute Tsallis importance weights α_i from dual-head outputs

        Same as DualHeadTSMLDLoss.compute_tsallis_weights but accepts per-sample q values.

        Args:
            score_log: Log-score output from network (B, C, H, W)
            score_qlog: Q-log-score output from network (B, C, H, W)
            x_tilde: Perturbed samples (B, C, H, W)
            x_clean: Clean samples (B, C, H, W)
            sigma: Noise scales (B,)
            q: Nonextensivity parameter per sample (B,)
            log_weight_clip: Optional (min, max) for clipping log weights

        Returns:
            Normalized importance weights α_i (B,), sum to 1
        """
        batch_size = score_log.shape[0]

        if isinstance(q, (int, float)):
            q_tensor = torch.full((batch_size,), q, device=score_log.device, dtype=score_log.dtype)
        else:
            q_tensor = q.to(score_log.device)

        score_log_detach = score_log.detach()
        score_qlog_detach = score_qlog.detach()

        score_log_flat = score_log_detach.view(batch_size, -1)
        score_qlog_flat = score_qlog_detach.view(batch_size, -1)

        inner_product = (score_qlog_flat * score_log_flat).sum(dim=1)
        norm_sq_log = (score_log_flat ** 2).sum(dim=1)

        p_theta_1_minus_q = inner_product / (norm_sq_log + self.epsilon)
        p_theta_1_minus_q = torch.clamp(p_theta_1_minus_q, min=self.epsilon)
        log_p_theta_1_minus_q = torch.log(p_theta_1_minus_q)

        diff = x_tilde - x_clean
        diff_sq_sum = (diff ** 2).sum(dim=[1, 2, 3])
        sigma_sq = sigma ** 2

        ratio = (q_tensor - 1.0) / (3.0 - q_tensor + self.epsilon)
        log_arg = 1.0 + ratio * diff_sq_sum / (sigma_sq + self.epsilon)
        log_arg = torch.clamp(log_arg, min=self.epsilon)
        log_kernel = torch.log(log_arg) / (1.0 - q_tensor + self.epsilon)

        log_weight_unnorm = (1.0 - q_tensor) * log_kernel - log_p_theta_1_minus_q

        if log_weight_clip is not None:
            log_weight_unnorm = torch.clamp(
                log_weight_unnorm,
                min=log_weight_clip[0],
                max=log_weight_clip[1]
            )

        log_weight_max = log_weight_unnorm.max()
        exp_weights = torch.exp(log_weight_unnorm - log_weight_max)
        alpha = exp_weights / (exp_weights.sum() + self.epsilon)

        alpha = alpha.detach()

        return alpha

    def forward(
        self,
        score_log: torch.Tensor,
        score_qlog: torch.Tensor,
        x_tilde: torch.Tensor,
        x_clean: torch.Tensor,
        sigma: torch.Tensor,
        reduction: str = 'mean'
    ) -> torch.Tensor:
        """
        Compute dual-head TNSBG loss with tempered q(σ)

        Args:
            score_log: Log-score output from network (B, C, H, W)
            score_qlog: Q-log-score output from network (B, C, H, W)
            x_tilde: Perturbed samples (B, C, H, W)
            x_clean: Clean samples (B, C, H, W)
            sigma: Noise scales (B,)
            reduction: 'mean', 'sum', or 'none'

        Returns:
            Combined loss value
        """
        batch_size = x_tilde.shape[0]
        sigma_expand = sigma.view(batch_size, 1, 1, 1)  

        q_values = self.tsallis_dist.q_schedule(
            sigma, self.sigma_min, self.sigma_max,
            self.lambda_param, self.kappa
        )

        if self.prediction_target == 'unconditional':

            score_log_converted = score_log / sigma_expand
            score_qlog_converted = score_qlog / sigma_expand
        else:

            score_log_converted = score_log
            score_qlog_converted = score_qlog

        teaching_score_log = self.tsallis_dist.teaching_score(
            x_tilde, x_clean, sigma, q_values
        )
        teaching_score_qlog = self.tsallis_dist.q_log_teaching_score(
            x_tilde, x_clean, sigma, q_values
        )

        error_log = score_log_converted - teaching_score_log
        loss_log_per_sample = 0.5 * (error_log ** 2).sum(dim=[1, 2, 3])  

        error_qlog = score_qlog_converted - teaching_score_qlog
        loss_qlog_per_sample = 0.5 * (error_qlog ** 2).sum(dim=[1, 2, 3])  

        if self.loss_weight_fn is not None:
            weights = self.loss_weight_fn(sigma)  
            loss_log_per_sample = loss_log_per_sample * weights
            loss_qlog_per_sample = loss_qlog_per_sample * weights

        alpha_uniform = torch.ones(batch_size, device=sigma.device) / batch_size

        if self.current_step < self.delay_steps:
            warmup_factor = 0.0
            alpha = alpha_uniform  
        else:

            steps_since_delay = self.current_step - self.delay_steps
            warmup_factor = min(1.0, steps_since_delay / self.warmup_steps)

            alpha_tsallis = self.compute_tsallis_weights(
                score_log_converted, score_qlog_converted, x_tilde, x_clean, sigma, q_values,
                log_weight_clip=self.log_weight_clip
            )

            alpha_mixed = (1.0 - self.weight_uniform_mix) * alpha_tsallis + self.weight_uniform_mix * alpha_uniform

            alpha = (1.0 - warmup_factor) * alpha_uniform + warmup_factor * alpha_mixed
            alpha = alpha.detach()

        weighted_loss_log = alpha * loss_log_per_sample  

        if reduction == 'mean':
            loss_log = weighted_loss_log.sum()
            loss_qlog = loss_qlog_per_sample.mean()
        elif reduction == 'sum':
            loss_log = weighted_loss_log.sum()
            loss_qlog = loss_qlog_per_sample.sum()
        else:
            return weighted_loss_log + self.lambda_q * loss_qlog_per_sample

        total_loss = loss_log + self.lambda_q * loss_qlog

        self.last_loss_log = loss_log.detach()
        self.last_loss_qlog = loss_qlog.detach()
        self.last_total_loss = total_loss.detach()
        self.last_warmup_factor = warmup_factor

        self.current_step += 1

        return total_loss

    def get_loss_components(self) -> dict:
        """
        Get the last computed loss components for monitoring

        Returns:
            Dictionary with loss components
        """
        return {
            'loss_log': getattr(self, 'last_loss_log', torch.tensor(0.0)).item(),
            'loss_qlog': getattr(self, 'last_loss_qlog', torch.tensor(0.0)).item(),
            'loss_qlog_scaled': getattr(self, 'last_loss_qlog', torch.tensor(0.0)).item() * self.lambda_q,
            'total_loss': getattr(self, 'last_total_loss', torch.tensor(0.0)).item(),
            'warmup_factor': getattr(self, 'last_warmup_factor', 0.0),
        }

    def __call__(
        self,
        score_log: torch.Tensor,
        score_qlog: torch.Tensor,
        x_tilde: torch.Tensor,
        x_clean: torch.Tensor,
        sigma: torch.Tensor,
        reduction: str = 'mean'
    ) -> torch.Tensor:
        """Make loss callable"""
        return self.forward(score_log, score_qlog, x_tilde, x_clean, sigma, reduction)

class ScalarHeadTSMLDLoss:
    """
    Path 2 (scalar head) loss function for TSMLD with hard collinearity

    The auxiliary head outputs a scalar α_θ(x,σ) > 0, and q-log-score is
    defined as s^(q) := α * s^log. This forces collinearity by construction.

    Key differences from DualHeadTSMLDLoss:
    - Weight estimation: p̂_θ^{1-q} ≈ α_θ (no projection needed)
    - Q-log loss: ||α * s^log - ∇log_q k||²

    MANDATORY FEATURES:
    1. Batch Normalization: Weights normalized via stable softmax
    2. Warm-up: Gradual transition from uniform to Tsallis weights
    """

    MIN_WARMUP_STEPS = 100

    def __init__(
        self,
        q0: float = 1.0,
        lambda_q: float = 0.01,
        delay_steps: int = 0,
        warmup_steps: int = 1000,
        epsilon: float = 1e-12,
        loss_weight_fn: Optional[callable] = None,
        log_weight_clip: tuple = (-10.0, 10.0),
        prediction_target: str = 'score',
        weight_uniform_mix: float = 0.0
    ):
        """
        Initialize scalar head TSMLD loss

        Args:
            q0: Fixed nonextensivity parameter
            lambda_q: Auxiliary q-log-score loss coefficient
            delay_steps: Steps before starting warmup (pure uniform phase)
            warmup_steps: Steps for weight warm-up (minimum: 100)
            epsilon: Numerical stability parameter
            loss_weight_fn: Optional loss weighting function λ(σ)
            log_weight_clip: (min, max) for clipping log weights
            prediction_target: 'score' or 'unconditional'
            weight_uniform_mix: Mix ratio with uniform weights (0=pure Tsallis, 1=pure uniform)
        """
        self.tsallis_dist = TsallisDistribution(epsilon)
        self.q0 = q0
        self.lambda_q = lambda_q
        self.delay_steps = delay_steps
        self.warmup_steps = max(warmup_steps, self.MIN_WARMUP_STEPS)
        self.epsilon = epsilon
        self.loss_weight_fn = loss_weight_fn
        self.log_weight_clip = log_weight_clip
        self.prediction_target = prediction_target
        self.weight_uniform_mix = weight_uniform_mix
        self.current_step = 0

        print(f"[ScalarHeadTSMLDLoss] Initialized (Path 2: hard collinearity):")
        print(f"  - Batch normalization: enabled (stable softmax)")
        if delay_steps > 0:
            print(f"  - Delay: {delay_steps} steps (pure uniform phase)")
        print(f"  - Warm-up: {self.warmup_steps} steps")
        print(f"  - Weight uniform mix: {weight_uniform_mix}")
        print(f"  - Prediction target: {prediction_target}")

    def forward(
        self,
        score_log: torch.Tensor,
        alpha: torch.Tensor,
        x_tilde: torch.Tensor,
        x_clean: torch.Tensor,
        sigma: torch.Tensor,
        reduction: str = 'mean'
    ) -> torch.Tensor:
        """
        Compute scalar head TSMLD loss

        Args:
            score_log: Log-score output from network (B, C, H, W)
            alpha: Scalar α output from network (B, 1) - POSITIVE values
            x_tilde: Perturbed samples (B, C, H, W)
            x_clean: Clean samples (B, C, H, W)
            sigma: Noise scales (B,)
            reduction: 'mean', 'sum', or 'none'

        Returns:
            Combined loss value
        """
        batch_size = x_tilde.shape[0]
        sigma_expand = sigma.view(batch_size, 1, 1, 1)

        if alpha.dim() == 1:
            alpha = alpha.unsqueeze(1)

        if self.prediction_target == 'unconditional':

            score_log_converted = score_log / sigma_expand
        else:
            score_log_converted = score_log

        teaching_score_log = self.tsallis_dist.teaching_score(
            x_tilde, x_clean, sigma, self.q0
        )
        teaching_score_qlog = self.tsallis_dist.q_log_teaching_score(
            x_tilde, x_clean, sigma, self.q0
        )

        error_log = score_log_converted - teaching_score_log
        loss_log_per_sample = 0.5 * (error_log ** 2).sum(dim=[1, 2, 3])  

        alpha_expand = alpha.view(batch_size, 1, 1, 1)

        score_qlog_derived = alpha_expand * score_log_converted

        error_qlog = score_qlog_derived - teaching_score_qlog
        loss_qlog_per_sample = 0.5 * (error_qlog ** 2).sum(dim=[1, 2, 3])  

        if self.loss_weight_fn is not None:
            weights = self.loss_weight_fn(sigma)
            loss_log_per_sample = loss_log_per_sample * weights
            loss_qlog_per_sample = loss_qlog_per_sample * weights

        alpha_uniform = torch.ones(batch_size, device=sigma.device) / batch_size
        alpha_detach = alpha.detach().squeeze(1)  

        if self.current_step < self.delay_steps:
            warmup_factor = 0.0
            alpha_final = alpha_uniform
        else:

            steps_since_delay = self.current_step - self.delay_steps
            warmup_factor = min(1.0, steps_since_delay / self.warmup_steps)

            alpha_clamped = torch.clamp(alpha_detach, min=self.epsilon)

            diff = x_tilde - x_clean
            diff_sq_sum = (diff ** 2).sum(dim=[1, 2, 3])
            sigma_sq = sigma ** 2

            q_tensor = torch.full((batch_size,), self.q0, device=sigma.device, dtype=sigma.dtype)
            ratio = (q_tensor - 1.0) / (3.0 - q_tensor + self.epsilon)
            log_arg = 1.0 + ratio * diff_sq_sum / (sigma_sq + self.epsilon)
            log_arg = torch.clamp(log_arg, min=self.epsilon)
            log_kernel = torch.log(log_arg) / (1.0 - q_tensor + self.epsilon)

            log_weight_unnorm = (1.0 - q_tensor) * log_kernel - torch.log(alpha_clamped)

            if self.log_weight_clip is not None:
                log_weight_unnorm = torch.clamp(
                    log_weight_unnorm,
                    min=self.log_weight_clip[0],
                    max=self.log_weight_clip[1]
                )

            log_weight_max = log_weight_unnorm.max()
            exp_weights = torch.exp(log_weight_unnorm - log_weight_max)
            alpha_tsallis = exp_weights / (exp_weights.sum() + self.epsilon)
            alpha_tsallis = alpha_tsallis.detach()

            alpha_mixed = (1.0 - self.weight_uniform_mix) * alpha_tsallis + self.weight_uniform_mix * alpha_uniform
            alpha_final = (1.0 - warmup_factor) * alpha_uniform + warmup_factor * alpha_mixed
            alpha_final = alpha_final.detach()

        weighted_loss_log = alpha_final * loss_log_per_sample

        if reduction == 'mean':
            loss_log = weighted_loss_log.sum()
            loss_qlog = loss_qlog_per_sample.mean()
        elif reduction == 'sum':
            loss_log = weighted_loss_log.sum()
            loss_qlog = loss_qlog_per_sample.sum()
        else:
            return weighted_loss_log + self.lambda_q * loss_qlog_per_sample

        total_loss = loss_log + self.lambda_q * loss_qlog

        self.last_loss_log = loss_log.detach()
        self.last_loss_qlog = loss_qlog.detach()
        self.last_total_loss = total_loss.detach()
        self.last_warmup_factor = warmup_factor
        self.last_alpha_mean = alpha_detach.mean().item()

        self.current_step += 1
        return total_loss

    def get_loss_components(self) -> dict:
        return {
            'loss_log': getattr(self, 'last_loss_log', torch.tensor(0.0)).item(),
            'loss_qlog': getattr(self, 'last_loss_qlog', torch.tensor(0.0)).item(),
            'loss_qlog_scaled': getattr(self, 'last_loss_qlog', torch.tensor(0.0)).item() * self.lambda_q,
            'total_loss': getattr(self, 'last_total_loss', torch.tensor(0.0)).item(),
            'warmup_factor': getattr(self, 'last_warmup_factor', 0.0),
            'alpha_mean': getattr(self, 'last_alpha_mean', 0.0),
        }

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

class ScalarHeadTNSBGLoss:
    """
    Path 2 (scalar head) loss function for TNSBG with tempered q(σ)

    Similar to ScalarHeadTSMLDLoss but with tempered q(σ) schedule.
    """

    MIN_WARMUP_STEPS = 100

    def __init__(
        self,
        sigma_min: float,
        sigma_max: float,
        lambda_param: float = 0.6,
        kappa: float = 0.9,
        lambda_q: float = 0.01,
        delay_steps: int = 0,
        warmup_steps: int = 1000,
        epsilon: float = 1e-12,
        loss_weight_fn: Optional[callable] = None,
        log_weight_clip: tuple = (-10.0, 10.0),
        prediction_target: str = 'score',
        weight_uniform_mix: float = 0.0
    ):
        self.tsallis_dist = TsallisDistribution(epsilon)
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.lambda_param = lambda_param
        self.kappa = kappa
        self.lambda_q = lambda_q
        self.delay_steps = delay_steps
        self.warmup_steps = max(warmup_steps, self.MIN_WARMUP_STEPS)
        self.epsilon = epsilon
        self.loss_weight_fn = loss_weight_fn
        self.log_weight_clip = log_weight_clip
        self.prediction_target = prediction_target
        self.weight_uniform_mix = weight_uniform_mix
        self.current_step = 0

        print(f"[ScalarHeadTNSBGLoss] Initialized (Path 2: hard collinearity):")
        print(f"  - Batch normalization: enabled (stable softmax)")
        if delay_steps > 0:
            print(f"  - Delay: {delay_steps} steps (pure uniform phase)")
        print(f"  - Warm-up: {self.warmup_steps} steps")
        print(f"  - Weight uniform mix: {weight_uniform_mix}")
        print(f"  - Prediction target: {prediction_target}")

    def forward(
        self,
        score_log: torch.Tensor,
        alpha: torch.Tensor,
        x_tilde: torch.Tensor,
        x_clean: torch.Tensor,
        sigma: torch.Tensor,
        reduction: str = 'mean'
    ) -> torch.Tensor:
        batch_size = x_tilde.shape[0]
        sigma_expand = sigma.view(batch_size, 1, 1, 1)

        if alpha.dim() == 1:
            alpha = alpha.unsqueeze(1)

        q_values = self.tsallis_dist.q_schedule(
            sigma, self.sigma_min, self.sigma_max,
            self.lambda_param, self.kappa
        )

        if self.prediction_target == 'unconditional':
            score_log_converted = score_log / sigma_expand
        else:
            score_log_converted = score_log

        teaching_score_log = self.tsallis_dist.teaching_score(
            x_tilde, x_clean, sigma, q_values
        )
        teaching_score_qlog = self.tsallis_dist.q_log_teaching_score(
            x_tilde, x_clean, sigma, q_values
        )

        error_log = score_log_converted - teaching_score_log
        loss_log_per_sample = 0.5 * (error_log ** 2).sum(dim=[1, 2, 3])

        alpha_expand = alpha.view(batch_size, 1, 1, 1)
        score_qlog_derived = alpha_expand * score_log_converted
        error_qlog = score_qlog_derived - teaching_score_qlog
        loss_qlog_per_sample = 0.5 * (error_qlog ** 2).sum(dim=[1, 2, 3])

        if self.loss_weight_fn is not None:
            weights = self.loss_weight_fn(sigma)
            loss_log_per_sample = loss_log_per_sample * weights
            loss_qlog_per_sample = loss_qlog_per_sample * weights

        alpha_uniform = torch.ones(batch_size, device=sigma.device) / batch_size
        alpha_detach = alpha.detach().squeeze(1)  

        if self.current_step < self.delay_steps:
            warmup_factor = 0.0
            alpha_final = alpha_uniform
        else:

            steps_since_delay = self.current_step - self.delay_steps
            warmup_factor = min(1.0, steps_since_delay / self.warmup_steps)

            alpha_clamped = torch.clamp(alpha_detach, min=self.epsilon)

            diff = x_tilde - x_clean
            diff_sq_sum = (diff ** 2).sum(dim=[1, 2, 3])
            sigma_sq = sigma ** 2

            ratio = (q_values - 1.0) / (3.0 - q_values + self.epsilon)
            log_arg = 1.0 + ratio * diff_sq_sum / (sigma_sq + self.epsilon)
            log_arg = torch.clamp(log_arg, min=self.epsilon)
            log_kernel = torch.log(log_arg) / (1.0 - q_values + self.epsilon)

            log_weight_unnorm = (1.0 - q_values) * log_kernel - torch.log(alpha_clamped)

            if self.log_weight_clip is not None:
                log_weight_unnorm = torch.clamp(
                    log_weight_unnorm,
                    min=self.log_weight_clip[0],
                    max=self.log_weight_clip[1]
                )

            log_weight_max = log_weight_unnorm.max()
            exp_weights = torch.exp(log_weight_unnorm - log_weight_max)
            alpha_tsallis = exp_weights / (exp_weights.sum() + self.epsilon)
            alpha_tsallis = alpha_tsallis.detach()

            alpha_mixed = (1.0 - self.weight_uniform_mix) * alpha_tsallis + self.weight_uniform_mix * alpha_uniform
            alpha_final = (1.0 - warmup_factor) * alpha_uniform + warmup_factor * alpha_mixed
            alpha_final = alpha_final.detach()

        weighted_loss_log = alpha_final * loss_log_per_sample

        if reduction == 'mean':
            loss_log = weighted_loss_log.sum()
            loss_qlog = loss_qlog_per_sample.mean()
        elif reduction == 'sum':
            loss_log = weighted_loss_log.sum()
            loss_qlog = loss_qlog_per_sample.sum()
        else:
            return weighted_loss_log + self.lambda_q * loss_qlog_per_sample

        total_loss = loss_log + self.lambda_q * loss_qlog

        self.last_loss_log = loss_log.detach()
        self.last_loss_qlog = loss_qlog.detach()
        self.last_total_loss = total_loss.detach()
        self.last_warmup_factor = warmup_factor
        self.last_alpha_mean = alpha_detach.mean().item()

        self.current_step += 1
        return total_loss

    def get_loss_components(self) -> dict:
        return {
            'loss_log': getattr(self, 'last_loss_log', torch.tensor(0.0)).item(),
            'loss_qlog': getattr(self, 'last_loss_qlog', torch.tensor(0.0)).item(),
            'loss_qlog_scaled': getattr(self, 'last_loss_qlog', torch.tensor(0.0)).item() * self.lambda_q,
            'total_loss': getattr(self, 'last_total_loss', torch.tensor(0.0)).item(),
            'warmup_factor': getattr(self, 'last_warmup_factor', 0.0),
            'alpha_mean': getattr(self, 'last_alpha_mean', 0.0),
        }

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

def test_tsallis_distributions():
    """Test Tsallis distribution and loss functions"""
    print("Testing Tsallis Distributions")
    print("-" * 40)
    
    batch_size = 2
    channels = 3
    height = width = 32
    device = torch.device('cpu')
    

    x_clean = torch.randn(batch_size, channels, height, width, device=device)
    sigma = torch.tensor([0.1, 0.5], device=device)
    noise = torch.randn_like(x_clean)
    x_tilde = x_clean + sigma.view(-1, 1, 1, 1) * noise
    

    tsallis = TsallisDistribution()
    q = 1.3
    
    score = tsallis.teaching_score(x_tilde, x_clean, sigma, q)
    print(f"Teaching score shape: {score.shape}")
    print(f"Teaching score mean: {score.mean():.4f}")
    print(f"Teaching score std: {score.std():.4f}")
    print()
    

    sigma_values = torch.linspace(0.01, 1.0, 10)
    q_values = tsallis.q_schedule(sigma_values, 0.01, 1.0)
    print("Q-schedule (σ -> q):")
    for s, q_val in zip(sigma_values, q_values):
        print(f"  σ={s:.2f}: q={q_val:.3f}")
    print()
    

    model_score = torch.randn_like(x_tilde)
    tsmld_loss = TSMLDLoss(q0=1.3)
    loss_tsmld = tsmld_loss(model_score, x_tilde, x_clean, sigma)
    print(f"TSMLD loss: {loss_tsmld:.4f}")
    

    tnsbg_loss = TNSBGLoss(sigma_min=0.01, sigma_max=1.0)
    loss_tnsbg = tnsbg_loss(model_score, x_tilde, x_clean, sigma)
    print(f"TNSBG loss: {loss_tnsbg:.4f}")

if __name__ == "__main__":
    test_tsallis_distributions()
