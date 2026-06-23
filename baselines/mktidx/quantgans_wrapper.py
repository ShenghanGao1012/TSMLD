"""
PyTorch reimplementation of QuantGANs (Wiese et al. 2020).

Architecture: causal dilated TCN generator + TCN discriminator, WGAN-GP.
Receptive field with dilations=[1,2,4,8,16,32,64], kernel=2, 2 conv/block:
  RF = 1 + 2 * (1+2+4+8+16+32+64) = 255  >  L=127  ✓

Reference: https://arxiv.org/abs/1907.06673
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DILATIONS = [1, 2, 4, 8, 16, 32, 64]

class _CausalConv1d(nn.Module):
    """Left-padded causal 1D convolution (weight-normed)."""
    def __init__(self, in_ch, out_ch, kernel_size, dilation):
        super().__init__()
        self.pad  = (kernel_size - 1) * dilation
        self.conv = nn.utils.weight_norm(
            nn.Conv1d(in_ch, out_ch, kernel_size, dilation=dilation))

    def forward(self, x):
        x = F.pad(x, (self.pad, 0))
        return self.conv(x)

class _TCNBlock(nn.Module):
    """Two causal conv layers + residual + PReLU."""
    def __init__(self, ch, kernel_size=2, dilation=1):
        super().__init__()
        self.c1  = _CausalConv1d(ch, ch, kernel_size, dilation)
        self.c2  = _CausalConv1d(ch, ch, kernel_size, dilation)
        self.a1  = nn.PReLU(ch)
        self.a2  = nn.PReLU(ch)

    def forward(self, x):
        h = self.a1(self.c1(x))
        h = self.a2(self.c2(h))
        return x + h

class _TCNGenerator(nn.Module):
    """z: (B, latent_dim, L) → TCN → (B, 1, L)"""
    def __init__(self, latent_dim, n_filters, kernel_size, dilations):
        super().__init__()
        self.proj   = nn.Conv1d(latent_dim, n_filters, 1)
        self.blocks = nn.Sequential(
            *[_TCNBlock(n_filters, kernel_size, d) for d in dilations])
        self.out    = nn.Conv1d(n_filters, 1, 1)

    def forward(self, z):
        return self.out(self.blocks(self.proj(z)))

class _TCNDiscriminator(nn.Module):
    """x: (B, 1, L) → TCN → global-avg-pool → linear → scalar"""
    def __init__(self, n_filters, kernel_size, dilations):
        super().__init__()
        self.proj   = nn.Conv1d(1, n_filters, 1)
        self.blocks = nn.Sequential(
            *[_TCNBlock(n_filters, kernel_size, d) for d in dilations])
        self.out    = nn.Linear(n_filters, 1)

    def forward(self, x):
        h = self.blocks(self.proj(x))
        return self.out(h.mean(dim=2)).squeeze(-1)

def _gp(D, real, fake, device):
    B   = real.size(0)
    eps = torch.rand(B, 1, 1, device=device)
    ip  = (eps * real + (1 - eps) * fake).requires_grad_(True)
    g   = torch.autograd.grad(D(ip).sum(), ip, create_graph=True)[0]
    return ((g.norm(2, dim=(1, 2)) - 1) ** 2).mean()

class QuantGANsWrapper:
    """
    TCN-GAN for univariate L-length return windows.

    API
    ---
    fit(X)      X: (N, L)
    sample(n)   returns (n, L) numpy array
    """

    def __init__(self, L=21, latent_dim=16, n_filters=32, kernel_size=2,
                 dilations=None, iterations=5000, n_critic=5, batch_size=256,
                 lr=1e-4, lambda_gp=10.0, device='cuda'):
        self.L          = L
        self.latent_dim = latent_dim
        self.n_filters  = n_filters
        self.kernel_size = kernel_size
        self.dilations  = dilations if dilations is not None else DILATIONS
        self.iterations = iterations
        self.n_critic   = n_critic
        self.batch_size = batch_size
        self.lr         = lr
        self.lambda_gp  = lambda_gp
        self.device     = torch.device(
            device if torch.cuda.is_available() else 'cpu')
        self.G = None

    def fit(self, X: np.ndarray):
        N, L = X.shape
        assert L == self.L, f"L mismatch: got {L}, expected {self.L}"
        dev = self.device

        G = _TCNGenerator(self.latent_dim, self.n_filters,
                          self.kernel_size, self.dilations).to(dev)
        D = _TCNDiscriminator(self.n_filters,
                              self.kernel_size, self.dilations).to(dev)

        opt_G = torch.optim.Adam(G.parameters(), lr=self.lr, betas=(0.0, 0.9))
        opt_D = torch.optim.Adam(D.parameters(), lr=self.lr, betas=(0.0, 0.9))

        X_t = torch.from_numpy(X).float().to(dev)

        for it in range(self.iterations):
            G.train(); D.train()

            for _ in range(self.n_critic):
                idx  = torch.randint(0, N, (self.batch_size,))
                real = X_t[idx].unsqueeze(1)                    
                z    = torch.randn(self.batch_size, self.latent_dim, L, device=dev)
                with torch.no_grad():
                    fake = G(z)
                gp_val = _gp(D, real, fake.detach(), dev)
                loss_D = (D(fake.detach()).mean() - D(real).mean()
                          + self.lambda_gp * gp_val)
                opt_D.zero_grad(); loss_D.backward(); opt_D.step()

            z      = torch.randn(self.batch_size, self.latent_dim, L, device=dev)
            fake   = G(z)
            loss_G = -D(fake).mean()
            opt_G.zero_grad(); loss_G.backward(); opt_G.step()

            if (it + 1) % 500 == 0:
                print(f"  [QuantGANs] iter {it+1}/{self.iterations}  "
                      f"D={loss_D.item():.4f}  G={loss_G.item():.4f}")

        self.G = G

    def sample(self, n: int, seed: int = None) -> np.ndarray:
        assert self.G is not None, "Call fit() first"
        if seed is not None:
            torch.manual_seed(seed)
        self.G.eval()
        out, bs = [], 512
        with torch.no_grad():
            for i in range(0, n, bs):
                b = min(bs, n - i)
                z = torch.randn(b, self.latent_dim, self.L, device=self.device)
                out.append(self.G(z).squeeze(1).cpu().numpy())
        return np.concatenate(out, axis=0)[:n]
