"""
PyTorch LSTM-GAN for univariate return window generation.

Inspired by Fin-GAN / ForGAN (Takahashi et al. 2019), adapted for
unconditional window-level generation with WGAN-GP objective.

Generator : z (B, latent_dim) → MLP init → LSTM teacher-forced → (B, L)
Discriminator : x (B, L) → LSTM → last hidden → linear → scalar
"""

import numpy as np
import torch
import torch.nn as nn

class _LSTMGenerator(nn.Module):
    def __init__(self, latent_dim, hidden_dim, num_layers, L):
        super().__init__()
        self.L          = L
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.init_proj  = nn.Linear(latent_dim, 2 * num_layers * hidden_dim)
        self.lstm       = nn.LSTM(1, hidden_dim, num_layers, batch_first=True)
        self.out        = nn.Linear(hidden_dim, 1)

    def forward(self, z):
        B    = z.size(0)
        hc   = self.init_proj(z).view(B, 2 * self.num_layers, self.hidden_dim)
        h0   = hc[:, :self.num_layers].permute(1, 0, 2).contiguous()
        c0   = hc[:, self.num_layers:].permute(1, 0, 2).contiguous()
        inp  = torch.zeros(B, self.L, 1, device=z.device)
        out, _ = self.lstm(inp, (h0, c0))         
        return self.out(out).squeeze(-1)            

class _LSTMDiscriminator(nn.Module):
    def __init__(self, hidden_dim, num_layers):
        super().__init__()
        self.lstm   = nn.LSTM(1, hidden_dim, num_layers, batch_first=True)
        self.linear = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        _, (h, _) = self.lstm(x.unsqueeze(-1))     
        return self.linear(h[-1]).squeeze(-1)        

def _gp(D, real, fake, device):
    B   = real.size(0)
    eps = torch.rand(B, 1, device=device)
    ip  = (eps * real + (1 - eps) * fake).requires_grad_(True)
    with torch.backends.cudnn.flags(enabled=False):
        g = torch.autograd.grad(D(ip).sum(), ip, create_graph=True)[0]
    return ((g.norm(2, dim=1) - 1) ** 2).mean()

class FinGANWrapper:
    """
    LSTM-GAN for univariate L-length return windows.

    API
    ---
    fit(X)      X: (N, L)
    sample(n)   returns (n, L) numpy array
    """

    def __init__(self, L=21, latent_dim=64, hidden_dim=128, num_layers=2,
                 iterations=5000, n_critic=5, batch_size=256, lr=1e-4,
                 lambda_gp=10.0, device='cuda'):
        self.L          = L
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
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

        G = _LSTMGenerator(self.latent_dim, self.hidden_dim,
                           self.num_layers, L).to(dev)
        D = _LSTMDiscriminator(self.hidden_dim, self.num_layers).to(dev)

        opt_G = torch.optim.Adam(G.parameters(), lr=self.lr, betas=(0.0, 0.9))
        opt_D = torch.optim.Adam(D.parameters(), lr=self.lr, betas=(0.0, 0.9))

        X_t = torch.from_numpy(X).float().to(dev)

        for it in range(self.iterations):
            G.train(); D.train()

            for _ in range(self.n_critic):
                idx  = torch.randint(0, N, (self.batch_size,))
                real = X_t[idx]
                z    = torch.randn(self.batch_size, self.latent_dim, device=dev)
                with torch.no_grad():
                    fake = G(z)
                gp_val = _gp(D, real, fake.detach(), dev)
                loss_D = (D(fake.detach()).mean() - D(real).mean()
                          + self.lambda_gp * gp_val)
                opt_D.zero_grad(); loss_D.backward(); opt_D.step()

            z      = torch.randn(self.batch_size, self.latent_dim, device=dev)
            fake   = G(z)
            loss_G = -D(fake).mean()
            opt_G.zero_grad(); loss_G.backward(); opt_G.step()

            if (it + 1) % 500 == 0:
                print(f"  [Fin-GAN] iter {it+1}/{self.iterations}  "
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
                z = torch.randn(b, self.latent_dim, device=self.device)
                out.append(self.G(z).cpu().numpy())
        return np.concatenate(out, axis=0)[:n]
