"""
MLP-based score network for vector (non-image) data.

Designed for UCI HAR (561-d) and UCI ISOLET (617-d) datasets.
Algorithm (TSMLD/TNSBG) is identical to the image experiments;
only the architecture is adapted for 1-D feature vectors.

Two operating modes (matching image-side RefineNet variants):
  prediction_target='unconditional'  → σ-free; network learns ψ_q(ε).
  prediction_target='score'          → FiLM conditioning on noise level index.

Class conditioning (class_cond=True):
  An independent FiLM branch conditions every residual block on the class label.
  Noise-level and class FiLM contributions are additive:
      γ_total = γ_noise + γ_class,  β_total = β_noise + β_class
  so the unconditional path (class_cond=False, or class_idx=None) is identical
  to the original architecture.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

class MLPResBlock(nn.Module):
    """
    Residual MLP block with FiLM conditioning.

        h = LayerNorm(x) * (1 + gamma) + beta
        out = x + W2(GELU(W1(h)))

    gamma=beta=0 reduces to a plain residual block with LayerNorm.
    """

    def __init__(self, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.fc1  = nn.Linear(hidden_dim, hidden_dim * 2)
        self.fc2  = nn.Linear(hidden_dim * 2, hidden_dim)
        self.act  = nn.GELU()
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
        h = self.norm(x) * (1.0 + gamma) + beta
        h = self.fc1(h)
        h = self.act(h)
        h = self.drop(h)
        h = self.fc2(h)
        return x + h

class MLPScoreNet(nn.Module):
    """
    Noise-conditional MLP score network for 1-D feature vectors.

    Inputs:
        x          (B, D)   noisy feature vector
        level_idx  (B,)     noise level index
        class_idx  (B,)     class label (ignored when class_cond=False or class_idx=None)

    Outputs:
        score  (B, D)                    when dual_head=False
        (score (B, D), aux (B, D|1))     when dual_head=True

    prediction_target:
        'unconditional'  – σ-free; network learns ψ_q(ε); score = ψ / σ at inference.
        'score'          – network directly predicts score.

    noise_cond:
        When True, FiLM-condition every ResBlock on the noise level index.
        Independent of prediction_target — can be True even in unconditional mode
        so the network knows which sigma level it's denoising at.

    mkt_positions:
        Optional list/array of market-channel dimension indices.
        When provided, primary and auxiliary heads are split into a market head
        (len(mkt_positions) outputs) and a residual head (remaining outputs),
        then assembled back into the full D-dim vector.
        This gives the network an explicit structural bias for factor-structured data.

    class_cond / num_classes:
        When class_cond=True, each ResBlock receives an additional FiLM
        modulation from the class embedding.

    dual_head / dual_head_mode:
        'vector' – auxiliary head outputs (B, D)
        'scalar' – auxiliary head outputs α (B, 1), softplus-clamped > 0
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 512,
        num_layers: int = 6,
        num_levels: int = 10,
        dropout: float = 0.1,
        dual_head: bool = False,
        dual_head_mode: str = 'vector',
        prediction_target: str = 'unconditional',
        noise_cond: bool = False,
        mkt_positions: Optional[list] = None,
        class_cond: bool = False,
        num_classes: int = 0,
    ):
        super().__init__()
        self.input_dim         = input_dim
        self.dual_head         = dual_head
        self.dual_head_mode    = dual_head_mode
        self.prediction_target = prediction_target

        self._noise_cond  = noise_cond or (prediction_target != 'unconditional')
        self._class_cond  = class_cond and (num_classes > 0)

        self._split_heads = (mkt_positions is not None and len(mkt_positions) > 0)

        emb_dim = 128

        if self._noise_cond:
            self.level_emb = nn.Sequential(
                nn.Embedding(num_levels, emb_dim),
                nn.Linear(emb_dim, hidden_dim),
                nn.SiLU(),
            )
            self.film_layers = nn.ModuleList([
                nn.Linear(hidden_dim, 2 * hidden_dim) for _ in range(num_layers)
            ])

        if self._class_cond:
            self.class_emb = nn.Sequential(
                nn.Embedding(num_classes, emb_dim),
                nn.Linear(emb_dim, hidden_dim),
                nn.SiLU(),
            )
            self.class_film = nn.ModuleList([
                nn.Linear(hidden_dim, 2 * hidden_dim) for _ in range(num_layers)
            ])

        self.input_proj = nn.Linear(input_dim, hidden_dim)

        self.blocks = nn.ModuleList([
            MLPResBlock(hidden_dim, dropout) for _ in range(num_layers)
        ])

        if self._split_heads:
            import torch as _torch
            n_mkt  = len(mkt_positions)
            n_res  = input_dim - n_mkt

            all_idx = list(range(input_dim))
            res_positions = [i for i in all_idx if i not in set(mkt_positions)]
            self.register_buffer('_mkt_idx',
                                 _torch.tensor(mkt_positions, dtype=_torch.long))
            self.register_buffer('_res_idx',
                                 _torch.tensor(res_positions,  dtype=_torch.long))
            self.out_norm     = nn.LayerNorm(hidden_dim)
            self.out_mkt_head = nn.Linear(hidden_dim, n_mkt)
            self.out_res_head = nn.Linear(hidden_dim, n_res)
            if dual_head:
                self.aux_norm     = nn.LayerNorm(hidden_dim)
                self.aux_mkt_head = nn.Linear(hidden_dim, n_mkt)
                self.aux_res_head = nn.Linear(hidden_dim, n_res)
        else:
            self.out_norm = nn.LayerNorm(hidden_dim)
            self.out_head = nn.Linear(hidden_dim, input_dim)
            if dual_head:
                self.aux_norm = nn.LayerNorm(hidden_dim)
                if dual_head_mode == 'scalar':
                    self.aux_head = nn.Linear(hidden_dim, 1)
                else:
                    self.aux_head = nn.Linear(hidden_dim, input_dim)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        if self._split_heads:
            nn.init.zeros_(self.out_mkt_head.weight)
            nn.init.zeros_(self.out_res_head.weight)
            if self.dual_head:
                nn.init.zeros_(self.aux_mkt_head.weight)
                nn.init.zeros_(self.aux_res_head.weight)
        else:
            nn.init.zeros_(self.out_head.weight)
            if self.dual_head and hasattr(self, 'aux_head'):
                nn.init.zeros_(self.aux_head.weight)

    def _assemble(self, h_norm: torch.Tensor,
                  mkt_head: nn.Linear, res_head: nn.Linear) -> torch.Tensor:
        """Assemble split market/residual outputs back into full D-dim vector."""
        B = h_norm.shape[0]
        mkt_out = mkt_head(h_norm)   
        res_out = res_head(h_norm)
        out = torch.empty(B, self.input_dim, device=h_norm.device, dtype=mkt_out.dtype)
        out[:, self._mkt_idx] = mkt_out
        out[:, self._res_idx] = res_out
        return out

    def forward(
        self,
        x: torch.Tensor,
        level_idx: Optional[torch.Tensor] = None,
        class_idx: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B = x.shape[0]
        h = self.input_proj(x)   

        level_h: Optional[torch.Tensor] = None
        if self._noise_cond and level_idx is not None:
            if level_idx.dim() == 0:
                level_idx = level_idx.expand(B)
            level_h = self.level_emb(level_idx)   

        class_h: Optional[torch.Tensor] = None
        if self._class_cond and class_idx is not None:
            class_h = self.class_emb(class_idx)   

        zeros = torch.zeros(B, h.shape[-1], device=x.device, dtype=x.dtype)

        for i, block in enumerate(self.blocks):
            gamma = zeros
            beta  = zeros
            if level_h is not None:
                g, b = self.film_layers[i](level_h).chunk(2, dim=-1)
                gamma = gamma + g
                beta  = beta  + b
            if class_h is not None:
                g, b = self.class_film[i](class_h).chunk(2, dim=-1)
                gamma = gamma + g
                beta  = beta  + b
            h = block(h, gamma, beta)

        h_out = self.out_norm(h)
        if self._split_heads:
            score = self._assemble(h_out, self.out_mkt_head, self.out_res_head)
        else:
            score = self.out_head(h_out)           

        if self.dual_head:
            h_aux = self.aux_norm(h)
            if self._split_heads:
                aux = self._assemble(h_aux, self.aux_mkt_head, self.aux_res_head)
            elif self.dual_head_mode == 'scalar':
                aux = F.softplus(self.aux_head(h_aux)) + 1e-6
            else:
                aux = self.aux_head(h_aux)
            return score, aux

        return score

class _Tower(nn.Module):
    """
    Single MLP tower with FiLM conditioning on noise level and class.
    Used as a building block for TwoTowerScoreNet.
    """

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int,
                 num_layers: int, num_levels: int, dropout: float,
                 dual_head: bool, class_cond: bool, num_classes: int):
        super().__init__()
        self.dual_head = dual_head
        emb_dim = 128

        self.level_emb = nn.Sequential(
            nn.Embedding(num_levels, emb_dim),
            nn.Linear(emb_dim, hidden_dim),
            nn.SiLU(),
        )
        self.film_layers = nn.ModuleList([
            nn.Linear(hidden_dim, 2 * hidden_dim) for _ in range(num_layers)
        ])

        self._class_cond = class_cond and (num_classes > 0)
        if self._class_cond:
            self.class_emb = nn.Sequential(
                nn.Embedding(num_classes, emb_dim),
                nn.Linear(emb_dim, hidden_dim),
                nn.SiLU(),
            )
            self.class_film = nn.ModuleList([
                nn.Linear(hidden_dim, 2 * hidden_dim) for _ in range(num_layers)
            ])

        self.input_proj = nn.Linear(in_dim, hidden_dim)
        self.blocks = nn.ModuleList([
            MLPResBlock(hidden_dim, dropout) for _ in range(num_layers)
        ])
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_head = nn.Linear(hidden_dim, out_dim)
        nn.init.zeros_(self.out_head.weight)
        if self.out_head.bias is not None:
            nn.init.zeros_(self.out_head.bias)

        if dual_head:
            self.aux_norm = nn.LayerNorm(hidden_dim)
            self.aux_head = nn.Linear(hidden_dim, out_dim)
            nn.init.zeros_(self.aux_head.weight)
            if self.aux_head.bias is not None:
                nn.init.zeros_(self.aux_head.bias)

    def forward(self, x: torch.Tensor,
                level_idx: Optional[torch.Tensor],
                class_idx: Optional[torch.Tensor] = None):
        B = x.shape[0]
        h = self.input_proj(x)

        if level_idx is not None:
            if level_idx.dim() == 0:
                level_idx = level_idx.expand(B)
            level_h = self.level_emb(level_idx)
        else:
            level_h = None

        class_h = None
        if self._class_cond and class_idx is not None:
            class_h = self.class_emb(class_idx)

        zeros = torch.zeros(B, h.shape[-1], device=x.device, dtype=x.dtype)
        for i, block in enumerate(self.blocks):
            gamma, beta = zeros, zeros
            if level_h is not None:
                g, b = self.film_layers[i](level_h).chunk(2, dim=-1)
                gamma = gamma + g
                beta  = beta  + b
            if class_h is not None:
                g, b = self.class_film[i](class_h).chunk(2, dim=-1)
                gamma = gamma + g
                beta  = beta  + b
            h = block(h, gamma, beta)

        score = self.out_head(self.out_norm(h))
        if self.dual_head:
            aux = self.aux_head(self.aux_norm(h))
            return score, aux
        return score

class TwoTowerScoreNet(nn.Module):
    """
    Two-tower score network for factor-decomposed financial windows.

    Market tower:   s_m = f_m(x_m, σ, y)
    Residual tower: s_ε = f_ε([x_ε ; x_m], σ, y)   ← x_m as extra conditioning

    Gradient isolation: market tower backbone is only updated by market-position loss;
    residual tower backbone is only updated by residual-position loss.
    Each tower has independent FiLM embeddings (no shared backbone parameters).

    orth_project=True: the residual score is projected to the cross-sectional
    orthogonal complement at each forward pass, preventing the residual tower
    from reconstructing the market mode.

    Interface is identical to MLPScoreNet (same forward signature and return shape).
    """

    def __init__(
        self,
        input_dim: int,
        n_channels: int,
        window_len: int,
        hidden_dim_m: int = 256,
        num_layers_m: int = 4,
        hidden_dim_e: int = 1024,
        num_layers_e: int = 6,
        num_levels: int = 25,
        dropout: float = 0.1,
        dual_head: bool = True,
        dual_head_mode: str = 'vector',
        prediction_target: str = 'unconditional',
        class_cond: bool = False,
        num_classes: int = 0,
        orth_project: bool = True,
    ):
        super().__init__()
        self.input_dim         = input_dim
        self.n_channels        = n_channels          
        self.window_len        = window_len           
        self.dual_head         = dual_head
        self.dual_head_mode    = dual_head_mode
        self.prediction_target = prediction_target
        self._class_cond       = class_cond and (num_classes > 0)
        self.orth_project      = orth_project

        self.dim_m = window_len                           
        self.dim_e = window_len * (n_channels - 1)        

        self.market_tower = _Tower(
            in_dim     = self.dim_m,
            hidden_dim = hidden_dim_m,
            out_dim    = self.dim_m,
            num_layers = num_layers_m,
            num_levels = num_levels,
            dropout    = dropout,
            dual_head  = dual_head,
            class_cond = class_cond,
            num_classes= num_classes,
        )

        self.residual_tower = _Tower(
            in_dim     = self.dim_e + self.dim_m,    
            hidden_dim = hidden_dim_e,
            out_dim    = self.dim_e,
            num_layers = num_layers_e,
            num_levels = num_levels,
            dropout    = dropout,
            dual_head  = dual_head,
            class_cond = class_cond,
            num_classes= num_classes,
        )

    def _split(self, x: torch.Tensor):
        """(B, L*C) → x_m (B, L),  x_e (B, L*(C-1))"""
        B    = x.shape[0]
        x_3d = x.view(B, self.window_len, self.n_channels)
        x_m  = x_3d[:, :, 0].reshape(B, self.dim_m)
        x_e  = x_3d[:, :, 1:].reshape(B, self.dim_e)
        return x_m, x_e

    def _assemble(self, s_m: torch.Tensor, s_e: torch.Tensor) -> torch.Tensor:
        """s_m (B, L), s_e (B, L*(C-1)) → (B, L*C)"""
        B    = s_m.shape[0]
        s_3d = torch.empty(B, self.window_len, self.n_channels,
                           device=s_m.device, dtype=s_m.dtype)
        s_3d[:, :, 0]  = s_m.view(B, self.window_len)
        s_3d[:, :, 1:] = s_e.view(B, self.window_len, self.n_channels - 1)
        return s_3d.view(B, -1)

    def _project_orth(self, s_e: torch.Tensor) -> torch.Tensor:
        """Remove cross-sectional mean so s_ε ⊥ market mode at every time step."""
        B    = s_e.shape[0]
        s_3d = s_e.view(B, self.window_len, self.n_channels - 1)
        s_3d = s_3d - s_3d.mean(dim=-1, keepdim=True)
        return s_3d.view(B, -1)

    def forward(
        self,
        x: torch.Tensor,
        level_idx: Optional[torch.Tensor] = None,
        class_idx: Optional[torch.Tensor] = None,
    ):
        x_m, x_e  = self._split(x)
        x_e_cond   = torch.cat([x_e, x_m], dim=-1)   

        out_m = self.market_tower(x_m, level_idx, class_idx)

        out_e = self.residual_tower(x_e_cond, level_idx, class_idx)

        if self.dual_head:
            s_m, aux_m = out_m
            s_e, aux_e = out_e
            if self.orth_project:
                s_e   = self._project_orth(s_e)
                aux_e = self._project_orth(aux_e)
            return self._assemble(s_m, s_e), self._assemble(aux_m, aux_e)
        else:
            if self.orth_project:
                out_e = self._project_orth(out_e)
            return self._assemble(out_m, out_e)
