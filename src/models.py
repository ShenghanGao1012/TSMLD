"""
U-Net architecture for score-based models
Based on the architecture from SMLD/NCSN papers
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, List, Tuple, Union

def get_channel_multipliers(depth: int) -> List[int]:
    """
    Generate channel multipliers based on network depth.

    Args:
        depth: Network depth (number of downsampling levels)

    Returns:
        List of channel multipliers for each level

    Examples:
        depth=3 -> [1, 2, 4]
        depth=4 -> [1, 2, 2, 4]
        depth=5 -> [1, 2, 2, 2, 4]
    """
    if depth == 3:
        return [1, 2, 4]
    elif depth == 4:
        return [1, 2, 2, 4]
    elif depth == 5:
        return [1, 2, 2, 2, 4]
    else:

        return [1] + [2] * (depth - 2) + [4]

def dilated_conv3x3(in_planes: int, out_planes: int, dilation: int = 1, bias: bool = True) -> nn.Conv2d:
    """
    3x3 convolution with dilation (following Yang Song's SMLD implementation).

    Args:
        in_planes: Number of input channels
        out_planes: Number of output channels
        dilation: Dilation rate (default: 1 for standard convolution)
        bias: Whether to use bias (default: True)

    Returns:
        nn.Conv2d layer with specified dilation

    Note:
        Padding is set equal to dilation to maintain spatial dimensions.
    """
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, padding=dilation,
                     dilation=dilation, bias=bias)

class SinusoidalPositionEmbeddings(nn.Module):
    """Sinusoidal position embeddings for time/noise level conditioning"""
    
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
    
    def forward(self, time: torch.Tensor) -> torch.Tensor:
        device = time.device
        half_dim = self.dim // 2
        embeddings = np.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings

class ConditionalBatchNorm2d(nn.Module):
    """
    Conditional Batch Normalization (Yang Song's original NCSN)

    Applies batch normalization with noise-level-dependent affine parameters.
    z = gamma[i] * BN(x) + beta[i]

    This is the normalization used in Yang Song's original NCSN implementation.
    """
    def __init__(self, num_features: int, num_classes: int, eps: float = 1e-5):
        super().__init__()
        self.num_features = num_features
        self.num_classes = num_classes

        self.bn = nn.BatchNorm2d(num_features, eps=eps, affine=False)

        self.gamma = nn.Embedding(num_classes, num_features)
        self.beta = nn.Embedding(num_classes, num_features)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.ones_(self.gamma.weight)
        nn.init.zeros_(self.beta.weight)

    def forward(self, x: torch.Tensor, y: Union[int, torch.Tensor]) -> torch.Tensor:
        """
        Args:
            x: Input tensor (B, C, H, W)
            y: Noise level index (scalar int or tensor)
        """

        x_norm = self.bn(x)  

        if isinstance(y, int):
            batch_size = x.shape[0]
            y = torch.full((batch_size,), y, dtype=torch.long, device=x.device)
        elif y.dim() == 0:  
            batch_size = x.shape[0]
            y = y.unsqueeze(0).expand(batch_size).to(x.device)

        gamma = self.gamma(y)  
        beta = self.beta(y)    

        gamma = gamma.view(-1, self.num_features, 1, 1)
        beta = beta.view(-1, self.num_features, 1, 1)

        out = gamma * x_norm + beta

        return out

class CondInstanceNorm2dPlus(nn.Module):
    """
    Conditional Instance Normalization++ (CondInstanceNorm++)
    From NCSNv2 paper Appendix A.1

    Adds learnable alpha parameter to preserve mean information:
    z_k = gamma[i,k] * (x_k - mu_k)/s_k + beta[i,k] + alpha[i,k] * (mu_k - m)/v
    """
    def __init__(self, num_features: int, num_classes: int, bias: bool = True):
        super().__init__()
        self.num_features = num_features
        self.num_classes = num_classes
        self.bias = bias

        self.gamma = nn.Parameter(torch.Tensor(num_classes, num_features))
        self.beta = nn.Parameter(torch.Tensor(num_classes, num_features))
        self.alpha = nn.Parameter(torch.Tensor(num_classes, num_features))

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.ones_(self.gamma)
        nn.init.zeros_(self.beta)
        nn.init.zeros_(self.alpha)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor (B, C, H, W)
            y: Noise level indices (B,) or scalar
        """

        mu = x.mean(dim=[2, 3], keepdim=True)  
        s = torch.sqrt(x.var(dim=[2, 3], keepdim=True) + 1e-5)  

        m = mu.mean(dim=1, keepdim=True)  
        v = torch.sqrt(mu.var(dim=1, keepdim=True) + 1e-5)  

        if isinstance(y, int) or y.dim() == 0:
            gamma = self.gamma[y].view(1, -1, 1, 1)  
            beta = self.beta[y].view(1, -1, 1, 1)
            alpha = self.alpha[y].view(1, -1, 1, 1)
        else:
            batch_size = y.size(0)
            gamma = self.gamma[y].view(batch_size, -1, 1, 1)  
            beta = self.beta[y].view(batch_size, -1, 1, 1)
            alpha = self.alpha[y].view(batch_size, -1, 1, 1)

        out = gamma * (x - mu) / s + beta + alpha * (mu - m) / v

        return out

class ResBlock(nn.Module):
    """
    Pre-activation Residual Block with configurable normalization
    Supports both ConditionalBatchNorm (Yang Song NCSN) and CondInstanceNorm++ (NCSNv2)

    Structure: Norm -> Activation -> Conv -> Norm -> Activation -> Conv -> Skip
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_classes: int = 10,  
        dropout: float = 0.0,
        use_attention: bool = False,
        num_heads: int = 4,
        dilation: int = 1,
        downsample: bool = False,
        upsample: bool = False,
        normalization: str = 'batch_norm'  
    ):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.downsample = downsample
        self.upsample = upsample

        if normalization == 'batch_norm':
            self.norm1 = ConditionalBatchNorm2d(in_channels, num_classes)
        else:  
            self.norm1 = CondInstanceNorm2dPlus(in_channels, num_classes)
        self.act1 = nn.ELU()

        if dilation > 1:
            self.conv1 = dilated_conv3x3(in_channels, out_channels, dilation=dilation)
        else:
            self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=True)

        if normalization == 'batch_norm':
            self.norm2 = ConditionalBatchNorm2d(out_channels, num_classes)
        else:  
            self.norm2 = CondInstanceNorm2dPlus(out_channels, num_classes)
        self.act2 = nn.ELU()

        if dilation > 1:
            self.conv2 = dilated_conv3x3(out_channels, out_channels, dilation=dilation)
        else:
            self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=True)

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        if in_channels != out_channels or downsample or upsample:
            if dilation > 1 and in_channels != out_channels:
                self.skip = dilated_conv3x3(in_channels, out_channels, dilation=dilation)
            else:
                self.skip = nn.Conv2d(in_channels, out_channels, 1, bias=True)
        else:
            self.skip = nn.Identity()

        if downsample or upsample:
            if normalization == 'batch_norm':
                self.norm_pool = ConditionalBatchNorm2d(out_channels, num_classes)
            else:  
                self.norm_pool = CondInstanceNorm2dPlus(out_channels, num_classes)
            self.act_pool = nn.ELU()

        if downsample:

            self.pool = nn.AvgPool2d(2, 2)
        elif upsample:

            self.upsample_layer = nn.Upsample(scale_factor=2, mode='nearest')

        self.use_attention = use_attention
        if use_attention:
            self.attention = SelfAttention(out_channels, num_heads, num_classes)

    def forward(
        self,
        x: torch.Tensor,
        noise_level: Union[int, torch.Tensor]
    ) -> torch.Tensor:
        """
        Args:
            x: Input tensor (B, C, H, W)
            noise_level: Index of noise level
                        - int: single noise level for all samples
                        - Tensor (B,): per-sample noise levels
        """

        h = self.norm1(x, noise_level)
        h = self.act1(h)
        h = self.conv1(h)

        h = self.norm2(h, noise_level)
        h = self.act2(h)
        h = self.dropout(h)
        h = self.conv2(h)

        skip = self.skip(x)

        if self.downsample:
            h = self.norm_pool(h, noise_level)
            h = self.act_pool(h)
            h = self.pool(h)
            skip = self.pool(skip)
        elif self.upsample:
            h = self.norm_pool(h, noise_level)
            h = self.act_pool(h)
            h = self.upsample_layer(h)
            skip = self.upsample_layer(skip)

        out = h + skip

        if self.use_attention:
            out = self.attention(out, noise_level)

        return out

class SelfAttention(nn.Module):
    """Self-attention module with CondInstanceNorm++"""

    def __init__(self, channels: int, num_heads: int = 4, num_classes: int = 10):
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads

        self.norm = CondInstanceNorm2dPlus(channels, num_classes)
        self.qkv = nn.Conv2d(channels, channels * 3, 1, bias=True)
        self.proj = nn.Conv2d(channels, channels, 1, bias=True)

    def forward(self, x: torch.Tensor, noise_level: int) -> torch.Tensor:
        B, C, H, W = x.shape

        h = self.norm(x, noise_level)
        qkv = self.qkv(h)
        q, k, v = qkv.chunk(3, dim=1)

        q = q.view(B, self.num_heads, self.head_dim, H * W)
        k = k.view(B, self.num_heads, self.head_dim, H * W)
        v = v.view(B, self.num_heads, self.head_dim, H * W)

        attn = torch.einsum('bhcq,bhck->bhqk', q, k) * (self.head_dim ** -0.5)
        attn = F.softmax(attn, dim=-1)

        out = torch.einsum('bhqk,bhck->bhcq', attn, v)
        out = out.reshape(B, C, H, W)

        return x + self.proj(out)

class RefineNetNCSN(nn.Module):
    """
    RefineNet-style architecture for NCSNv2 (Yang Song's implementation)

    For MNIST (28x28):
    - Single initial downsampling to 14x14
    - Then use dilated convolutions (1→2→4) to maintain resolution
    - This naturally fits 28×28 without needing multiple downsampling steps

    Architecture from Appendix A.3:
    - 4-cascaded RefineNet
    - Pre-activation residual blocks
    - CondInstanceNorm++ instead of BatchNorm
    - Average pooling instead of max pooling
    - ELU activation
    - Dilated convolutions (except first downsample layer)
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: Optional[int] = None,
        channels: int = 64,  
        num_res_blocks: int = 2,
        dropout: float = 0.0,
        attention_resolutions: List[int] = [],  
        image_size: int = 28,
        num_classes: int = 10,  
        use_single_downsample: bool = True,  
        normalization: str = 'batch_norm',  
        logit_transform: bool = False  
    ):
        super().__init__()

        if out_channels is None:
            out_channels = in_channels

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.channels = channels
        self.num_res_blocks = num_res_blocks
        self.dropout = dropout
        self.image_size = image_size
        self.num_classes = num_classes
        self.use_single_downsample = use_single_downsample
        self.normalization = normalization
        self.logit_transform = logit_transform

        if use_single_downsample:

            self.num_levels = 4
            self.channel_mults = [1, 2, 2, 2]  
            self.dilation_rates = [1, 2, 4, 8]  
            self.downsample_at_level = [True, False, False, False]  
        else:

            self.num_levels = 4
            self.channel_mults = [1, 2, 2, 4]
            self.dilation_rates = [1, 2, 4, 8]  
            self.downsample_at_level = [True, True, True, False]

        self.init_conv = nn.Conv2d(in_channels, channels, 3, padding=1, bias=True)

        self.encoder_blocks = nn.ModuleList()
        ch = channels
        self.ch_list = [ch]  

        for level in range(self.num_levels):
            ch_out = channels * self.channel_mults[level]
            dilation = self.dilation_rates[level]
            downsample = self.downsample_at_level[level]

            for _ in range(num_res_blocks):
                self.encoder_blocks.append(
                    ResBlock(
                        in_channels=ch,
                        out_channels=ch_out,
                        num_classes=num_classes,
                        dropout=dropout,
                        dilation=dilation,
                        downsample=False,
                        normalization=normalization
                    )
                )
                ch = ch_out

            if downsample and level < self.num_levels - 1:
                self.encoder_blocks.append(
                    ResBlock(
                        in_channels=ch,
                        out_channels=ch,
                        num_classes=num_classes,
                        dropout=dropout,
                        dilation=1,  
                        downsample=True,
                        normalization=normalization
                    )
                )

            self.ch_list.append(ch)

        self.middle_block1 = ResBlock(ch, ch, num_classes, dropout, use_attention=False, dilation=self.dilation_rates[-1], normalization=normalization)
        self.middle_block2 = ResBlock(ch, ch, num_classes, dropout, use_attention=False, dilation=self.dilation_rates[-1], normalization=normalization)

        self.decoder_blocks = nn.ModuleList()

        for level in reversed(range(self.num_levels)):
            ch_out = channels * self.channel_mults[level]
            dilation = self.dilation_rates[level]
            upsample = self.downsample_at_level[level]

            if upsample and level < self.num_levels - 1:
                self.decoder_blocks.append(
                    ResBlock(
                        in_channels=ch,
                        out_channels=ch,
                        num_classes=num_classes,
                        dropout=dropout,
                        dilation=1,
                        upsample=True,
                        normalization=normalization
                    )
                )

            self.decoder_blocks.append(
                ResBlock(
                    in_channels=ch + self.ch_list[level + 1],  
                    out_channels=ch_out,
                    num_classes=num_classes,
                    dropout=dropout,
                    dilation=dilation,
                    downsample=False,
                    normalization=normalization
                )
            )
            ch = ch_out

            for _ in range(num_res_blocks):
                self.decoder_blocks.append(
                    ResBlock(
                        in_channels=ch,
                        out_channels=ch_out,
                        num_classes=num_classes,
                        dropout=dropout,
                        dilation=dilation,
                        downsample=False,
                        normalization=normalization
                    )
                )
                ch = ch_out

        if normalization == 'batch_norm':
            self.final_norm = ConditionalBatchNorm2d(ch, num_classes)
        else:  
            self.final_norm = CondInstanceNorm2dPlus(ch, num_classes)
        self.final_act = nn.ELU()

        self.dual_head = getattr(self, '_dual_head', False)  
        self.final_conv_log = nn.Conv2d(ch, out_channels, 3, padding=1, bias=True)
        self.final_conv_qlog = nn.Conv2d(ch, out_channels, 3, padding=1, bias=True)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
    
    def forward(
        self,
        x: torch.Tensor,
        sigma: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass of RefineNet-style NCSN

        Args:
            x: Input images (B, C, H, W)
            sigma: Noise level indices (B,) or scalar
                  - Tensor (B,): per-sample noise level indices (following Yang Song)
                  - int/float: single noise level for all samples

        Returns:
            Score estimate (B, C, H, W)
        """
        batch_size = x.shape[0]

        if sigma is not None:
            if isinstance(sigma, (int, float)):

                noise_level = int(sigma) if sigma < self.num_classes else 0
            elif sigma.dim() == 0:

                noise_level = int(sigma.item()) if sigma.item() < self.num_classes else 0
            else:

                noise_level = sigma.long()

                noise_level = torch.clamp(noise_level, 0, self.num_classes - 1)
        else:
            noise_level = 0

        if not self.logit_transform:
            x = 2 * x - 1.

        h = self.init_conv(x)

        skips = []
        block_idx = 0

        for level in range(self.num_levels):

            for _ in range(self.num_res_blocks):
                h = self.encoder_blocks[block_idx](h, noise_level)
                block_idx += 1

            skips.append(h)

            if self.downsample_at_level[level] and level < self.num_levels - 1:
                h = self.encoder_blocks[block_idx](h, noise_level)
                block_idx += 1

        h = self.middle_block1(h, noise_level)
        h = self.middle_block2(h, noise_level)

        block_idx = 0

        for level in reversed(range(self.num_levels)):

            skip = skips.pop()

            if self.downsample_at_level[level] and level < self.num_levels - 1:
                h = self.decoder_blocks[block_idx](h, noise_level)
                block_idx += 1

            if h.shape[2:] != skip.shape[2:]:

                if h.shape[2] < skip.shape[2]:  
                    skip = F.adaptive_avg_pool2d(skip, h.shape[2:])
                else:  
                    skip = F.interpolate(skip, size=h.shape[2:], mode='nearest')
            h = torch.cat([h, skip], dim=1)

            h = self.decoder_blocks[block_idx](h, noise_level)
            block_idx += 1

            for _ in range(self.num_res_blocks):
                h = self.decoder_blocks[block_idx](h, noise_level)
                block_idx += 1

        h = self.final_norm(h, noise_level)
        h = self.final_act(h)

        score_log = self.final_conv_log(h)
        score_qlog = self.final_conv_qlog(h)

        if score_log.shape[2:] != x.shape[2:]:
            score_log = F.interpolate(score_log, size=x.shape[2:], mode='bilinear', align_corners=False)
            score_qlog = F.interpolate(score_qlog, size=x.shape[2:], mode='bilinear', align_corners=False)

        if self.dual_head:
            return score_log, score_qlog
        else:
            return score_log

UNet = RefineNetNCSN

def test_ncsn():
    """Test RefineNet-NCSN model"""
    print("Testing RefineNet-NCSN Model (NCSNv2 Architecture)")
    print("-" * 60)

    device = torch.device('cpu')
    batch_size = 2

    print("\n=== Testing MNIST configuration ===")
    print("Architecture: Single downsample (28×28 → 14×14) + Dilated Conv (1→2→4)")

    model_mnist = RefineNetNCSN(
        in_channels=1,
        out_channels=1,
        channels=64,
        num_res_blocks=2,
        dropout=0.0,
        attention_resolutions=[],
        image_size=28,
        num_classes=10,
        use_single_downsample=True  
    ).to(device)

    x_mnist = torch.randn(batch_size, 1, 28, 28).to(device)
    noise_level = torch.tensor([0, 5]).to(device)  

    with torch.no_grad():
        score_mnist = model_mnist(x_mnist, noise_level)

    print(f"  Input shape: {x_mnist.shape}")
    print(f"  Output shape: {score_mnist.shape}")
    print(f"  Model parameters: {sum(p.numel() for p in model_mnist.parameters()):,}")
    print(f"  Output mean: {score_mnist.mean():.4f}")
    print(f"  Output std: {score_mnist.std():.4f}")

    print("\n=== Testing CIFAR-10 configuration ===")
    print("Architecture: Multi-scale downsampling + Dilated Conv")

    model_cifar = RefineNetNCSN(
        in_channels=3,
        out_channels=3,
        channels=128,
        num_res_blocks=2,
        dropout=0.0,
        attention_resolutions=[],
        image_size=32,
        num_classes=10,
        use_single_downsample=False  
    ).to(device)

    x_cifar = torch.randn(batch_size, 3, 32, 32).to(device)

    with torch.no_grad():
        score_cifar = model_cifar(x_cifar, noise_level)

    print(f"  Input shape: {x_cifar.shape}")
    print(f"  Output shape: {score_cifar.shape}")
    print(f"  Model parameters: {sum(p.numel() for p in model_cifar.parameters()):,}")
    print(f"  Output mean: {score_cifar.mean():.4f}")
    print(f"  Output std: {score_cifar.std():.4f}")

    print("\n" + "=" * 60)
    print("✓ All tests passed!")
    print("=" * 60)

def conv3x3(in_planes, out_planes, stride=1, bias=False):
    """3x3 convolution with padding"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=1, bias=bias)

def conv1x1(in_planes, out_planes, stride=1, bias=False):
    """1x1 convolution"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride,
                     padding=0, bias=bias)

class ConditionalInstanceNorm2d(nn.Module):
    """Conditional Instance Normalization"""
    def __init__(self, num_features, num_classes, bias=True):
        super().__init__()
        self.num_features = num_features
        self.bias = bias
        self.instance_norm = nn.InstanceNorm2d(num_features, affine=False, track_running_stats=False)
        if bias:
            self.embed = nn.Embedding(num_classes, num_features * 2)
            self.embed.weight.data[:, :num_features].uniform_()  
            self.embed.weight.data[:, num_features:].zero_()  
        else:
            self.embed = nn.Embedding(num_classes, num_features)
            self.embed.weight.data.uniform_()

    def forward(self, x, y):
        h = self.instance_norm(x)
        if self.bias:
            gamma, beta = self.embed(y).chunk(2, dim=-1)
            out = gamma.view(-1, self.num_features, 1, 1) * h + beta.view(-1, self.num_features, 1, 1)
        else:
            gamma = self.embed(y)
            out = gamma.view(-1, self.num_features, 1, 1) * h
        return out

class ConditionalInstanceNorm2dPlus(nn.Module):
    """
    Conditional Instance Normalization++ (CondInstanceNorm++)
    From NCSNv2 paper - adds alpha parameter to preserve mean information
    """
    def __init__(self, num_features, num_classes, bias=True):
        super().__init__()
        self.num_features = num_features
        self.bias = bias
        self.instance_norm = nn.InstanceNorm2d(num_features, affine=False, track_running_stats=False)
        if bias:
            self.embed = nn.Embedding(num_classes, num_features * 3)
            self.embed.weight.data[:, :2 * num_features].normal_(1, 0.02)  
            self.embed.weight.data[:, 2 * num_features:].zero_()  
        else:
            self.embed = nn.Embedding(num_classes, 2 * num_features)
            self.embed.weight.data.normal_(1, 0.02)

    def forward(self, x, y):
        means = torch.mean(x, dim=(2, 3))
        m = torch.mean(means, dim=-1, keepdim=True)
        v = torch.var(means, dim=-1, keepdim=True)
        means = (means - m) / (torch.sqrt(v + 1e-5))
        h = self.instance_norm(x)

        if self.bias:
            gamma, alpha, beta = self.embed(y).chunk(3, dim=-1)
            h = h + means[..., None, None] * alpha[..., None, None]
            out = gamma.view(-1, self.num_features, 1, 1) * h + beta.view(-1, self.num_features, 1, 1)
        else:
            gamma, alpha = self.embed(y).chunk(2, dim=-1)
            h = h + means[..., None, None] * alpha[..., None, None]
            out = gamma.view(-1, self.num_features, 1, 1) * h
        return out

class CondRCUBlock(nn.Module):
    """Conditional Residual Conv Unit (RCU) Block"""
    def __init__(self, features, n_blocks, n_stages, num_classes, normalizer, act=nn.ELU()):
        super().__init__()

        for i in range(n_blocks):
            for j in range(n_stages):
                setattr(self, '{}_{}_norm'.format(i + 1, j + 1), normalizer(features, num_classes, bias=True))
                setattr(self, '{}_{}_conv'.format(i + 1, j + 1),
                        conv3x3(features, features, stride=1, bias=False))

        self.stride = 1
        self.n_blocks = n_blocks
        self.n_stages = n_stages
        self.act = act

    def forward(self, x, y):
        for i in range(self.n_blocks):
            residual = x
            for j in range(self.n_stages):
                x = getattr(self, '{}_{}_norm'.format(i + 1, j + 1))(x, y)
                x = self.act(x)
                x = getattr(self, '{}_{}_conv'.format(i + 1, j + 1))(x)
            x += residual
        return x

class CondMSFBlock(nn.Module):
    """Conditional Multi-Scale Fusion (MSF) Block"""
    def __init__(self, in_planes, features, num_classes, normalizer):
        """
        :param in_planes: list/tuple of input planes from different paths
        """
        super().__init__()
        assert isinstance(in_planes, list) or isinstance(in_planes, tuple)

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.features = features

        for i in range(len(in_planes)):
            self.convs.append(conv3x3(in_planes[i], features, stride=1, bias=True))
            self.norms.append(normalizer(in_planes[i], num_classes, bias=True))

    def forward(self, xs, y, shape):
        sums = torch.zeros(xs[0].shape[0], self.features, *shape, device=xs[0].device)
        for i in range(len(self.convs)):
            h = self.norms[i](xs[i], y)
            h = self.convs[i](h)
            h = F.interpolate(h, size=shape, mode='bilinear', align_corners=True)
            sums += h
        return sums

class CondCRPBlock(nn.Module):
    """Conditional Chained Residual Pooling (CRP) Block"""
    def __init__(self, features, n_stages, num_classes, normalizer, act=nn.ELU()):
        super().__init__()
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for i in range(n_stages):
            self.norms.append(normalizer(features, num_classes, bias=True))
            self.convs.append(conv3x3(features, features, stride=1, bias=False))
        self.n_stages = n_stages
        self.maxpool = nn.AvgPool2d(kernel_size=5, stride=1, padding=2)
        self.act = act

    def forward(self, x, y):
        x = self.act(x)
        path = x
        for i in range(self.n_stages):
            path = self.norms[i](path, y)
            path = self.maxpool(path)
            path = self.convs[i](path)
            x = path + x
        return x

class CondRefineBlock(nn.Module):
    """Conditional RefineNet Block - combines RCU, MSF, and CRP"""
    def __init__(self, in_planes, features, num_classes, normalizer, act=nn.ELU(), start=False, end=False):
        super().__init__()

        assert isinstance(in_planes, tuple) or isinstance(in_planes, list)
        self.n_blocks = n_blocks = len(in_planes)

        self.adapt_convs = nn.ModuleList()
        for i in range(n_blocks):
            self.adapt_convs.append(
                CondRCUBlock(in_planes[i], 2, 2, num_classes, normalizer, act)
            )

        self.output_convs = CondRCUBlock(features, 3 if end else 1, 2, num_classes, normalizer, act)

        if not start:
            self.msf = CondMSFBlock(in_planes, features, num_classes, normalizer)

        self.crp = CondCRPBlock(features, 2, num_classes, normalizer, act)

    def forward(self, xs, y, output_shape):
        assert isinstance(xs, tuple) or isinstance(xs, list)
        hs = []
        for i in range(len(xs)):
            h = self.adapt_convs[i](xs[i], y)
            hs.append(h)

        if self.n_blocks > 1:
            h = self.msf(hs, y, output_shape)
        else:
            h = hs[0]

        h = self.crp(h, y)
        h = self.output_convs(h, y)

        return h

class ConvMeanPool(nn.Module):
    """Conv followed by mean pooling for downsampling"""
    def __init__(self, input_dim, output_dim, kernel_size=3, biases=True, adjust_padding=False):
        super().__init__()
        if not adjust_padding:
            self.conv = nn.Conv2d(input_dim, output_dim, kernel_size, stride=1, padding=kernel_size // 2, bias=biases)
        else:
            self.conv = nn.Sequential(
                nn.ZeroPad2d((1, 0, 1, 0)),
                nn.Conv2d(input_dim, output_dim, kernel_size, stride=1, padding=kernel_size // 2, bias=biases)
            )

    def forward(self, inputs):
        output = self.conv(inputs)
        output = sum(
            [output[:, :, ::2, ::2], output[:, :, 1::2, ::2], output[:, :, ::2, 1::2], output[:, :, 1::2, 1::2]]) / 4.
        return output

class InstanceNorm2dPlus(nn.Module):
    """
    Instance Normalization++ (non-conditional version)
    From NCSNv2 paper - preserves mean information via alpha parameter
    """
    def __init__(self, num_features, bias=True):
        super().__init__()
        self.num_features = num_features
        self.bias = bias
        self.instance_norm = nn.InstanceNorm2d(num_features, affine=False, track_running_stats=False)

        self.gamma = nn.Parameter(torch.ones(num_features))
        self.alpha = nn.Parameter(torch.zeros(num_features))
        if bias:
            self.beta = nn.Parameter(torch.zeros(num_features))

    def forward(self, x):
        means = torch.mean(x, dim=(2, 3))
        m = torch.mean(means, dim=-1, keepdim=True)
        v = torch.var(means, dim=-1, keepdim=True)
        means = (means - m) / (torch.sqrt(v + 1e-5))
        h = self.instance_norm(x)

        h = h + means[..., None, None] * self.alpha[None, :, None, None]
        out = self.gamma[None, :, None, None] * h
        if self.bias:
            out = out + self.beta[None, :, None, None]
        return out

class RCUBlock(nn.Module):
    """Residual Conv Unit (RCU) Block - non-conditional version"""
    def __init__(self, features, n_blocks, n_stages, act=nn.ELU()):
        super().__init__()

        for i in range(n_blocks):
            for j in range(n_stages):
                setattr(self, '{}_{}_norm'.format(i + 1, j + 1), InstanceNorm2dPlus(features))
                setattr(self, '{}_{}_conv'.format(i + 1, j + 1),
                        conv3x3(features, features, stride=1, bias=False))

        self.stride = 1
        self.n_blocks = n_blocks
        self.n_stages = n_stages
        self.act = act

    def forward(self, x):
        for i in range(self.n_blocks):
            residual = x
            for j in range(self.n_stages):
                x = getattr(self, '{}_{}_norm'.format(i + 1, j + 1))(x)
                x = self.act(x)
                x = getattr(self, '{}_{}_conv'.format(i + 1, j + 1))(x)
            x += residual
        return x

class MSFBlock(nn.Module):
    """Multi-Scale Fusion (MSF) Block - non-conditional version"""
    def __init__(self, in_planes, features):
        super().__init__()
        assert isinstance(in_planes, list) or isinstance(in_planes, tuple)

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.features = features

        for i in range(len(in_planes)):
            self.convs.append(conv3x3(in_planes[i], features, stride=1, bias=True))
            self.norms.append(InstanceNorm2dPlus(in_planes[i]))

    def forward(self, xs, shape):
        sums = torch.zeros(xs[0].shape[0], self.features, *shape, device=xs[0].device)
        for i in range(len(self.convs)):
            h = self.norms[i](xs[i])
            h = self.convs[i](h)
            h = F.interpolate(h, size=shape, mode='bilinear', align_corners=True)
            sums += h
        return sums

class CRPBlock(nn.Module):
    """Chained Residual Pooling (CRP) Block - non-conditional version"""
    def __init__(self, features, n_stages, act=nn.ELU()):
        super().__init__()
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for i in range(n_stages):
            self.norms.append(InstanceNorm2dPlus(features))
            self.convs.append(conv3x3(features, features, stride=1, bias=False))
        self.n_stages = n_stages
        self.maxpool = nn.AvgPool2d(kernel_size=5, stride=1, padding=2)
        self.act = act

    def forward(self, x):
        x = self.act(x)
        path = x
        for i in range(self.n_stages):
            path = self.norms[i](path)
            path = self.maxpool(path)
            path = self.convs[i](path)
            x = path + x
        return x

class RefineBlock(nn.Module):
    """RefineNet Block - non-conditional version"""
    def __init__(self, in_planes, features, act=nn.ELU(), start=False, end=False):
        super().__init__()

        assert isinstance(in_planes, tuple) or isinstance(in_planes, list)
        self.n_blocks = n_blocks = len(in_planes)

        self.adapt_convs = nn.ModuleList()
        for i in range(n_blocks):
            self.adapt_convs.append(RCUBlock(in_planes[i], 2, 2, act))

        self.output_convs = RCUBlock(features, 3 if end else 1, 2, act)

        if not start:
            self.msf = MSFBlock(in_planes, features)

        self.crp = CRPBlock(features, 2, act)
        self.start = start

    def forward(self, xs, output_shape):
        assert isinstance(xs, tuple) or isinstance(xs, list)
        hs = []
        for i in range(len(xs)):
            h = self.adapt_convs[i](xs[i])
            hs.append(h)

        if self.n_blocks > 1:
            h = self.msf(hs, output_shape)
        else:
            h = hs[0]

        h = self.crp(h)
        h = self.output_convs(h)

        return h

class ResidualBlock(nn.Module):
    """Residual Block for RefineNet encoder - non-conditional version"""
    def __init__(self, input_dim, output_dim, resample=None, act=nn.ELU(),
                 adjust_padding=False, dilation=None):
        super().__init__()
        self.non_linearity = act
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.resample = resample

        if resample == 'down':
            if dilation is not None:
                self.conv1 = dilated_conv3x3(input_dim, input_dim, dilation=dilation)
                self.normalize2 = InstanceNorm2dPlus(input_dim)
                self.conv2 = dilated_conv3x3(input_dim, output_dim, dilation=dilation)
                conv_shortcut = lambda in_ch, out_ch: dilated_conv3x3(in_ch, out_ch, dilation=dilation)
            else:
                self.conv1 = nn.Conv2d(input_dim, input_dim, 3, stride=1, padding=1)
                self.normalize2 = InstanceNorm2dPlus(input_dim)
                self.conv2 = ConvMeanPool(input_dim, output_dim, 3, adjust_padding=adjust_padding)
                conv_shortcut = lambda in_ch, out_ch: ConvMeanPool(in_ch, out_ch, kernel_size=1, adjust_padding=adjust_padding)

        elif resample is None:
            if dilation is not None:
                conv_shortcut = lambda in_ch, out_ch: dilated_conv3x3(in_ch, out_ch, dilation=dilation)
                self.conv1 = dilated_conv3x3(input_dim, output_dim, dilation=dilation)
                self.normalize2 = InstanceNorm2dPlus(output_dim)
                self.conv2 = dilated_conv3x3(output_dim, output_dim, dilation=dilation)
            else:
                conv_shortcut = lambda in_ch, out_ch: nn.Conv2d(in_ch, out_ch, kernel_size=1)
                self.conv1 = nn.Conv2d(input_dim, output_dim, kernel_size=3, stride=1, padding=1)
                self.normalize2 = InstanceNorm2dPlus(output_dim)
                self.conv2 = nn.Conv2d(output_dim, output_dim, kernel_size=3, stride=1, padding=1)
        else:
            raise Exception('invalid resample value')

        if output_dim != input_dim or resample is not None:
            self.shortcut = conv_shortcut(input_dim, output_dim)

        self.normalize1 = InstanceNorm2dPlus(input_dim)

    def forward(self, x):
        output = self.normalize1(x)
        output = self.non_linearity(output)
        output = self.conv1(output)
        output = self.normalize2(output)
        output = self.non_linearity(output)
        output = self.conv2(output)

        if self.output_dim == self.input_dim and self.resample is None:
            shortcut = x
        else:
            shortcut = self.shortcut(x)

        return shortcut + output

class ConditionalResidualBlock(nn.Module):
    """Conditional Residual Block for RefineNet encoder"""
    def __init__(self, input_dim, output_dim, num_classes, resample=None, act=nn.ELU(),
                 normalization=None, adjust_padding=False, dilation=None):
        super().__init__()
        self.non_linearity = act
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.resample = resample

        if normalization is None:
            normalization = ConditionalInstanceNorm2dPlus

        if resample == 'down':
            if dilation is not None:
                self.conv1 = dilated_conv3x3(input_dim, input_dim, dilation=dilation)
                self.normalize2 = normalization(input_dim, num_classes)
                self.conv2 = dilated_conv3x3(input_dim, output_dim, dilation=dilation)
                conv_shortcut = lambda in_ch, out_ch: dilated_conv3x3(in_ch, out_ch, dilation=dilation)
            else:
                self.conv1 = nn.Conv2d(input_dim, input_dim, 3, stride=1, padding=1)
                self.normalize2 = normalization(input_dim, num_classes)
                self.conv2 = ConvMeanPool(input_dim, output_dim, 3, adjust_padding=adjust_padding)
                conv_shortcut = lambda in_ch, out_ch: ConvMeanPool(in_ch, out_ch, kernel_size=1, adjust_padding=adjust_padding)

        elif resample is None:
            if dilation is not None:
                conv_shortcut = lambda in_ch, out_ch: dilated_conv3x3(in_ch, out_ch, dilation=dilation)
                self.conv1 = dilated_conv3x3(input_dim, output_dim, dilation=dilation)
                self.normalize2 = normalization(output_dim, num_classes)
                self.conv2 = dilated_conv3x3(output_dim, output_dim, dilation=dilation)
            else:
                conv_shortcut = lambda in_ch, out_ch: nn.Conv2d(in_ch, out_ch, kernel_size=1)
                self.conv1 = nn.Conv2d(input_dim, output_dim, kernel_size=3, stride=1, padding=1)
                self.normalize2 = normalization(output_dim, num_classes)
                self.conv2 = nn.Conv2d(output_dim, output_dim, kernel_size=3, stride=1, padding=1)
        else:
            raise Exception('invalid resample value')

        if output_dim != input_dim or resample is not None:
            self.shortcut = conv_shortcut(input_dim, output_dim)

        self.normalize1 = normalization(input_dim, num_classes)

    def forward(self, x, y):
        output = self.normalize1(x, y)
        output = self.non_linearity(output)
        output = self.conv1(output)
        output = self.normalize2(output, y)
        output = self.non_linearity(output)
        output = self.conv2(output)

        if self.output_dim == self.input_dim and self.resample is None:
            shortcut = x
        else:
            shortcut = self.shortcut(x)

        return shortcut + output

class CondRefineNetDilated(nn.Module):
    """
    True RefineNet architecture from Yang Song's NCSNv2 implementation

    This is the CORRECT implementation matching the paper, with:
    - CondRefineBlock with multi-path fusion
    - CondRCUBlock (Residual Conv Units)
    - CondMSFBlock (Multi-Scale Fusion)
    - CondCRPBlock (Chained Residual Pooling)
    - CondInstanceNorm++ normalization
    """
    def __init__(self, config):
        super().__init__()
        self.logit_transform = config.data.logit_transform
        self.norm = CondInstanceNorm2dPlus  
        self.ngf = ngf = config.model.ngf

        self.num_classes = config.noise.num_levels
        self.act = act = nn.ELU()

        self.begin_conv = nn.Conv2d(config.data.channels, ngf, 3, stride=1, padding=1)
        self.normalizer = self.norm(ngf, self.num_classes)

        self.dual_head = getattr(config.model, 'dual_head', False)
        self.dual_head_mode = getattr(config.model, 'dual_head_mode', 'vector')
        self.end_conv_log = nn.Conv2d(ngf, config.data.channels, 3, stride=1, padding=1)

        if self.dual_head_mode == 'scalar':

            self.scalar_head = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),  
                nn.Flatten(),
                nn.Linear(ngf, ngf // 2),
                nn.ELU(),
                nn.Linear(ngf // 2, 1),
            )
            self.scalar_eps = 1e-6  
        else:

            self.end_conv_qlog = nn.Conv2d(ngf, config.data.channels, 3, stride=1, padding=1)

        self.res1 = nn.ModuleList([
            ConditionalResidualBlock(self.ngf, self.ngf, self.num_classes, resample=None, act=act,
                                    normalization=self.norm),
            ConditionalResidualBlock(self.ngf, self.ngf, self.num_classes, resample=None, act=act,
                                    normalization=self.norm)]
        )

        self.res2 = nn.ModuleList([
            ConditionalResidualBlock(self.ngf, 2 * self.ngf, self.num_classes, resample='down', act=act,
                                    normalization=self.norm),
            ConditionalResidualBlock(2 * self.ngf, 2 * self.ngf, self.num_classes, resample=None, act=act,
                                    normalization=self.norm)]
        )

        self.res3 = nn.ModuleList([
            ConditionalResidualBlock(2 * self.ngf, 2 * self.ngf, self.num_classes, resample='down', act=act,
                                    normalization=self.norm, dilation=2),
            ConditionalResidualBlock(2 * self.ngf, 2 * self.ngf, self.num_classes, resample=None, act=act,
                                    normalization=self.norm, dilation=2)]
        )

        if config.data.image_size == 28:
            self.res4 = nn.ModuleList([
                ConditionalResidualBlock(2 * self.ngf, 2 * self.ngf, self.num_classes, resample='down', act=act,
                                        normalization=self.norm, adjust_padding=True, dilation=4),
                ConditionalResidualBlock(2 * self.ngf, 2 * self.ngf, self.num_classes, resample=None, act=act,
                                        normalization=self.norm, dilation=4)]
            )
        else:
            self.res4 = nn.ModuleList([
                ConditionalResidualBlock(2 * self.ngf, 2 * self.ngf, self.num_classes, resample='down', act=act,
                                        normalization=self.norm, adjust_padding=False, dilation=4),
                ConditionalResidualBlock(2 * self.ngf, 2 * self.ngf, self.num_classes, resample=None, act=act,
                                        normalization=self.norm, dilation=4)]
            )

        self.refine1 = CondRefineBlock([2 * self.ngf], 2 * self.ngf, self.num_classes, self.norm, act=act, start=True)
        self.refine2 = CondRefineBlock([2 * self.ngf, 2 * self.ngf], 2 * self.ngf, self.num_classes, self.norm, act=act)
        self.refine3 = CondRefineBlock([2 * self.ngf, 2 * self.ngf], self.ngf, self.num_classes, self.norm, act=act)
        self.refine4 = CondRefineBlock([self.ngf, self.ngf], self.ngf, self.num_classes, self.norm, act=act, end=True)

    def _compute_cond_module(self, module, x, y):
        for m in module:
            x = m(x, y)
        return x

    def forward(self, x, y):
        """
        Args:
            x: Input tensor (B, C, H, W)
            y: Noise level indices (B,) or scalar
        Returns:
            Score estimate (B, C, H, W)
        """

        if isinstance(y, int):

            batch_size = x.shape[0]
            y = torch.full((batch_size,), y, device=x.device, dtype=torch.long)
        elif isinstance(y, torch.Tensor):
            y = y.to(x.device).long()
            if y.dim() == 0:  
                y = y.expand(x.shape[0])

        if not self.logit_transform:
            x = 2 * x - 1.

        output = self.begin_conv(x)

        layer1 = self._compute_cond_module(self.res1, output, y)
        layer2 = self._compute_cond_module(self.res2, layer1, y)
        layer3 = self._compute_cond_module(self.res3, layer2, y)
        layer4 = self._compute_cond_module(self.res4, layer3, y)

        ref1 = self.refine1([layer4], y, layer4.shape[2:])
        ref2 = self.refine2([layer3, ref1], y, layer3.shape[2:])
        ref3 = self.refine3([layer2, ref2], y, layer2.shape[2:])
        output = self.refine4([layer1, ref3], y, layer1.shape[2:])

        output = self.normalizer(output, y)
        output = self.act(output)

        score_log = self.end_conv_log(output)

        if self.dual_head:
            if self.dual_head_mode == 'scalar':

                rho = self.scalar_head(output)  
                alpha = F.softplus(rho) + self.scalar_eps  
                return score_log, alpha
            else:

                score_qlog = self.end_conv_qlog(output)
                return score_log, score_qlog
        else:
            return score_log

class RefineNetDilated(nn.Module):
    """
    RefineNet architecture - Unconditional version (no noise level conditioning)

    Used when prediction_target == 'unconditional'.
    The network learns ψ_q(ε) which is inherently noise-level independent,
    so it does NOT require noise level conditioning as input.

    Network input: x̃ (noisy image only)
    Network output: ψ_θ(x̃) approximating ψ_q(ε)
    """
    def __init__(self, config):
        super().__init__()
        self.logit_transform = config.data.logit_transform
        self.ngf = ngf = config.model.ngf
        self.act = act = nn.ELU()

        self.begin_conv = nn.Conv2d(config.data.channels, ngf, 3, stride=1, padding=1)
        self.normalizer = InstanceNorm2dPlus(ngf)

        self.dual_head = getattr(config.model, 'dual_head', False)
        self.dual_head_mode = getattr(config.model, 'dual_head_mode', 'vector')
        self.end_conv_log = nn.Conv2d(ngf, config.data.channels, 3, stride=1, padding=1)

        if self.dual_head_mode == 'scalar':

            self.scalar_head = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(ngf, ngf // 2),
                nn.ELU(),
                nn.Linear(ngf // 2, 1),
            )
            self.scalar_eps = 1e-6
        else:

            self.end_conv_qlog = nn.Conv2d(ngf, config.data.channels, 3, stride=1, padding=1)

        self.res1 = nn.ModuleList([
            ResidualBlock(self.ngf, self.ngf, resample=None, act=act),
            ResidualBlock(self.ngf, self.ngf, resample=None, act=act)]
        )

        self.res2 = nn.ModuleList([
            ResidualBlock(self.ngf, 2 * self.ngf, resample='down', act=act),
            ResidualBlock(2 * self.ngf, 2 * self.ngf, resample=None, act=act)]
        )

        self.res3 = nn.ModuleList([
            ResidualBlock(2 * self.ngf, 2 * self.ngf, resample='down', act=act, dilation=2),
            ResidualBlock(2 * self.ngf, 2 * self.ngf, resample=None, act=act, dilation=2)]
        )

        if config.data.image_size == 28:
            self.res4 = nn.ModuleList([
                ResidualBlock(2 * self.ngf, 2 * self.ngf, resample='down', act=act,
                              adjust_padding=True, dilation=4),
                ResidualBlock(2 * self.ngf, 2 * self.ngf, resample=None, act=act, dilation=4)]
            )
        else:
            self.res4 = nn.ModuleList([
                ResidualBlock(2 * self.ngf, 2 * self.ngf, resample='down', act=act,
                              adjust_padding=False, dilation=4),
                ResidualBlock(2 * self.ngf, 2 * self.ngf, resample=None, act=act, dilation=4)]
            )

        self.refine1 = RefineBlock([2 * self.ngf], 2 * self.ngf, act=act, start=True)
        self.refine2 = RefineBlock([2 * self.ngf, 2 * self.ngf], 2 * self.ngf, act=act)
        self.refine3 = RefineBlock([2 * self.ngf, 2 * self.ngf], self.ngf, act=act)
        self.refine4 = RefineBlock([self.ngf, self.ngf], self.ngf, act=act, end=True)

    def _compute_module(self, module, x):
        for m in module:
            x = m(x)
        return x

    def forward(self, x, y=None):
        """
        Args:
            x: Input tensor (B, C, H, W) - noisy image
            y: Ignored (kept for API compatibility)
        Returns:
            Score estimate ψ_θ(x̃) with shape (B, C, H, W)
        """

        if not self.logit_transform:
            x = 2 * x - 1.

        output = self.begin_conv(x)

        layer1 = self._compute_module(self.res1, output)
        layer2 = self._compute_module(self.res2, layer1)
        layer3 = self._compute_module(self.res3, layer2)
        layer4 = self._compute_module(self.res4, layer3)

        ref1 = self.refine1([layer4], layer4.shape[2:])
        ref2 = self.refine2([layer3, ref1], layer3.shape[2:])
        ref3 = self.refine3([layer2, ref2], layer2.shape[2:])
        output = self.refine4([layer1, ref3], layer1.shape[2:])

        output = self.normalizer(output)
        output = self.act(output)

        score_log = self.end_conv_log(output)

        if self.dual_head:
            if self.dual_head_mode == 'scalar':

                rho = self.scalar_head(output)  
                alpha = F.softplus(rho) + self.scalar_eps  
                return score_log, alpha
            else:

                score_qlog = self.end_conv_qlog(output)
                return score_log, score_qlog
        else:
            return score_log

if __name__ == "__main__":
    test_ncsn()
