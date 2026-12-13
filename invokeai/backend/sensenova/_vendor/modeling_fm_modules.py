# Modified by InvokeAI:
# Remove unused alternative flow-matching heads and positional
# embedding implementations outside the supported pixel-head path.
# See ../NOTICE.md for upstream provenance.

import math

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return output * self.weight

class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """

    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t: torch.Tensor, dim: int, max_period: float = 10000.0):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element. These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half).to(
            device=t.device
        )
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq.to(self.mlp[0].weight.dtype))
        return t_emb

class ResidualConvBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        )
        nn.init.zeros_(self.block[2].weight)
        nn.init.zeros_(self.block[2].bias)

    def forward(self, x):
        return x + self.block(x)


class PostConvSmoother(nn.Module):
    def __init__(self, in_channels=3, hidden_channels=64, num_blocks=3):
        super().__init__()
        self.in_proj = nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1)
        self.blocks = nn.Sequential(*[ResidualConvBlock(hidden_channels) for _ in range(num_blocks)])
        self.out_proj = nn.Conv2d(hidden_channels, in_channels, kernel_size=1)

        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x):
        h = self.in_proj(x)
        h = self.blocks(h)
        return x + self.out_proj(h)


class ProgressiveConvDecoder(nn.Module):
    def __init__(self, hidden_dim=4096, out_channels=3):
        super().__init__()

        # self.proj = nn.Linear(hidden_dim, 1024)
        # self.act = nn.SiLU()

        self.up_blocks = nn.ModuleList([
            nn.Sequential(
                nn.Upsample(scale_factor=2, mode='nearest'),
                nn.Conv2d(hidden_dim, 512, kernel_size=3, padding=1),
                nn.GroupNorm(32, 512),
                nn.SiLU()
            ),
            nn.Sequential(
                nn.Upsample(scale_factor=2, mode='nearest'),
                nn.Conv2d(512, 256, kernel_size=3, padding=1),
                nn.GroupNorm(32, 256),
                nn.SiLU()
            ),
            nn.Sequential(
                nn.Upsample(scale_factor=2, mode='nearest'),
                nn.Conv2d(256, 64, kernel_size=3, padding=1),
                nn.GroupNorm(32, 64),
                nn.SiLU()
            ),
            nn.Sequential(
                nn.Upsample(scale_factor=2, mode='nearest'),
                nn.Conv2d(64, 32, kernel_size=3, padding=1),
                nn.GroupNorm(16, 32),
                nn.SiLU()
            ),
            nn.Sequential(
                nn.Upsample(scale_factor=2, mode='nearest'),
                nn.Conv2d(32, 16, kernel_size=3, padding=1),
                nn.SiLU()
            )
        ])

        self.out_conv = nn.Conv2d(16, out_channels, kernel_size=3, padding=1)

    def forward(self, x_2d):
        # B, C, H, W = x_2d.shape
        # x = x_2d.permute(0, 2, 3, 1).contiguous() # (B, H, W, C)
        # x = self.proj(x)
        # x = self.act(x)
        # x = x.permute(0, 3, 1, 2).contiguous()    # (B, 512, H, W)
        x = x_2d
        for block in self.up_blocks:
            x = block(x)

        out = self.out_conv(x)
        return out


class PatchDecoder_postps(nn.Module):
    def __init__(self):
        super().__init__()
        # layer 1: H/32 -> H/8 (4x upscale)

        self.conv1 = nn.Conv2d(4096, 4096, kernel_size=3, padding=1)
        self.ps1 = nn.PixelShuffle(4)
        self.act1 = nn.GELU()

        # layer 2: H/8 -> H (8x upscale)
        self.conv2 = nn.Conv2d(256, 192, kernel_size=3, padding=1)
        self.ps2 = nn.PixelShuffle(8)

    def forward(self, x):
        # x shape: [B, 4096, H/32, W/32]
        x = self.ps1(self.act1(self.conv1(x))) # -> [B, 256, H/8, W/8]
        x = self.ps2(self.conv2(x)) # -> [B, 3, H, W]
        return x


class PatchDecoder_preps(nn.Module):
    def __init__(self):
        super().__init__()
        # layer 1: H/32 -> H/16 (2x upscale)
        self.ps1 = nn.PixelShuffle(2)
        self.conv1 = nn.Conv2d(1024, 1024, kernel_size=3, padding=1)
        self.act1 = nn.GELU()

        # layer 2: H/16 -> H/8 (2x upscale)
        self.ps2 = nn.PixelShuffle(2)
        self.conv2 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.act2 = nn.GELU()

        # layer 3: H/8 -> H (8x upscale)
        self.ps3 = nn.PixelShuffle(8)
        self.conv3 = nn.Conv2d(4, 3, kernel_size=3, padding=1)

    def forward(self, x):
        # x shape: [B, 4096, H/32, W/32]
        x = self.act1(self.conv1(self.ps1((x)))) # -> [B, 256, H/16, W/16]
        x = self.act2(self.conv2(self.ps2((x)))) # -> [B, 256, H/8, W/8]
        x = self.conv3(self.ps3((x))) # -> [B, 3, H, W]
        return x

class PatchDecoder_preps1(nn.Module):
    def __init__(self):
        super().__init__()
        # layer 1: H/32 -> H/16 (2x upscale)
        self.ps1 = nn.PixelShuffle(2)
        self.conv1 = nn.Conv2d(1024, 1024, kernel_size=3, padding=1)
        self.act1 = nn.GELU()

        # layer 2: H/16 -> H/8 (2x upscale)
        self.ps2 = nn.PixelShuffle(2)
        self.conv2 = nn.Conv2d(256, 192, kernel_size=3, padding=1)

        # layer 3: H/8 -> H (8x upscale)
        self.ps3 = nn.PixelShuffle(8)

    def forward(self, x):
        # x shape: [B, 4096, H/32, W/32]
        x = self.act1(self.conv1(self.ps1((x)))) # -> [B, 256, H/16, W/16]
        x = self.ps3(self.conv2(self.ps2((x)))) # -> [B, 256, H/8, W/8]
        return x

class ConvDecoder(nn.Module):
    def __init__(self, input_dim=4096, hidden_dim=1024):
        super().__init__()
        # layer 1: H/32 -> H/16 (2x upscale)
        self.ps1 = nn.PixelShuffle(2)
        self.conv1 = nn.Conv2d(input_dim // 4, hidden_dim, kernel_size=3, padding=1)
        self.act1 = nn.GELU()

        # layer 2: H/16 -> H/8 (2x upscale)
        self.ps2 = nn.PixelShuffle(2)
        self.conv2 = nn.Conv2d(hidden_dim // 4, 192, kernel_size=3, padding=1)

        # layer 3: H/8 -> H (8x upscale)
        self.ps3 = nn.PixelShuffle(8)

    def forward(self, x):
        x = self.act1(self.conv1(self.ps1((x))))
        x = self.ps3(self.conv2(self.ps2((x))))
        return x
