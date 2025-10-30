import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional


class DepthwiseSeparableConv(nn.Module):
    """Depthwise + Pointwise convolution block."""
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, stride: int = 1):
        super().__init__()
        self.dw = nn.Conv2d(in_channels, in_channels, kernel_size, stride=stride, padding=kernel_size//2, groups=in_channels, bias=False)
        self.pw = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.dw(x)
        x = self.pw(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class PGLABCNNBlock(nn.Module):
    """Lightweight CNN block with residual connection."""
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = DepthwiseSeparableConv(in_channels, out_channels, stride=stride)
        self.conv2 = DepthwiseSeparableConv(out_channels, out_channels)
        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
            nn.BatchNorm2d(out_channels)
        ) if stride != 1 or in_channels != out_channels else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.downsample(x)
        out = self.conv1(x)
        out = self.conv2(out)
        out += residual
        return out


class PGLABCNN(nn.Module):
    """
    Lightweight CNN backbone based on MSNet (X-KINN), optimized with depthwise convolutions.
    Output: List of intermediate features for self-distillation.
    """
    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 32,
        num_blocks: int = 3,
        latent_dim: int = 256
    ):
        super().__init__()
        self.latent_dim = latent_dim

        # Stem
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )

        # Feature extraction blocks
        self.blocks = nn.ModuleList()
        channels = base_channels
        for i in range(num_blocks):
            self.blocks.append(PGLABCNNBlock(channels, channels * 2, stride=2 if i == 0 else 1))
            channels *= 2

        # Global average pooling head
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(channels, latent_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Args:
            x (Tensor): Input image, shape (B, C, H, W)

        Returns:
            z (Tensor): Latent code, shape (B, L)
            features (List[Tensor]): Intermediate features for self-distillation
        """
        x = self.stem(x)
        features = []
        for block in self.blocks:
            x = block(x)
            features.append(x)

        z = self.gap(x).flatten(1)
        z = self.fc(z)
        return z, features