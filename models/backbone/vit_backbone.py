import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional


class MobileViTBlock(nn.Module):
    """
    MobileViT block: Local conv + global transformer.
    """
    def __init__(self, in_channels: int, transformer_dim: int, ffn_dim: int, num_heads: int = 4):
        super().__init__()
        # Local representation
        self.local_rep = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.Conv2d(in_channels, transformer_dim, 1, bias=False),
            nn.BatchNorm2d(transformer_dim)
        )

        # Transformer
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=transformer_dim,
                nhead=num_heads,
                dim_feedforward=ffn_dim,
                dropout=0.1,
                activation='gelu',
                batch_first=True,
                norm_first=True
            ),
            num_layers=2
        )

        # Fusion
        self.fusion = nn.Sequential(
            nn.Conv2d(transformer_dim, in_channels, 1, bias=False),
            nn.BatchNorm2d(in_channels)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        # Local representation
        x_local = self.local_rep(x)  # (B, T, H, W)

        # Global transformer
        x_flat = x_local.flatten(2).transpose(1, 2)  # (B, N, T)
        x_transformed = self.transformer(x_flat)     # (B, N, T)
        x_transformed = x_transformed.transpose(1, 2).view(B, -1, H, W)  # (B, T, H, W)

        # Fusion
        x_out = self.fusion(x_transformed) + x
        return x_out


class PGLABViT(nn.Module):
    """
    Compact MobileViT-XXS backbone for industrial anomaly detection.
    Output: List of intermediate features for self-distillation.
    """
    def __init__(
        self,
        in_channels: int = 3,
        latent_dim: int = 256
    ):
        super().__init__()
        self.latent_dim = latent_dim

        # Stem
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 16, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU()
        )

        # Stage 1: Conv
        self.stage1 = nn.Sequential(
            nn.Conv2d(16, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU()
        )

        # Stage 2: MobileViT block
        self.stage2 = MobileViTBlock(32, transformer_dim=64, ffn_dim=128)

        # Stage 3: MobileViT block
        self.stage3 = MobileViTBlock(64, transformer_dim=96, ffn_dim=192)

        # Global average pooling head
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(96, latent_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """
        Args:
            x (Tensor): Input image, shape (B, C, H, W)

        Returns:
            z (Tensor): Latent code, shape (B, L)
            features (List[Tensor]): Intermediate features for self-distillation
        """
        x = self.stem(x)
        x = self.stage1(x)
        f1 = self.stage2(x)
        f2 = self.stage3(f1)
        features = [x, f1, f2]

        z = self.gap(f2).flatten(1)
        z = self.fc(z)
        return z, features