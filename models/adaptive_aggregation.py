import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional


class FusionUnit(nn.Module):
    """
    Lightweight shared-weight fusion unit that computes adaptive weights
    from reconstruction uncertainty and structural salience.
    Architecture: Depthwise Conv → BN → ReLU → GlobalAvgPool → Linear.
    """
    def __init__(self, in_channels: int = 3, hidden_dim: int = 32):
        super().__init__()
        self.dwconv = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, groups=in_channels, bias=False)
        self.bn = nn.BatchNorm2d(in_channels)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.linear = nn.Linear(in_channels, 1, bias=True)
        self.hidden_dim = hidden_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (Tensor): Input reconstruction, shape (B, C, H, W)

        Returns:
            bias (Tensor): Scalar bias for weight computation, shape (B,)
        """
        x = self.dwconv(x)
        x = F.relu(self.bn(x))
        x = self.pool(x).flatten(1)  # (B, C)
        bias = self.linear(x).squeeze(-1)  # (B,)
        return bias


class AdaptiveAggregation(nn.Module):
    """
    Stage 2 of PGLAB: Adaptive Aggregation with Uncertainty-Aware Weighting.
    Fuses multi-stage reconstructions and original input using uncertainty-salience trade-off.
    """
    def __init__(
        self,
        num_stages: int = 3,
        beta: float = 5.0,
        alpha_sal: float = 1.0,
        eps: float = 1e-8
    ):
        """
        Args:
            num_stages (int): Number of ISTA unfolding stages (N).
            beta (float): Uncertainty suppression coefficient.
            alpha_sal (float): Salience enhancement coefficient.
            eps (float): Small constant for numerical stability.
        """
        super().__init__()
        self.num_stages = num_stages
        self.beta = beta
        self.alpha_sal = alpha_sal
        self.eps = eps

        # Shared fusion unit across all stages
        self.fusion_unit = FusionUnit(in_channels=3, hidden_dim=32)

    def compute_uncertainty(self, x: torch.Tensor, recon: torch.Tensor) -> torch.Tensor:
        """
        Compute pixel-wise reconstruction uncertainty (L2 error).
        Args:
            x (Tensor): Original input, shape (B, C, H, W)
            recon (Tensor): Reconstruction, shape (B, C, H, W)
        Returns:
            uncertainty (Tensor): Scalar per sample, shape (B,)
        """
        error = torch.mean((x - recon) ** 2, dim=[1, 2, 3])  # (B,)
        return error

    def compute_salience(self, recon: torch.Tensor) -> torch.Tensor:
        """
        Compute structural salience as total gradient magnitude.
        Args:
            recon (Tensor): Reconstruction, shape (B, C, H, W)
        Returns:
            salience (Tensor): Scalar per sample, shape (B,)
        """
        dx = torch.abs(recon[:, :, 1:, :] - recon[:, :, :-1, :])
        dy = torch.abs(recon[:, :, :, 1:] - recon[:, :, :, :-1])
        grad_mag = torch.cat([dx, dy], dim=2)
        salience = torch.mean(grad_mag, dim=[1, 2, 3])  # (B,)
        return salience

    def forward(
        self,
        x: torch.Tensor,
        recons: List[torch.Tensor]
    ) -> torch.Tensor:
        """
        Forward pass of adaptive aggregation.

        Args:
            x (Tensor): Original input, shape (B, C, H, W)
            recons (List[Tensor]): Reconstructions from ISTA stages,
                                   length = num_stages, each (B, C, H, W)

        Returns:
            x_agg (Tensor): Aggregated feature, shape (B, C, H, W)
        """
        B, C, H, W = x.shape
        all_recons = [x] + recons  # [x, recon1, recon2, ..., reconN]
        weights = []

        for recon in all_recons:
            # Compute uncertainty and salience
            unc = self.compute_uncertainty(x, recon)  # (B,)
            sal = self.compute_salience(recon)        # (B,)

            # Get bias from shared fusion unit
            bias = self.fusion_unit(recon)  # (B,)

            # Compute adaptive weight per sample
            weight = torch.sigmoid(-self.beta * unc + self.alpha_sal * sal + bias)  # (B,)
            weights.append(weight)

        # Stack weights and normalize
        weights = torch.stack(weights, dim=1)  # (B, N+1)
        weights = weights / (torch.sum(weights, dim=1, keepdim=True) + self.eps)  # (B, N+1)

        # Weighted aggregation
        x_agg = torch.zeros_like(x)
        for i, recon in enumerate(all_recons):
            weight_map = weights[:, i].view(B, 1, 1, 1)  # (B, 1, 1, 1)
            x_agg += weight_map * recon

        return x_agg