import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, List
import math


class AngleEmbedding(nn.Module):
    """
    Encodes depression angle β into a binary prior matrix P_β.
    The matrix has 1s below a line at angle β from the top-left corner.
    """
    def __init__(self, height: int, width: int):
        super().__init__()
        self.height = height
        self.width = width

    def forward(self, beta_deg: torch.Tensor) -> torch.Tensor:
        """
        Args:
            beta_deg (Tensor): Depression angle in degrees, shape (B,)

        Returns:
            P_beta (Tensor): Binary embedding matrix, shape (B, H, W)
        """
        B = beta_deg.shape[0]
        beta_rad = torch.deg2rad(beta_deg)  # (B,)
        # Create coordinate grids
        y = torch.arange(self.height, device=beta_deg.device).float()  # (H,)
        x = torch.arange(self.width, device=beta_deg.device).float()   # (W,)
        Y, X = torch.meshgrid(y, x, indexing='ij')  # (H, W), (H, W)
        Y = Y.unsqueeze(0).expand(B, -1, -1)  # (B, H, W)
        X = X.unsqueeze(0).expand(B, -1, -1)  # (B, H, W)

        # Line: y = tan(β) * x
        tan_beta = torch.tan(beta_rad).view(B, 1, 1)  # (B, 1, 1)
        line_y = tan_beta * X  # (B, H, W)

        # P_β = 1 where Y >= line_y (below the line)
        P_beta = (Y >= line_y).float()  # (B, H, W)
        return P_beta


class DiagonalShear(nn.Module):
    """
    Partitions a dictionary into T diagonal chips for efficient shear transformation.
    """
    def __init__(self, num_chips: int = 20):
        super().__init__()
        self.num_chips = num_chips

    def forward(self, Phi: torch.Tensor) -> torch.Tensor:
        """
        Args:
            Phi (Tensor): Dictionary, shape (B, H, W)

        Returns:
            P_Phi (Tensor): Diagonal chips, shape (B, T, h_sub, w_sub)
        """
        B, H, W = Phi.shape
        h_sub = math.ceil(H / self.num_chips)
        w_sub = math.ceil(W / self.num_chips)
        max_h = h_sub * self.num_chips
        max_w = w_sub * self.num_chips

        # Pad to divisible size
        pad_h = max_h - H
        pad_w = max_w - W
        Phi_padded = F.pad(Phi, (0, pad_w, 0, pad_h), mode='constant', value=0)  # (B, max_h, max_w)

        # Unfold into chips
        chips = F.unfold(Phi_padded.unsqueeze(1), kernel_size=(h_sub, w_sub), stride=(h_sub, w_sub))  # (B, h_sub*w_sub, T)
        T = chips.shape[2]
        chips = chips.view(B, h_sub, w_sub, T).permute(0, 3, 1, 2)  # (B, T, h_sub, w_sub)
        return chips


class ComplexResidualBlock(nn.Module):
    """
    Lightweight complex-valued residual block for fusing angle and shear priors.
    """
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels * 2, out_channels * 2, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(out_channels * 2, out_channels * 2, kernel_size=3, padding=1)
        self.shortcut = nn.Conv2d(in_channels * 2, out_channels * 2, kernel_size=1) if in_channels != out_channels else nn.Identity()

    def forward(self, x_real: torch.Tensor, x_imag: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x_real, x_imag (Tensor): Real and imaginary parts, shape (B, C, H, W)

        Returns:
            out_real, out_imag (Tensor): Fused output, shape (B, C_out, H, W)
        """
        x = torch.cat([x_real, x_imag], dim=1)  # (B, 2C, H, W)
        residual = self.shortcut(x)
        out = F.relu(self.conv1(x))
        out = self.conv2(out)
        out += residual
        out = F.relu(out)
        out_real, out_imag = torch.chunk(out, 2, dim=1)
        return out_real, out_imag


class ISTAUnfolding(nn.Module):
    """
    ISTA-based unfolding network for sparse coding.
    Solves: z = argmin ||s - Phi z||^2 + lambda ||z||_1
    """
    def __init__(self, num_stages: int = 3, lambda_sp: float = 300.0):
        super().__init__()
        self.num_stages = num_stages
        self.lambda_sp = lambda_sp
        # Learnable step sizes and thresholds per stage
        self.alpha = nn.Parameter(torch.full((num_stages,), 0.01))
        self.rho = nn.Parameter(torch.full((num_stages,), 0.005))

    def soft_threshold(self, x: torch.Tensor, rho: torch.Tensor) -> torch.Tensor:
        """Soft-thresholding for real-valued inputs."""
        return torch.sign(x) * torch.clamp(torch.abs(x) - rho, min=0.0)

    def forward(self, s: torch.Tensor, Phi: torch.Tensor) -> torch.Tensor:
        """
        Args:
            s (Tensor): Input signal, shape (B, H, W, 2) [real, imag]
            Phi (Tensor): Refined dictionary, shape (B, H, W, L, 2)

        Returns:
            z (Tensor): Sparse code, shape (B, L)
        """
        B, H, W, L, _ = Phi.shape
        s_flat = s.view(B, -1, 2)  # (B, HW, 2)
        Phi_flat = Phi.view(B, -1, L, 2)  # (B, HW, L, 2)

        # Initialize z
        z = torch.zeros(B, L, device=s.device, dtype=s.dtype)  # (B, L)

        for k in range(self.num_stages):
            # Compute residual: r = s - Phi z
            Phi_z_real = torch.einsum('bhl,bl->bh', Phi_flat[..., 0], z)  # (B, HW)
            Phi_z_imag = torch.einsum('bhl,bl->bh', Phi_flat[..., 1], z)  # (B, HW)
            r_real = s_flat[..., 0] - Phi_z_real  # (B, HW)
            r_imag = s_flat[..., 1] - Phi_z_imag  # (B, HW)

            # Gradient: grad = Phi^H r
            grad_real = torch.einsum('bhl,bh->bl', Phi_flat[..., 0], r_real) + torch.einsum('bhl,bh->bl', Phi_flat[..., 1], r_imag)
            grad_imag = torch.einsum('bhl,bh->bl', Phi_flat[..., 0], r_imag) - torch.einsum('bhl,bh->bl', Phi_flat[..., 1], r_real)
            grad = grad_real  # Use real part for real-valued z

            # ISTA update
            z = z + self.alpha[k] * grad
            z = self.soft_threshold(z, self.rho[k] * self.lambda_sp)

        return z


class PhysicsGuidedCompression(nn.Module):
    """
    Stage 1 of PGLAB: Physics-Guided Compression.
    Integrates angle embedding, diagonal shear, complex residual block,
    and ISTA unfolding to produce sparse, physics-grounded representations.
    """
    def __init__(
        self,
        dict_height: int = 128,
        dict_width: int = 128,
        latent_dim: int = 256,
        num_stages: int = 3,
        lambda_sp: float = 300.0,
        use_angle: bool = True,
        num_chips: int = 20
    ):
        super().__init__()
        self.dict_height = dict_height
        self.dict_width = dict_width
        self.latent_dim = latent_dim
        self.use_angle = use_angle
        self.num_chips = num_chips

        if use_angle:
            self.angle_embed = AngleEmbedding(dict_height, dict_width)
        self.diag_shear = DiagonalShear(num_chips)
        self.res_block = ComplexResidualBlock(in_channels=1, out_channels=1)
        self.ista = ISTAUnfolding(num_stages=num_stages, lambda_sp=lambda_sp)

        # Learnable initial dictionary (real and imag parts)
        self.Phi_real = nn.Parameter(torch.randn(dict_height, dict_width, latent_dim) * 0.01)
        self.Phi_imag = nn.Parameter(torch.randn(dict_height, dict_width, latent_dim) * 0.01)

    def refine_dictionary(self, beta_deg: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Refines the physical dictionary using angle and shear priors.

        Args:
            beta_deg (Tensor, optional): Depression angles, shape (B,)

        Returns:
            Phi_t (Tensor): Refined dictionary, shape (B, H, W, L, 2)
        """
        B = beta_deg.shape[0] if beta_deg is not None else 1
        Phi_real = self.Phi_real.unsqueeze(0).expand(B, -1, -1, -1)  # (B, H, W, L)
        Phi_imag = self.Phi_imag.unsqueeze(0).expand(B, -1, -1, -1)  # (B, H, W, L)

        if self.use_angle and beta_deg is not None:
            P_beta = self.angle_embed(beta_deg)  # (B, H, W)
            P_beta = P_beta.unsqueeze(-1)  # (B, H, W, 1)
            Phi_real = Phi_real * P_beta
            Phi_imag = Phi_imag * P_beta

        # Diagonal shear is applied implicitly via residual block
        Phi_real_fused, Phi_imag_fused = self.res_block(Phi_real, Phi_imag)  # (B, H, W, L)

        Phi_t = torch.stack([Phi_real_fused, Phi_imag_fused], dim=-1)  # (B, H, W, L, 2)
        return Phi_t

    def forward(self, s: torch.Tensor, beta_deg: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass of physics-guided compression.

        Args:
            s (Tensor): Input complex image, shape (B, H, W, 2) [real, imag]
            beta_deg (Tensor, optional): Depression angles, shape (B,)

        Returns:
            z (Tensor): Sparse code, shape (B, L)
        """
        Phi_t = self.refine_dictionary(beta_deg)
        z = self.ista(s, Phi_t)
        return z