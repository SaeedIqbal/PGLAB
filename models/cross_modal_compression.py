import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional, Dict, Any


class ModalityDecoder(nn.Module):
    """
    Lightweight modality-specific decoder.
    Supports RGB (3-channel), depth/thermal (1-channel), and process logs (scalar).
    """
    def __init__(
        self,
        latent_dim: int,
        out_channels: int,
        output_size: Tuple[int, int] = (256, 256),
        modality_type: str = "image"  # "image" or "log"
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.out_channels = out_channels
        self.output_size = output_size
        self.modality_type = modality_type

        if modality_type == "image":
            # Project latent to spatial feature map
            self.proj = nn.Linear(latent_dim, 64 * 8 * 8)
            self.deconv = nn.Sequential(
                nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),  # 16x16
                nn.ReLU(),
                nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1),  # 32x32
                nn.ReLU(),
                nn.ConvTranspose2d(16, out_channels, kernel_size=4, stride=2, padding=1)  # 64x64
            )
            self.upsample = nn.Upsample(size=output_size, mode='bilinear', align_corners=False)
        else:  # "log"
            self.mlp = nn.Sequential(
                nn.Linear(latent_dim, 32),
                nn.ReLU(),
                nn.Linear(32, out_channels)
            )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z (Tensor): Latent code, shape (B, L)

        Returns:
            output (Tensor): Reconstructed modality, shape:
                - (B, C, H, W) for image modalities
                - (B, D) for log modalities
        """
        if self.modality_type == "image":
            x = self.proj(z)  # (B, 64*8*8)
            x = x.view(-1, 64, 8, 8)
            x = self.deconv(x)  # (B, C, 64, 64)
            x = self.upsample(x)  # (B, C, H, W)
            return x
        else:
            return self.mlp(z)  # (B, D)


class PhysicsConsistencyFunctional(nn.Module):
    """
    Computes physics consistency violation (e.g., thermo-mechanical coupling).
    Supports multiple physical laws via registry.
    """
    def __init__(self, law_type: str = "thermo_mechanical"):
        super().__init__()
        self.law_type = law_type
        # Material constants (SI units)
        self.register_buffer("rho", torch.tensor(2700.0))      # density (kg/m^3)
        self.register_buffer("c_p", torch.tensor(900.0))       # specific heat (J/kg·K)
        self.register_buffer("lambda_", torch.tensor(5.8e10))  # Lamé parameter (Pa)
        self.register_buffer("mu", torch.tensor(2.6e10))       # shear modulus (Pa)

    def _compute_stress_tensor(self, depth: torch.Tensor) -> torch.Tensor:
        """Compute Cauchy stress tensor from depth discontinuities."""
        # Compute displacement field u = grad(depth)
        u_x = F.pad(depth[:, :, 1:, :] - depth[:, :, :-1, :], (0, 0, 1, 0), value=0)
        u_y = F.pad(depth[:, :, :, 1:] - depth[:, :, :, :-1], (1, 0, 0, 0), value=0)
        u = torch.cat([u_x, u_y], dim=1)  # (B, 2, H, W)

        # Compute strain tensor epsilon = 0.5 * (grad(u) + grad(u)^T)
        eps_xx = F.pad(u_x[:, 0:1, 1:, :] - u_x[:, 0:1, :-1, :], (0, 0, 1, 0), value=0)
        eps_yy = F.pad(u_y[:, 1:2, :, 1:] - u_y[:, 1:2, :, :-1], (1, 0, 0, 0), value=0)
        eps_xy = 0.5 * (F.pad(u_x[:, 0:1, :, 1:] - u_x[:, 0:1, :, :-1], (1, 0, 0, 0), value=0) +
                        F.pad(u_y[:, 1:2, 1:, :] - u_y[:, 1:2, :-1, :], (0, 0, 1, 0), value=0))
        eps = torch.cat([eps_xx, eps_yy, eps_xy], dim=1)  # (B, 3, H, W)

        # Compute stress tensor sigma = lambda * tr(eps) * I + 2 * mu * eps
        tr_eps = eps[:, 0:1] + eps[:, 1:2]  # (B, 1, H, W)
        sigma_xx = self.lambda_ * tr_eps + 2 * self.mu * eps[:, 0:1]
        sigma_yy = self.lambda_ * tr_eps + 2 * self.mu * eps[:, 1:2]
        sigma_xy = 2 * self.mu * eps[:, 2:3]
        sigma = torch.cat([sigma_xx, sigma_yy, sigma_xy], dim=1)  # (B, 3, H, W)
        return sigma

    def _divergence(self, field: torch.Tensor) -> torch.Tensor:
        """Compute divergence of a 2D vector field."""
        div_x = F.pad(field[:, 0:1, 1:, :] - field[:, 0:1, :-1, :], (0, 0, 1, 0), value=0)
        div_y = F.pad(field[:, 1:2, :, 1:] - field[:, 1:2, :, :-1], (1, 0, 0, 0), value=0)
        return div_x + div_y  # (B, 1, H, W)

    def forward(self, reconstructions: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Args:
            reconstructions (Dict): Reconstructed modalities with keys:
                - "rgb": (B, 3, H, W)
                - "depth": (B, 1, H, W)
                - "thermal": (B, 1, H, W)
                - "log": (B, 2) [pressure, temperature]

        Returns:
            violation (Tensor): Physics violation score, shape (B,)
        """
        if self.law_type == "thermo_mechanical":
            # Extract modalities
            depth = reconstructions["depth"]  # (B, 1, H, W)
            thermal = reconstructions["thermal"]  # (B, 1, H, W)

            # Compute stress tensor
            sigma = self._compute_stress_tensor(depth)  # (B, 3, H, W)

            # Compute divergence of stress
            div_sigma = self._divergence(sigma[:, :2])  # (B, 1, H, W)

            # Compute time derivative of temperature (assume single frame → use magnitude)
            dT_dt = torch.abs(thermal)  # (B, 1, H, W)

            # Thermo-mechanical consistency: div(sigma) = rho * c_p * dT/dt
            residual = div_sigma - self.rho * self.c_p * dT_dt  # (B, 1, H, W)
            violation = torch.mean(residual ** 2, dim=[1, 2, 3])  # (B,)
            return violation

        elif self.law_type == "electrical_continuity":
            # For PCB datasets (BTAD)
            rgb = reconstructions["rgb"]
            # Simplified: total variation should be smooth for conductive paths
            tv_x = torch.abs(rgb[:, :, 1:, :] - rgb[:, :, :-1, :]).mean()
            tv_y = torch.abs(rgb[:, :, :, 1:] - rgb[:, :, :, :-1]).mean()
            violation = tv_x + tv_y
            return violation.repeat(reconstructions["rgb"].shape[0])

        else:
            raise ValueError(f"Unsupported physics law: {self.law_type}")


class CrossModalCompression(nn.Module):
    """
    Stage 3 of PGLAB: Cross-Modal Semantic Compression with Physics-Aware Bottleneck.
    Enforces cross-modal physical consistency as a hard constraint during reconstruction.
    """
    def __init__(
        self,
        latent_dim: int = 256,
        modalities: List[str] = ["rgb", "depth", "thermal", "log"],
        output_sizes: Dict[str, Tuple[int, int]] = None,
        physics_law: str = "thermo_mechanical",
        delta_phys: float = 1.2e4,
        eta: float = 1e4,
        beta_tv: float = 1.0
    ):
        """
        Args:
            latent_dim (int): Dimension of shared latent code.
            modalities (List[str]): List of modality names.
            output_sizes (Dict): Output size per modality, e.g., {"rgb": (256,256), "depth": (256,256)}.
            physics_law (str): Physics law to enforce ("thermo_mechanical", "electrical_continuity").
            delta_phys (float): Tolerance for physics violation.
            eta (float): Physics penalty weight.
            beta_tv (float): Total variation regularization weight.
        """
        super().__init__()
        self.latent_dim = latent_dim
        self.modalities = modalities
        self.output_sizes = output_sizes or {
            "rgb": (256, 256),
            "depth": (256, 256),
            "thermal": (256, 256),
            "log": (2,)  # pressure, temperature
        }
        self.delta_phys = delta_phys
        self.eta = eta
        self.beta_tv = beta_tv

        # Build decoders
        self.decoders = nn.ModuleDict()
        for mod in modalities:
            if mod == "log":
                self.decoders[mod] = ModalityDecoder(
                    latent_dim, self.output_sizes[mod][0], modality_type="log"
                )
            else:
                channels = 3 if mod == "rgb" else 1
                self.decoders[mod] = ModalityDecoder(
                    latent_dim, channels, self.output_sizes[mod], modality_type="image"
                )

        # Physics consistency functional
        self.physics_func = PhysicsConsistencyFunctional(law_type=physics_law)

    def total_variation(self, z: torch.Tensor) -> torch.Tensor:
        """Total variation regularization on latent code."""
        tv = torch.sum(torch.abs(z[:, 1:] - z[:, :-1]), dim=1)  # (B,)
        return tv

    def forward(
        self,
        z: torch.Tensor,
        targets: Optional[Dict[str, torch.Tensor]] = None
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """
        Forward pass of cross-modal compression.

        Args:
            z (Tensor): Shared latent code, shape (B, L)
            targets (Dict, optional): Ground truth modalities for loss computation.

        Returns:
            reconstructions (Dict): Reconstructed modalities.
            losses (Dict): Physics-aware losses if targets provided.
        """
        # Decode all modalities
        reconstructions = {}
        for mod in self.modalities:
            reconstructions[mod] = self.decoders[mod](z)

        losses = {}
        if targets is not None:
            # Reconstruction loss
            rec_loss = 0.0
            for mod in self.modalities:
                if mod == "log":
                    rec_loss += F.mse_loss(reconstructions[mod], targets[mod])
                else:
                    rec_loss += F.mse_loss(reconstructions[mod], targets[mod])
            losses["reconstruction"] = rec_loss

            # Physics consistency loss
            psi = self.physics_func(reconstructions)  # (B,)
            phys_violation = torch.clamp(psi - self.delta_phys, min=0.0)  # (B,)
            losses["physics"] = self.eta * torch.mean(phys_violation ** 2)

            # Total variation loss
            losses["tv"] = self.beta_tv * torch.mean(self.total_variation(z))

        return reconstructions, losses