import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple


class PhysicsConsistency:
    """
    A unified, object-oriented interface for computing physics consistency violations
    in industrial anomaly detection. All methods are implemented from scratch
    with optimized principles and full type safety.
    """

    def __init__(self, device: torch.device = torch.device("cpu")):
        """
        Initialize physics constants on the specified device.

        Args:
            device (torch.device): Device for tensor operations.
        """
        self.device = device

        # Material constants for thermo-mechanical coupling (Aluminum)
        self.rho = torch.tensor(2700.0, device=device)      # density (kg/m^3)
        self.c_p = torch.tensor(900.0, device=device)       # specific heat (J/kg·K)
        self.lambda_ = torch.tensor(5.8e10, device=device)  # Lamé parameter (Pa)
        self.mu = torch.tensor(2.6e10, device=device)       # shear modulus (Pa)

        # Electrical constants for PCBs (Copper)
        self.sigma_cu = torch.tensor(5.96e7, device=device)  # conductivity (S/m)

    def _compute_displacement_field(self, depth: torch.Tensor) -> torch.Tensor:
        """
        Compute displacement field u = grad(depth).

        Args:
            depth (Tensor): Depth map, shape (B, 1, H, W)

        Returns:
            u (Tensor): Displacement field, shape (B, 2, H, W)
        """
        # Sobel-like gradients with padding
        u_x = F.pad(depth[:, :, 1:, :] - depth[:, :, :-1, :], (0, 0, 1, 0), value=0)
        u_y = F.pad(depth[:, :, :, 1:] - depth[:, :, :, :-1], (1, 0, 0, 0), value=0)
        return torch.cat([u_x, u_y], dim=1)  # (B, 2, H, W)

    def _compute_strain_tensor(self, u: torch.Tensor) -> torch.Tensor:
        """
        Compute linear strain tensor epsilon = 0.5 * (grad(u) + grad(u)^T).

        Args:
            u (Tensor): Displacement field, shape (B, 2, H, W)

        Returns:
            epsilon (Tensor): Strain tensor, shape (B, 3, H, W)
                [eps_xx, eps_yy, eps_xy]
        """
        # Compute spatial derivatives
        eps_xx = F.pad(u[:, 0:1, 1:, :] - u[:, 0:1, :-1, :], (0, 0, 1, 0), value=0)
        eps_yy = F.pad(u[:, 1:2, :, 1:] - u[:, 1:2, :, :-1], (1, 0, 0, 0), value=0)
        du_x_dy = F.pad(u[:, 0:1, :, 1:] - u[:, 0:1, :, :-1], (1, 0, 0, 0), value=0)
        du_y_dx = F.pad(u[:, 1:2, 1:, :] - u[:, 1:2, :-1, :], (0, 0, 1, 0), value=0)
        eps_xy = 0.5 * (du_x_dy + du_y_dx)
        return torch.cat([eps_xx, eps_yy, eps_xy], dim=1)  # (B, 3, H, W)

    def _compute_stress_tensor(self, epsilon: torch.Tensor) -> torch.Tensor:
        """
        Compute Cauchy stress tensor sigma = lambda * tr(eps) * I + 2 * mu * eps.

        Args:
            epsilon (Tensor): Strain tensor, shape (B, 3, H, W)

        Returns:
            sigma (Tensor): Stress tensor, shape (B, 3, H, W)
                [sigma_xx, sigma_yy, sigma_xy]
        """
        tr_eps = epsilon[:, 0:1] + epsilon[:, 1:2]  # (B, 1, H, W)
        sigma_xx = self.lambda_ * tr_eps + 2 * self.mu * epsilon[:, 0:1]
        sigma_yy = self.lambda_ * tr_eps + 2 * self.mu * epsilon[:, 1:2]
        sigma_xy = 2 * self.mu * epsilon[:, 2:3]
        return torch.cat([sigma_xx, sigma_yy, sigma_xy], dim=1)  # (B, 3, H, W)

    def _divergence_2d(self, field: torch.Tensor) -> torch.Tensor:
        """
        Compute divergence of a 2D vector field.

        Args:
            field (Tensor): Vector field, shape (B, 2, H, W)

        Returns:
            div (Tensor): Divergence, shape (B, 1, H, W)
        """
        div_x = F.pad(field[:, 0:1, 1:, :] - field[:, 0:1, :-1, :], (0, 0, 1, 0), value=0)
        div_y = F.pad(field[:, 1:2, :, 1:] - field[:, 1:2, :, :-1], (1, 0, 0, 0), value=0)
        return div_x + div_y  # (B, 1, H, W)

    def thermo_mechanical_consistency(
        self,
        depth: torch.Tensor,
        thermal: torch.Tensor,
        delta_phys: float = 1.2e4
    ) -> torch.Tensor:
        """
        Compute thermo-mechanical consistency violation:
        || div(sigma) - rho * c_p * dT/dt ||^2

        Args:
            depth (Tensor): Depth map, shape (B, 1, H, W)
            thermal (Tensor): Thermal map, shape (B, 1, H, W)
            delta_phys (float): Tolerance threshold (Pa)

        Returns:
            violation (Tensor): Physics violation score, shape (B,)
        """
        # Compute displacement field
        u = self._compute_displacement_field(depth)  # (B, 2, H, W)

        # Compute strain tensor
        epsilon = self._compute_strain_tensor(u)  # (B, 3, H, W)

        # Compute stress tensor
        sigma = self._compute_stress_tensor(epsilon)  # (B, 3, H, W)

        # Compute divergence of stress
        div_sigma = self._divergence_2d(sigma[:, :2])  # (B, 1, H, W)

        # Compute time derivative of temperature (assume single frame → use magnitude)
        dT_dt = torch.abs(thermal)  # (B, 1, H, W)

        # Thermo-mechanical residual
        residual = div_sigma - self.rho * self.c_p * dT_dt  # (B, 1, H, W)
        violation = torch.mean(residual ** 2, dim=[1, 2, 3])  # (B,)
        return violation

    def electrical_continuity(
        self,
        rgb: torch.Tensor,
        delta_phys: float = 0.8
    ) -> torch.Tensor:
        """
        Compute electrical continuity violation for PCBs:
        Total variation should be smooth for conductive paths.

        Args:
            rgb (Tensor): RGB image of PCB, shape (B, 3, H, W)
            delta_phys (float): Tolerance threshold

        Returns:
            violation (Tensor): Physics violation score, shape (B,)
        """
        # Convert to grayscale (luminance)
        gray = 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]  # (B, 1, H, W)

        # Compute total variation
        tv_x = torch.abs(gray[:, :, 1:, :] - gray[:, :, :-1, :]).mean(dim=[1, 2, 3])
        tv_y = torch.abs(gray[:, :, :, 1:] - gray[:, :, :, :-1]).mean(dim=[1, 2, 3])
        violation = tv_x + tv_y  # (B,)
        return violation

    def ink_diffusion_continuity(
        self,
        rgb: torch.Tensor,
        pressure: torch.Tensor,
        temperature: torch.Tensor,
        delta_phys: float = 0.5
    ) -> torch.Tensor:
        """
        Compute ink diffusion continuity violation for screen printing:
        Ink thickness should follow Fickian diffusion: ∂c/∂t = D ∇²c

        Args:
            rgb (Tensor): RGB image of printed pattern, shape (B, 3, H, W)
            pressure (Tensor): Squeegee pressure, shape (B,)
            temperature (Tensor): Thermal plate temperature, shape (B,)
            delta_phys (float): Tolerance threshold

        Returns:
            violation (Tensor): Physics violation score, shape (B,)
        """
        # Convert to grayscale (ink intensity)
        ink = 0.299 * rgb[:, 0:1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]  # (B, 1, H, W)

        # Compute Laplacian (∇²c)
        laplacian = (
            F.pad(ink[:, :, 1:, :], (0, 0, 0, 1), value=0) +
            F.pad(ink[:, :, :-1, :], (0, 0, 1, 0), value=0) +
            F.pad(ink[:, :, :, 1:], (0, 1, 0, 0), value=0) +
            F.pad(ink[:, :, :, :-1], (1, 0, 0, 0), value=0) -
            4 * ink
        )  # (B, 1, H, W)

        # Diffusion coefficient D depends on pressure and temperature
        D = 0.8 + 0.1 * (pressure - 0.45) + 0.05 * (temperature - 25.0)  # (B,)
        D = D.view(-1, 1, 1, 1)  # (B, 1, 1, 1)

        # Fickian residual: ∂c/∂t ≈ 0 (steady-state assumption)
        residual = D * laplacian  # (B, 1, H, W)
        violation = torch.mean(residual ** 2, dim=[1, 2, 3])  # (B,)
        return violation

    def compute_violation(
        self,
        reconstructions: Dict[str, torch.Tensor],
        physics_law: str = "thermo_mechanical",
        delta_phys: float = 1.2e4
    ) -> torch.Tensor:
        """
        Compute physics violation for a given law.

        Args:
            reconstructions (Dict): Reconstructed modalities with keys:
                - "rgb": (B, 3, H, W)
                - "depth": (B, 1, H, W)
                - "thermal": (B, 1, H, W)
                - "log": (B, 2) [pressure, temperature]
            physics_law (str): Physics law to enforce.
            delta_phys (float): Tolerance threshold.

        Returns:
            violation (Tensor): Physics violation score, shape (B,)
        """
        if physics_law == "thermo_mechanical":
            return self.thermo_mechanical_consistency(
                reconstructions["depth"],
                reconstructions["thermal"],
                delta_phys
            )
        elif physics_law == "electrical_continuity":
            return self.electrical_continuity(
                reconstructions["rgb"],
                delta_phys
            )
        elif physics_law == "ink_diffusion_continuity":
            log = reconstructions["log"]
            return self.ink_diffusion_continuity(
                reconstructions["rgb"],
                log[:, 0],
                log[:, 1],
                delta_phys
            )
        else:
            raise ValueError(f"Unsupported physics law: {physics_law}")