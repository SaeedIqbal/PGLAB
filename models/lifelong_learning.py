import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional, Dict, Any
from collections import deque
import math


class ReplayBuffer:
    """
    Fixed-size replay buffer for storing normal samples across tasks.
    """
    def __init__(self, max_size: int = 200):
        self.max_size = max_size
        self.buffer: deque = deque(maxlen=max_size)

    def add(self, samples: List[torch.Tensor]) -> None:
        """Add samples to buffer, respecting max size."""
        for sample in samples:
            if len(self.buffer) < self.max_size:
                self.buffer.append(sample.clone().detach())
            else:
                # Random replacement
                idx = torch.randint(0, self.max_size, (1,)).item()
                self.buffer[idx] = sample.clone().detach()

    def sample(self, batch_size: int) -> torch.Tensor:
        """Sample a batch from the buffer."""
        if len(self.buffer) == 0:
            raise ValueError("Replay buffer is empty.")
        indices = torch.randperm(len(self.buffer))[:batch_size]
        batch = torch.stack([self.buffer[i] for i in indices])
        return batch

    def __len__(self) -> int:
        return len(self.buffer)


class ElasticWeightConsolidation(nn.Module):
    """
    Elastic Weight Consolidation (EWC) for continual learning.
    Computes Fisher Information Matrix and applies penalty.
    """
    def __init__(self, lambda_ewc: float = 5000.0):
        super().__init__()
        self.lambda_ewc = lambda_ewc
        self.register_buffer("fisher_matrix", torch.tensor(0.0))
        self.register_buffer("optimal_params", torch.tensor(0.0))

    def compute_fisher_matrix(self, model: nn.Module, dataloader: torch.utils.data.DataLoader, device: torch.device) -> None:
        """Compute Fisher Information Matrix on replay buffer."""
        fisher_dict = {}
        for name, param in model.named_parameters():
            fisher_dict[name] = torch.zeros_like(param)

        model.eval()
        for inputs in dataloader:
            inputs = inputs.to(device)
            model.zero_grad()
            # Forward pass (use reconstruction loss or task loss)
            loss = self._compute_loss(model, inputs)
            loss.backward()

            for name, param in model.named_parameters():
                if param.grad is not None:
                    fisher_dict[name] += param.grad.data ** 2

        # Normalize by number of samples
        num_samples = len(dataloader.dataset)
        for name in fisher_dict:
            fisher_dict[name] /= num_samples

        # Flatten and store
        fisher_list = [fisher_dict[name].flatten() for name in sorted(fisher_dict.keys())]
        self.fisher_matrix = torch.cat(fisher_list).to(device)
        opt_list = [param.data.flatten() for name, param in sorted(model.named_parameters())]
        self.optimal_params = torch.cat(opt_list).to(device)

    def _compute_loss(self, model: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
        """Dummy loss; replace with actual task loss in practice."""
        # In PGLAB, this would be reconstruction + physics loss
        return torch.sum(inputs ** 2)

    def penalty(self, model: nn.Module) -> torch.Tensor:
        """Compute EWC penalty."""
        if self.fisher_matrix.numel() == 0:
            return torch.tensor(0.0, device=next(model.parameters()).device)

        current_params = torch.cat([param.flatten() for param in model.parameters()])
        diff = current_params - self.optimal_params
        penalty = (self.fisher_matrix * (diff ** 2)).sum()
        return self.lambda_ewc * penalty


class InvertiblePriorInjection(nn.Module):
    """
    Diffeomorphic transformation for invertible prior injection.
    Enables gradient-based unlearning of physical priors.
    """
    def __init__(self, latent_dim: int):
        super().__init__()
        self.latent_dim = latent_dim
        # Simple affine coupling layer (real NVP)
        self.scale_net = nn.Sequential(
            nn.Linear(latent_dim // 2, 64),
            nn.ReLU(),
            nn.Linear(64, latent_dim - latent_dim // 2)
        )
        self.translate_net = nn.Sequential(
            nn.Linear(latent_dim // 2, 64),
            nn.ReLU(),
            nn.Linear(64, latent_dim - latent_dim // 2)
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Forward: z -> z_tilde (inject prior)."""
        z1, z2 = z.chunk(2, dim=-1)
        scale = self.scale_net(z1)
        translate = self.translate_net(z1)
        z2_tilde = z2 * torch.exp(scale) + translate
        return torch.cat([z1, z2_tilde], dim=-1)

    def inverse(self, z_tilde: torch.Tensor) -> torch.Tensor:
        """Inverse: z_tilde -> z (remove prior)."""
        z1, z2_tilde = z_tilde.chunk(2, dim=-1)
        scale = self.scale_net(z1)
        translate = self.translate_net(z1)
        z2 = (z2_tilde - translate) * torch.exp(-scale)
        return torch.cat([z1, z2], dim=-1)

    def log_det_jacobian(self, z: torch.Tensor) -> torch.Tensor:
        """Compute log |det(dz_tilde/dz)| for stability."""
        z1, _ = z.chunk(2, dim=-1)
        scale = self.scale_net(z1)
        return torch.sum(scale, dim=-1)


class UnlearningOperator:
    """
    Machine unlearning operator for flawed physical priors.
    Enforces stability and discriminability constraints.
    """
    def __init__(
        self,
        delta_stab: float = 0.1,
        gamma_disc: float = 0.8,
        eta_unl: float = 1e-2
    ):
        self.delta_stab = delta_stab
        self.gamma_disc = gamma_disc
        self.eta_unl = eta_unl

    def influence_function(self, phi_grad: torch.Tensor, rec_grad: torch.Tensor) -> torch.Tensor:
        """Compute influence of prior phi on reconstruction loss."""
        return torch.sum((phi_grad * rec_grad) ** 2, dim=[1, 2, 3])

    def unlearn(
        self,
        model: nn.Module,
        phi_grad: torch.Tensor,
        rec_grad: torch.Tensor,
        anomaly_scores: torch.Tensor,
        normal_scores: torch.Tensor
    ) -> torch.Tensor:
        """
        Perform unlearning with stability and discriminability checks.

        Args:
            model (nn.Module): Current model.
            phi_grad (Tensor): Gradient of prior phi w.r.t. input.
            rec_grad (Tensor): Gradient of reconstruction loss w.r.t. input.
            anomaly_scores (Tensor): Scores for anomalous samples.
            normal_scores (Tensor): Scores for normal samples.

        Returns:
            new_params (Tensor): Updated parameters.
        """
        # Compute influence
        influence = self.influence_function(phi_grad, rec_grad)  # (B,)
        total_influence = influence.mean()

        # Compute unlearning gradient
        unlearn_grad = torch.autograd.grad(total_influence, model.parameters(), retain_graph=True)
        param_list = list(model.parameters())
        new_params = []

        for param, grad in zip(param_list, unlearn_grad):
            if grad is None:
                new_params.append(param)
                continue
            # Apply unlearning step
            delta = self.eta_unl * grad
            new_param = param - delta

            # Stability constraint: ||Theta' - Theta||_F <= delta_stab
            if torch.norm(delta) > self.delta_stab:
                delta = delta * (self.delta_stab / torch.norm(delta))
                new_param = param - delta

            new_params.append(new_param)

        # Discriminability check
        disc_gap = anomaly_scores.mean() - normal_scores.mean()
        if disc_gap < self.gamma_disc:
            # Revert unlearning
            new_params = [param.clone() for param in param_list]

        return new_params


class LifelongLearningModule(nn.Module):
    """
    Stage 4 of PGLAB: Lifelong Learning & Unlearning Mechanisms.
    Integrates EWC, replay buffer, and invertible unlearning.
    """
    def __init__(
        self,
        latent_dim: int = 256,
        lambda_ewc: float = 5000.0,
        replay_size: int = 200,
        delta_stab: float = 0.1,
        gamma_disc: float = 0.8,
        eta_unl: float = 1e-2
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.replay_buffer = ReplayBuffer(max_size=replay_size)
        self.ewc = ElasticWeightConsolidation(lambda_ewc=lambda_ewc)
        self.prior_injector = InvertiblePriorInjection(latent_dim)
        self.unlearner = UnlearningOperator(
            delta_stab=delta_stab,
            gamma_disc=gamma_disc,
            eta_unl=eta_unl
        )

    def update_task(self, model: nn.Module, dataloader: torch.utils.data.DataLoader, device: torch.device) -> None:
        """Update EWC and replay buffer after new task."""
        # Add samples to replay buffer
        for inputs, _ in dataloader:
            self.replay_buffer.add([x for x in inputs])

        # Update EWC
        replay_loader = torch.utils.data.DataLoader(
            list(self.replay_buffer.buffer),
            batch_size=16,
            shuffle=True
        )
        self.ewc.compute_fisher_matrix(model, replay_loader, device)

    def apply_ewc_penalty(self, model: nn.Module) -> torch.Tensor:
        """Apply EWC penalty to loss."""
        return self.ewc.penalty(model)

    def inject_prior(self, z: torch.Tensor) -> torch.Tensor:
        """Inject physical prior via diffeomorphic transform."""
        return self.prior_injector(z)

    def remove_prior(self, z_tilde: torch.Tensor) -> torch.Tensor:
        """Remove physical prior (for unlearning)."""
        return self.prior_injector.inverse(z_tilde)

    def trigger_unlearning(
        self,
        model: nn.Module,
        phi_grad: torch.Tensor,
        rec_grad: torch.Tensor,
        anomaly_scores: torch.Tensor,
        normal_scores: torch.Tensor
    ) -> None:
        """Trigger unlearning when false alarms exceed threshold."""
        new_params = self.unlearner.unlearn(
            model, phi_grad, rec_grad, anomaly_scores, normal_scores
        )
        # Update model parameters in-place
        for param, new_param in zip(model.parameters(), new_params):
            param.data.copy_(new_param.data)