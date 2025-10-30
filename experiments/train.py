import os
import argparse
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path
from typing import Dict, Any, Optional

# Local imports
from pglab.data.mvtec_ad import MVTecAD
from pglab.data.btad import BTAD
from pglab.data.visa import VisA
from pglab.data.ispad import ISPAD
from pglab.models.physics_guided_compression import PhysicsGuidedCompression
from pglab.models.adaptive_aggregation import AdaptiveAggregation
from pglab.models.cross_modal_compression import CrossModalCompression
from pglab.models.lifelong_learning import LifelongLearningModule
from pglab.models.backbone import PGLABCNN, PGLABViT
from pglab.utils.metrics import AnomalyMetrics
from pglab.utils.physics import PhysicsConsistency


class PGLABTrainer:
    """
    End-to-end trainer for the Physics-Grounded Lifelong Anomaly Bottleneck (PGLAB).
    Supports all industrial datasets and implements continual learning + unlearning.
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.device = torch.device(config["device"] if torch.cuda.is_available() else "cpu")
        self.output_dir = Path(config["output_dir"])
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Initialize components
        self._setup_model()
        self._setup_data()
        self._setup_optimizer()
        self._setup_physics()
        self._setup_lifelong()

        # Metrics
        self.metrics = AnomalyMetrics()

    def _setup_model(self) -> None:
        """Initialize PGLAB components."""
        latent_dim = self.config["model"]["latent_dim"]
        backbone_type = self.config["model"]["backbone"]

        if backbone_type == "cnn":
            self.backbone = PGLABCNN(
                in_channels=3,
                latent_dim=latent_dim
            )
        else:  # "vit"
            self.backbone = PGLABViT(
                in_channels=3,
                latent_dim=latent_dim
            )

        self.pgc = PhysicsGuidedCompression(
            dict_height=128,
            dict_width=128,
            latent_dim=latent_dim,
            use_angle=self.config["dataset"] in ["mstar"]  # SAR-only
        )

        self.agg = AdaptiveAggregation(
            num_stages=3,
            beta=self.config["agg"]["beta"],
            alpha_sal=self.config["agg"]["alpha_sal"]
        )

        modalities = self._get_modalities()
        self.cmc = CrossModalCompression(
            latent_dim=latent_dim,
            modalities=modalities,
            physics_law=self.config["physics"]["law"],
            delta_phys=self.config["physics"]["delta_phys"],
            eta=self.config["physics"]["eta"],
            beta_tv=self.config["physics"]["beta_tv"]
        )

        self.model = nn.ModuleDict({
            "backbone": self.backbone,
            "pgc": self.pgc,
            "agg": self.agg,
            "cmc": self.cmc
        }).to(self.device)

    def _get_modalities(self) -> list:
        """Get modalities based on dataset."""
        if self.config["dataset"] == "visa":
            return ["rgb", "depth", "thermal"]
        elif self.config["dataset"] == "ispad":
            return ["rgb", "log"]
        else:  # mvtec, btad
            return ["rgb"]

    def _setup_data(self) -> None:
        """Initialize dataset and dataloader."""
        data_root = "/home/phd/datasets"
        batch_size = self.config["training"]["batch_size"]

        if self.config["dataset"] == "mvtec_ad":
            train_set = MVTecAD(root=f"{data_root}/mvtec_ad", category=self.config["category"], split="train")
            test_set = MVTecAD(root=f"{data_root}/mvtec_ad", category=self.config["category"], split="test", return_mask=True)
        elif self.config["dataset"] == "btad":
            train_set = BTAD(root=f"{data_root}/btad", product=self.config["category"], split="train")
            test_set = BTAD(root=f"{data_root}/btad", product=self.config["category"], split="test", return_mask=True)
        elif self.config["dataset"] == "visa":
            train_set = VisA(root=f"{data_root}/visa", category=self.config["category"], split="train")
            test_set = VisA(root=f"{data_root}/visa", category=self.config["category"], split="test", return_mask=True)
        elif self.config["dataset"] == "ispad":
            train_set = ISPAD(root=f"{data_root}/ispad", split="train")
            test_set = ISPAD(root=f"{data_root}/ispad", split="test", return_mask=True)
        else:
            raise ValueError(f"Unsupported dataset: {self.config['dataset']}")

        self.train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=4)
        self.test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=4)

    def _setup_optimizer(self) -> None:
        """Initialize optimizer and scheduler."""
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.config["training"]["lr"],
            weight_decay=self.config["training"]["weight_decay"]
        )
        self.scheduler = optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=self.config["training"]["lr"],
            epochs=self.config["training"]["epochs"],
            steps_per_epoch=len(self.train_loader)
        )

    def _setup_physics(self) -> None:
        """Initialize physics consistency module."""
        self.physics = PhysicsConsistency(device=self.device)

    def _setup_lifelong(self) -> None:
        """Initialize lifelong learning module."""
        self.ll_module = LifelongLearningModule(
            latent_dim=self.config["model"]["latent_dim"],
            lambda_ewc=self.config["lifelong"]["lambda_ewc"],
            replay_size=self.config["lifelong"]["replay_size"],
            delta_stab=self.config["lifelong"]["delta_stab"],
            gamma_disc=self.config["lifelong"]["gamma_disc"],
            eta_unl=self.config["lifelong"]["eta_unl"]
        )

    def _forward_pass(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Forward pass through PGLAB pipeline."""
        # Stage 1: Physics-Guided Compression
        if "depth" in batch:
            s = batch["rgb"]
        else:
            s = batch["rgb"]
        # Convert to complex if needed (for SAR)
        s_complex = torch.stack([s, torch.zeros_like(s)], dim=-1)  # (B, C, H, W, 2)
        s_flat = s_complex.permute(0, 2, 3, 1, 4).flatten(1, 2)  # (B, H*W, C, 2)
        z_pgc = self.pgc(s_flat)  # (B, L)

        # Stage 2: Adaptive Aggregation
        recons = [self.pgc.Phi_real @ z_pgc.t(), self.pgc.Phi_imag @ z_pgc.t()]  # Simplified
        # In practice, use ISTA reconstructions
        x_agg = self.agg(s, recons)

        # Stage 3: Cross-Modal Compression
        z_backbone, _ = self.backbone(x_agg)
        targets = {k: v for k, v in batch.items() if k in self.cmc.modalities}
        recons, losses = self.cmc(z_backbone, targets)

        return {
            "reconstructions": recons,
            "losses": losses,
            "latent": z_backbone
        }

    def train_epoch(self, epoch: int) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0

        for batch_idx, batch in enumerate(self.train_loader):
            # Move to device
            batch = {k: v.to(self.device) for k, v in batch.items()}

            # Forward pass
            output = self._forward_pass(batch)
            loss = output["losses"]["reconstruction"] + output["losses"]["physics"] + output["losses"]["tv"]

            # Add EWC penalty if applicable
            if epoch > 0:
                loss += self.ll_module.apply_ewc_penalty(self.model)

            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            self.scheduler.step()

            total_loss += loss.item()

            # Update replay buffer
            if "rgb" in batch:
                self.ll_module.replay_buffer.add([batch["rgb"][i] for i in range(batch["rgb"].size(0))])

        return total_loss / len(self.train_loader)

    def evaluate(self) -> Dict[str, float]:
        """Evaluate on test set."""
        self.model.eval()
        anomaly_maps = []
        ground_truths = []
        image_scores = []
        image_labels = []

        with torch.no_grad():
            for batch in self.test_loader:
                batch = {k: v.to(self.device) for k, v in batch.items()}
                output = self._forward_pass(batch)

                # Compute anomaly maps (reconstruction error)
                for i in range(batch["rgb"].size(0)):
                    rec_error = torch.mean((batch["rgb"][i] - output["reconstructions"]["rgb"][i]) ** 2, dim=0)
                    anomaly_maps.append(rec_error.cpu().numpy())
                    if "mask" in batch:
                        ground_truths.append(batch["mask"][i].cpu().numpy())
                    image_scores.append(rec_error.mean().item())
                    image_labels.append(1 if "mask" in batch and batch["mask"][i].sum() > 0 else 0)

        # Compute metrics
        metrics = self.metrics.compute_all(
            anomaly_maps=np.array(anomaly_maps),
            ground_truth=np.array(ground_truths),
            image_scores=np.array(image_scores),
            image_labels=np.array(image_labels)
        )
        return metrics

    def train(self) -> None:
        """Full training loop."""
        best_auroc = 0.0

        for epoch in range(self.config["training"]["epochs"]):
            train_loss = self.train_epoch(epoch)
            metrics = self.evaluate()

            print(f"Epoch {epoch+1}/{self.config['training']['epochs']}")
            print(f"  Train Loss: {train_loss:.4f}")
            print(f"  AUROC: {metrics['auroc']:.4f}, PRO: {metrics['pro']:.4f}, FAR: {metrics['far']:.4f}")

            # Save best model
            if metrics["auroc"] > best_auroc:
                best_auroc = metrics["auroc"]
                torch.save(self.model.state_dict(), self.output_dir / "best_model.pth")

            # Update EWC after each epoch
            self.ll_module.update_task(self.model, self.train_loader, self.device)

        print(f"Training completed. Best AUROC: {best_auroc:.4f}")


def load_config(config_path: str) -> Dict[str, Any]:
    """Load YAML configuration."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path to config file")
    args = parser.parse_args()

    config = load_config(args.config)
    trainer = PGLABTrainer(config)
    trainer.train()


if __name__ == "__main__":
    main()