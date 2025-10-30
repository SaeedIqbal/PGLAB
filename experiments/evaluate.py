import os
import argparse
import yaml
import torch
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Tuple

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
from pglab.utils.visualization import AnomalyVisualizer


class PGLABEvaluator:
    """
    End-to-end evaluator for the Physics-Grounded Lifelong Anomaly Bottleneck (PGLAB).
    Supports all industrial datasets and computes all metrics with visualization.
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.device = torch.device(config["device"] if torch.cuda.is_available() else "cpu")
        self.output_dir = Path(config["output_dir"])
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Initialize components
        self._setup_model()
        self._setup_data()
        self.metrics = AnomalyMetrics()
        self.visualizer = AnomalyVisualizer(save_dir=str(self.output_dir / "visualizations"))

    def _setup_model(self) -> None:
        """Initialize PGLAB components from checkpoint."""
        latent_dim = self.config["model"]["latent_dim"]
        backbone_type = self.config["model"]["backbone"]

        if backbone_type == "cnn":
            self.backbone = PGLABCNN(in_channels=3, latent_dim=latent_dim)
        else:  # "vit"
            self.backbone = PGLABViT(in_channels=3, latent_dim=latent_dim)

        self.pgc = PhysicsGuidedCompression(
            dict_height=128,
            dict_width=128,
            latent_dim=latent_dim,
            use_angle=self.config["dataset"] in ["mstar"]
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

        self.model = torch.nn.ModuleDict({
            "backbone": self.backbone,
            "pgc": self.pgc,
            "agg": self.agg,
            "cmc": self.cmc
        }).to(self.device)

        # Load checkpoint
        ckpt_path = self.config["checkpoint"]
        if not Path(ckpt_path).exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
        state_dict = torch.load(ckpt_path, map_location=self.device)
        self.model.load_state_dict(state_dict, strict=False)
        self.model.eval()

    def _get_modalities(self) -> List[str]:
        """Get modalities based on dataset."""
        if self.config["dataset"] == "visa":
            return ["rgb", "depth", "thermal"]
        elif self.config["dataset"] == "ispad":
            return ["rgb", "log"]
        else:  # mvtec, btad
            return ["rgb"]

    def _setup_data(self) -> None:
        """Initialize test dataset."""
        data_root = "/home/phd/datasets"
        batch_size = self.config.get("batch_size", 1)  # Use batch_size=1 for visualization

        if self.config["dataset"] == "mvtec_ad":
            self.test_set = MVTecAD(root=f"{data_root}/mvtec_ad", category=self.config["category"], split="test", return_mask=True)
        elif self.config["dataset"] == "btad":
            self.test_set = BTAD(root=f"{data_root}/btad", product=self.config["category"], split="test", return_mask=True)
        elif self.config["dataset"] == "visa":
            self.test_set = VisA(root=f"{data_root}/visa", category=self.config["category"], split="test", return_mask=True)
        elif self.config["dataset"] == "ispad":
            self.test_set = ISPAD(root=f"{data_root}/ispad", split="test", return_mask=True)
        else:
            raise ValueError(f"Unsupported dataset: {self.config['dataset']}")

        self.test_loader = torch.utils.data.DataLoader(
            self.test_set, batch_size=batch_size, shuffle=False, num_workers=4
        )

    def _forward_pass(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass to compute anomaly map."""
        with torch.no_grad():
            # Stage 1: Physics-Guided Compression
            s = batch["rgb"]
            s_complex = torch.stack([s, torch.zeros_like(s)], dim=-1)
            s_flat = s_complex.permute(0, 2, 3, 1, 4).flatten(1, 2)
            z_pgc = self.pgc(s_flat)

            # Stage 2: Adaptive Aggregation
            # Simplified: use original input as reconstruction
            recons = [s] * 3
            x_agg = self.agg(s, recons)

            # Stage 3: Cross-Modal Compression
            z_backbone, _ = self.backbone(x_agg)
            targets = {k: v for k, v in batch.items() if k in self.cmc.modalities}
            recons, _ = self.cmc(z_backbone, targets)

            # Compute anomaly map as reconstruction error
            anomaly_map = torch.mean((batch["rgb"] - recons["rgb"]) ** 2, dim=1, keepdim=True)  # (B, 1, H, W)
            mask = batch.get("mask", None)

            return anomaly_map, mask

    def evaluate(self) -> Dict[str, float]:
        """Evaluate and compute all metrics."""
        anomaly_maps = []
        ground_truths = []
        image_scores = []
        image_labels = []

        for batch in self.test_loader:
            batch = {k: v.to(self.device) for k, v in batch.items()}
            anomaly_map, mask = self._forward_pass(batch)

            # Collect for metrics
            anomaly_maps.append(anomaly_map.cpu().numpy())
            if mask is not None:
                ground_truths.append(mask.cpu().numpy())
                image_labels.append(1 if mask.sum() > 0 else 0)
            else:
                image_labels.append(0)

            image_scores.append(anomaly_map.mean().item())

        # Stack arrays
        anomaly_maps = np.concatenate(anomaly_maps, axis=0)
        ground_truths = np.concatenate(ground_truths, axis=0) if ground_truths else None
        image_scores = np.array(image_scores)
        image_labels = np.array(image_labels)

        # Compute metrics
        metrics = self.metrics.compute_all(
            anomaly_maps=anomaly_maps,
            ground_truth=ground_truths,
            image_scores=image_scores,
            image_labels=image_labels
        )

        # Save metrics
        import json
        with open(self.output_dir / "metrics.json", "w") as f:
            json.dump({k: float(v) for k, v in metrics.items()}, f, indent=2)

        return metrics

    def visualize_samples(self, num_samples: int = 5) -> None:
        """Generate visualizations for top anomaly samples."""
        self.model.eval()
        scores = []
        batches = []

        # First pass: collect scores
        for batch in self.test_loader:
            batch = {k: v.to(self.device) for k, v in batch.items()}
            anomaly_map, _ = self._forward_pass(batch)
            scores.append(anomaly_map.mean().item())
            batches.append(batch)

        # Get top-k samples
        top_indices = np.argsort(scores)[-num_samples:][::-1]

        for i, idx in enumerate(top_indices):
            batch = batches[idx]
            anomaly_map, mask = self._forward_pass(batch)

            # Convert to numpy
            rgb = batch["rgb"][0].cpu().numpy().transpose(1, 2, 0)
            amap = anomaly_map[0, 0].cpu().numpy()
            gt = mask[0, 0].cpu().numpy() if mask is not None else None

            # Plot
            self.visualizer.plot_anomaly_overlay(
                rgb=rgb,
                anomaly_map=amap,
                ground_truth=gt,
                title=f"Sample {i+1} - Score: {scores[idx]:.4f}",
                filename=f"anomaly_sample_{i+1}.png"
            )

    def run(self) -> None:
        """Run full evaluation."""
        print(f"Evaluating {self.config['dataset']}/{self.config['category']}...")
        metrics = self.evaluate()
        
        print("Metrics:")
        for k, v in metrics.items():
            print(f"  {k.upper()}: {v:.4f}")
        
        # Generate visualizations
        self.visualize_samples(num_samples=5)
        print(f"Results saved to {self.output_dir}")


def load_config(config_path: str) -> Dict[str, Any]:
    """Load YAML configuration."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path to config file")
    args = parser.parse_args()

    config = load_config(args.config)
    evaluator = PGLABEvaluator(config)
    evaluator.run()


if __name__ == "__main__":
    main()