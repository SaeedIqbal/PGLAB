import os
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import ListedColormap
import umap

# Set global style
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times"],
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.titlesize": 14
})


class AnomalyVisualizer:
    """
    A unified, object-oriented interface for generating publication-quality
    visualizations for industrial anomaly detection.
    All methods are implemented from scratch with optimized principles.
    """

    def __init__(self, save_dir: str = "/home/phd/datasets/pglab_viz"):
        """
        Initialize visualizer with output directory.

        Args:
            save_dir (str): Directory to save figures.
        """
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        # Define colormaps
        self.anomaly_cmap = ListedColormap(['black', 'red'], name='anomaly')
        self.viridis = plt.cm.viridis
        self.plasma = plt.cm.plasma

    def _to_numpy(self, x: Any) -> np.ndarray:
        """Convert tensor or array to numpy."""
        if isinstance(x, np.ndarray):
            return x
        elif hasattr(x, 'detach'):
            return x.detach().cpu().numpy()
        else:
            return np.array(x)

    def _normalize_image(self, img: np.ndarray) -> np.ndarray:
        """Normalize image to [0, 1] for display."""
        img = self._to_numpy(img)
        if img.ndim == 3 and img.shape[0] == 3:
            img = np.transpose(img, (1, 2, 0))
        img = img.astype(np.float32)
        img = (img - img.min()) / (img.max() - img.min() + 1e-8)
        return img

    def plot_anomaly_overlay(
        self,
        rgb: np.ndarray,
        anomaly_map: np.ndarray,
        ground_truth: Optional[np.ndarray] = None,
        title: str = "Anomaly Overlay",
        filename: Optional[str] = None
    ) -> None:
        """
        Plot RGB image with anomaly map overlay.

        Args:
            rgb (np.ndarray): RGB image, shape (H, W, 3)
            anomaly_map (np.ndarray): Anomaly scores, shape (H, W)
            ground_truth (np.ndarray, optional): Ground truth mask, shape (H, W)
            title (str): Plot title
            filename (str, optional): Save filename
        """
        fig, axes = plt.subplots(1, 3 if ground_truth is not None else 2, figsize=(10, 4))
        if ground_truth is None:
            axes = [axes[0], axes[1]]

        # Original RGB
        axes[0].imshow(self._normalize_image(rgb))
        axes[0].set_title("RGB")
        axes[0].axis('off')

        # Anomaly map
        anomaly_map = self._to_numpy(anomaly_map)
        axes[1].imshow(self._normalize_image(rgb))
        axes[1].imshow(anomaly_map, cmap='jet', alpha=0.6)
        axes[1].set_title("Anomaly Map")
        axes[1].axis('off')

        # Ground truth (if provided)
        if ground_truth is not None:
            axes[2].imshow(self._normalize_image(rgb))
            axes[2].imshow(ground_truth, cmap=self.anomaly_cmap, alpha=0.6)
            axes[2].set_title("Ground Truth")
            axes[2].axis('off')

        plt.suptitle(title)
        plt.tight_layout()
        if filename:
            plt.savefig(self.save_dir / filename, dpi=300, bbox_inches='tight')
        plt.show()

    def plot_reconstruction_stages(
        self,
        rgb: np.ndarray,
        recons: List[np.ndarray],
        titles: Optional[List[str]] = None,
        filename: Optional[str] = None
    ) -> None:
        """
        Plot multi-stage reconstructions from ISTA unfolding.

        Args:
            rgb (np.ndarray): Original RGB image
            recons (List[np.ndarray]): List of reconstructions
            titles (List[str], optional): Titles for each stage
            filename (str, optional): Save filename
        """
        n_stages = len(recons)
        fig, axes = plt.subplots(2, n_stages + 1, figsize=(3 * (n_stages + 1), 6))

        # Original RGB
        axes[0, 0].imshow(self._normalize_image(rgb))
        axes[0, 0].set_title("Original")
        axes[0, 0].axis('off')
        axes[1, 0].axis('off')

        for i, recon in enumerate(recons):
            # Reconstruction
            axes[0, i + 1].imshow(self._normalize_image(recon))
            stage_title = titles[i] if titles else f"Stage {i+1}"
            axes[0, i + 1].set_title(stage_title)
            axes[0, i + 1].axis('off')

            # Residual
            residual = np.abs(self._normalize_image(rgb) - self._normalize_image(recon))
            residual = np.mean(residual, axis=2) if residual.ndim == 3 else residual
            im = axes[1, i + 1].imshow(residual, cmap='hot')
            axes[1, i + 1].set_title("Residual")
            axes[1, i + 1].axis('off')
            plt.colorbar(im, ax=axes[1, i + 1], fraction=0.046, pad=0.04)

        plt.tight_layout()
        if filename:
            plt.savefig(self.save_dir / filename, dpi=300, bbox_inches='tight')
        plt.show()

    def plot_physics_violation(
        self,
        rgb: np.ndarray,
        violation_map: np.ndarray,
        physics_law: str = "Thermo-Mechanical",
        filename: Optional[str] = None
    ) -> None:
        """
        Plot physics violation heatmap.

        Args:
            rgb (np.ndarray): RGB image
            violation_map (np.ndarray): Physics violation scores
            physics_law (str): Physics law name
            filename (str, optional): Save filename
        """
        fig, axes = plt.subplots(1, 2, figsize=(8, 4))

        # RGB
        axes[0].imshow(self._normalize_image(rgb))
        axes[0].set_title("RGB")
        axes[0].axis('off')

        # Violation map
        violation_map = self._to_numpy(violation_map)
        im = axes[1].imshow(violation_map, cmap='plasma')
        axes[1].set_title(f"{physics_law} Violation")
        axes[1].axis('off')
        plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

        plt.tight_layout()
        if filename:
            plt.savefig(self.save_dir / filename, dpi=300, bbox_inches='tight')
        plt.show()

    def plot_uncertainty_salience(
        self,
        rgb: np.ndarray,
        uncertainty: np.ndarray,
        salience: np.ndarray,
        weights: np.ndarray,
        filename: Optional[str] = None
    ) -> None:
        """
        Plot uncertainty, salience, and adaptive weights.

        Args:
            rgb (np.ndarray): RGB image
            uncertainty (np.ndarray): Uncertainty map
            salience (np.ndarray): Salience map
            weights (np.ndarray): Adaptive weights
            filename (str, optional): Save filename
        """
        fig, axes = plt.subplots(2, 2, figsize=(8, 8))

        # RGB
        axes[0, 0].imshow(self._normalize_image(rgb))
        axes[0, 0].set_title("RGB")
        axes[0, 0].axis('off')

        # Uncertainty
        uncertainty = self._to_numpy(uncertainty)
        im1 = axes[0, 1].imshow(uncertainty, cmap='viridis')
        axes[0, 1].set_title("Uncertainty")
        axes[0, 1].axis('off')
        plt.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.04)

        # Salience
        salience = self._to_numpy(salience)
        im2 = axes[1, 0].imshow(salience, cmap='plasma')
        axes[1, 0].set_title("Salience")
        axes[1, 0].axis('off')
        plt.colorbar(im2, ax=axes[1, 0], fraction=0.046, pad=0.04)

        # Weights
        weights = self._to_numpy(weights)
        im3 = axes[1, 1].imshow(weights, cmap='coolwarm')
        axes[1, 1].set_title("Adaptive Weights")
        axes[1, 1].axis('off')
        plt.colorbar(im3, ax=axes[1, 1], fraction=0.046, pad=0.04)

        plt.tight_layout()
        if filename:
            plt.savefig(self.save_dir / filename, dpi=300, bbox_inches='tight')
        plt.show()

    def plot_latent_umap(
        self,
        latents: np.ndarray,
        labels: np.ndarray,
        title: str = "Latent Space UMAP",
        filename: Optional[str] = None
    ) -> None:
        """
        Plot UMAP projection of latent codes.

        Args:
            latents (np.ndarray): Latent codes, shape (N, D)
            labels (np.ndarray): Binary labels (0=normal, 1=anomaly)
            title (str): Plot title
            filename (str, optional): Save filename
        """
        # Reduce dimensionality
        reducer = umap.UMAP(n_components=2, random_state=42)
        embedding = reducer.fit_transform(latents)

        # Plot
        plt.figure(figsize=(6, 5))
        scatter = plt.scatter(embedding[:, 0], embedding[:, 1], c=labels, cmap='coolwarm', s=10)
        plt.colorbar(scatter)
        plt.title(title)
        plt.xlabel("UMAP 1")
        plt.ylabel("UMAP 2")

        if filename:
            plt.savefig(self.save_dir / filename, dpi=300, bbox_inches='tight')
        plt.show()

    def plot_ablation_comparison(
        self,
        metrics_dict: Dict[str, Dict[str, float]],
        filename: Optional[str] = None
    ) -> None:
        """
        Plot ablation study results.

        Args:
            metrics_dict (Dict): Dictionary of metrics per ablation variant
            filename (str, optional): Save filename
        """
        variants = list(metrics_dict.keys())
        metrics = list(metrics_dict[variants[0]].keys())

        x = np.arange(len(variants))
        width = 0.2

        fig, ax = plt.subplots(figsize=(10, 6))
        for i, metric in enumerate(metrics):
            values = [metrics_dict[v][metric] for v in variants]
            ax.bar(x + i * width, values, width, label=metric)

        ax.set_xlabel('Ablation Variant')
        ax.set_ylabel('Score (%)')
        ax.set_title('Ablation Study')
        ax.set_xticks(x + width * (len(metrics) - 1) / 2)
        ax.set_xticklabels(variants, rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        if filename:
            plt.savefig(self.save_dir / filename, dpi=300, bbox_inches='tight')
        plt.show()