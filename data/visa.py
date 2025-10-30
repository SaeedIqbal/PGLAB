import os
from pathlib import Path
from typing import List, Tuple, Optional, Callable, Any
from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms as T


class VisA(Dataset):
    """
    Visual Anomaly Detection Benchmark (VisA) Dataset.

    This class provides a clean, efficient, and fully object-oriented interface
    to the VisA dataset. It supports both training (normal-only) and testing
    (normal + anomalous) modes with optional transforms and ground truth masks.

    Attributes:
        root (Path): Root directory of the dataset.
        category (str): Object category (e.g., 'candle', 'capsules', 'macaron').
        split (str): Either 'train' or 'test'.
        transform (Optional[Callable]): Transform for RGB image.
        target_transform (Optional[Callable]): Transform for depth mask or anomaly mask.
        return_mask (bool): If True, returns ground truth anomaly mask in test mode.
        _samples (List[Tuple[Path, Optional[Path], Optional[Path]]]): (rgb_path, depth_path, mask_path)
    """

    # Valid VisA categories (12 classes as per CVPR 2023)
    CATEGORIES = [
        "candle", "capsules", "cashew", "chewinggum", "fryum",
        "macaron", "noodles", "pipe_fryum", "screw", "spaghetti",
        "toothbrush", "wine"
    ]

    def __init__(
        self,
        root: str = "/home/phd/datasets/visa",
        category: str = "candle",
        split: str = "train",
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        return_mask: bool = False
    ) -> None:
        """
        Initialize the VisA dataset.

        Args:
            root (str): Root path to VisA (must contain category folders).
            category (str): Dataset category. Must be in CATEGORIES.
            split (str): 'train' or 'test'.
            transform (Optional[Callable]): Transform for RGB image.
            target_transform (Optional[Callable]): Transform for mask.
            return_mask (bool): If True, returns anomaly mask in test split.

        Raises:
            ValueError: If category is invalid or split is not 'train'/'test'.
            FileNotFoundError: If dataset path does not exist.
        """
        if category not in self.CATEGORIES:
            raise ValueError(f"Invalid category '{category}'. Must be one of {self.CATEGORIES}.")
        if split not in {"train", "test"}:
            raise ValueError("split must be 'train' or 'test'.")

        self.root = Path(root).resolve()
        if not self.root.exists():
            raise FileNotFoundError(f"VisA root not found: {self.root}")

        self.category = category
        self.split = split
        self.transform = transform or self._default_transform()
        self.target_transform = target_transform
        self.return_mask = return_mask and split == "test"

        self._samples: List[Tuple[Path, Optional[Path], Optional[Path]]] = []
        self._load_samples()

    def _default_transform(self) -> Callable:
        """Default transform: Resize to 512x512, ToTensor, Normalize."""
        return T.Compose([
            T.Resize((512, 512)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def _load_samples(self) -> None:
        """Populate self._samples with (rgb_path, depth_path, mask_path) tuples."""
        category_dir = self.root / self.category
        if not category_dir.is_dir():
            raise FileNotFoundError(f"Category directory not found: {category_dir}")

        split_dir = category_dir / self.split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Split directory not found: {split_dir}")

        # Training: only 'good' images, no masks
        if self.split == "train":
            good_dir = split_dir / "good"
            rgb_dir = good_dir / "rgb"
            depth_dir = good_dir / "depth"
            if not rgb_dir.is_dir() or not depth_dir.is_dir():
                raise FileNotFoundError(f"'rgb' or 'depth' directory missing in train split: {good_dir}")
            for rgb_path in sorted(rgb_dir.glob("*.JPG")):
                depth_path = depth_dir / f"{rgb_path.stem}.png"
                if not depth_path.exists():
                    depth_path = None
                self._samples.append((rgb_path, depth_path, None))
        else:
            # Test: all subdirs (e.g., 'good', 'bent', 'break', ...)
            for defect_dir in sorted(split_dir.iterdir()):
                if not defect_dir.is_dir():
                    continue
                rgb_dir = defect_dir / "rgb"
                depth_dir = defect_dir / "depth"
                gt_dir = category_dir / "ground_truth" / defect_dir.name
                if not rgb_dir.is_dir():
                    continue
                for rgb_path in sorted(rgb_dir.glob("*.JPG")):
                    depth_path = depth_dir / f"{rgb_path.stem}.png"
                    depth_path = depth_path if depth_path.exists() else None
                    mask_path = gt_dir / f"{rgb_path.stem}_mask.png"
                    mask_path = mask_path if mask_path.exists() else None
                    self._samples.append((rgb_path, depth_path, mask_path))

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> Tuple[Any, ...]:
        """
        Get a sample.

        Returns:
            Tuple of (rgb, depth, ...) depending on split and return_mask:
            - Train: (rgb, depth)  [depth may be None]
            - Test without mask: (rgb, depth)
            - Test with mask: (rgb, depth, mask)
        """
        rgb_path, depth_path, mask_path = self._samples[idx]

        # Load RGB
        rgb = Image.open(rgb_path).convert("RGB")
        rgb = self.transform(rgb)

        # Load depth if available
        depth = None
        if depth_path is not None:
            depth = Image.open(depth_path).convert("L")
            depth = T.Compose([
                T.Resize((512, 512)),
                T.ToTensor()
            ])(depth)
        else:
            depth = torch.zeros(1, 512, 512, dtype=torch.float32)

        if self.split == "train":
            return (rgb, depth)

        # Test split
        if self.return_mask:
            if mask_path is not None:
                mask = Image.open(mask_path).convert("L")
                if self.target_transform:
                    mask = self.target_transform(mask)
                else:
                    mask = T.Compose([
                        T.Resize((512, 512)),
                        T.ToTensor()
                    ])(mask)
                return (rgb, depth, mask)
            else:
                # 'good' test images have no mask → return zero mask
                mask = torch.zeros(1, 512, 512, dtype=torch.float32)
                return (rgb, depth, mask)
        else:
            return (rgb, depth)

    @property
    def num_images(self) -> int:
        return len(self)

    def get_rgb_path(self, idx: int) -> Path:
        return self._samples[idx][0]

    def get_depth_path(self, idx: int) -> Optional[Path]:
        return self._samples[idx][1]

    def get_mask_path(self, idx: int) -> Optional[Path]:
        return self._samples[idx][2]

    @classmethod
    def get_categories(cls) -> List[str]:
        return cls.CATEGORIES.copy()

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(\n"
            f"  root={self.root},\n"
            f"  category='{self.category}',\n"
            f"  split='{self.split}',\n"
            f"  samples={len(self)},\n"
            f"  return_mask={self.return_mask}\n"
            f")"
        )