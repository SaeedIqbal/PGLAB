import os
import json
from pathlib import Path
from typing import List, Tuple, Optional, Callable, Any
from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms as T


class MVTecAD(Dataset):
    """
    MVTec Anomaly Detection Dataset.

    This class provides a clean, efficient, and fully object-oriented interface
    to the MVTec AD dataset. It supports both training (normal-only) and testing
    (normal + anomalous) modes with optional transforms and ground truth masks.

    Attributes:
        root (Path): Root directory of the dataset.
        category (str): Object or texture category (e.g., 'bottle', 'cable').
        split (str): Either 'train' or 'test'.
        transform (Optional[Callable]): Transform for image.
        target_transform (Optional[Callable]): Transform for mask.
        return_mask (bool): If True, returns ground truth mask in test mode.
        _samples (List[Tuple[Path, Optional[Path]]]): List of (image_path, mask_path).
    """

    # Valid MVTec AD categories
    CATEGORIES = [
        "bottle", "cable", "capsule", "carpet", "grid",
        "hazelnut", "leather", "metal_nut", "pill", "screw",
        "tile", "toothbrush", "transistor", "wood", "zipper"
    ]

    def __init__(
        self,
        root: str = "/home/phd/datasets/mvtec_ad",
        category: str = "bottle",
        split: str = "train",
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        return_mask: bool = False
    ) -> None:
        """
        Initialize the MVTecAD dataset.

        Args:
            root (str): Root path to MVTec AD (must contain category folders).
            category (str): Dataset category. Must be in CATEGORIES.
            split (str): 'train' or 'test'.
            transform (Optional[Callable]): Image transform (applied to RGB).
            target_transform (Optional[Callable]): Mask transform.
            return_mask (bool): If True, returns mask in test split.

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
            raise FileNotFoundError(f"MVTec AD root not found: {self.root}")

        self.category = category
        self.split = split
        self.transform = transform or self._default_transform()
        self.target_transform = target_transform
        self.return_mask = return_mask and split == "test"

        self._samples: List[Tuple[Path, Optional[Path]]] = []
        self._load_samples()

    def _default_transform(self) -> Callable:
        """Default transform: ToTensor + Normalize (ImageNet stats)."""
        return T.Compose([
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def _load_samples(self) -> None:
        """Populate self._samples with (image_path, mask_path) tuples."""
        category_dir = self.root / self.category
        if not category_dir.is_dir():
            raise FileNotFoundError(f"Category directory not found: {category_dir}")

        split_dir = category_dir / self.split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Split directory not found: {split_dir}")

        # Training: only 'good' images, no masks
        if self.split == "train":
            good_dir = split_dir / "good"
            if not good_dir.is_dir():
                raise FileNotFoundError(f"'good' directory not found in train split: {good_dir}")
            for img_path in sorted(good_dir.glob("*.png")):
                self._samples.append((img_path, None))
        else:
            # Test: all subdirs (e.g., 'good', 'scratch', 'dent', ...)
            for defect_dir in sorted(split_dir.iterdir()):
                if not defect_dir.is_dir():
                    continue
                for img_path in sorted(defect_dir.glob("*.png")):
                    # Ground truth mask path
                    mask_path = category_dir / "ground_truth" / defect_dir.name / f"{img_path.stem}_mask.png"
                    mask_path = mask_path if mask_path.exists() else None
                    self._samples.append((img_path, mask_path))

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> Tuple[Any, ...]:
        """
        Get a sample.

        Returns:
            Tuple of (image, ...) depending on split and return_mask:
            - Train: (image,)
            - Test without mask: (image,)
            - Test with mask: (image, mask)
        """
        img_path, mask_path = self._samples[idx]

        # Load image
        image = Image.open(img_path).convert("RGB")
        image = self.transform(image)

        if self.split == "train":
            return (image,)

        # Test split
        if self.return_mask:
            if mask_path is not None:
                mask = Image.open(mask_path).convert("L")
                if self.target_transform:
                    mask = self.target_transform(mask)
                else:
                    mask = T.ToTensor()(mask)
                return (image, mask)
            else:
                # 'good' test images have no mask → return zero mask
                mask = torch.zeros(1, image.shape[1], image.shape[2], dtype=torch.float32)
                return (image, mask)
        else:
            return (image,)

    @property
    def num_images(self) -> int:
        return len(self)

    def get_image_path(self, idx: int) -> Path:
        return self._samples[idx][0]

    def get_mask_path(self, idx: int) -> Optional[Path]:
        return self._samples[idx][1]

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