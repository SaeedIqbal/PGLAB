import os
from pathlib import Path
from typing import List, Tuple, Optional, Callable, Any
from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms as T


class BTAD(Dataset):
    """
    beanTech Anomaly Detection (BTAD) Dataset.

    This class provides a clean, efficient, and fully object-oriented interface
    to the BTAD dataset. It supports both training (normal-only) and testing
    (normal + anomalous) modes with optional transforms and ground truth masks.

    Attributes:
        root (Path): Root directory of the dataset.
        product (str): Product category ('product_1', 'product_2', 'product_3').
        split (str): Either 'train' or 'test'.
        transform (Optional[Callable]): Transform for image.
        target_transform (Optional[Callable]): Transform for mask.
        return_mask (bool): If True, returns ground truth mask in test mode.
        _samples (List[Tuple[Path, Optional[Path]]]): List of (image_path, mask_path).
    """

    # Valid BTAD product categories
    PRODUCTS = ["product_1", "product_2", "product_3"]

    def __init__(
        self,
        root: str = "/home/phd/datasets/btad",
        product: str = "product_1",
        split: str = "train",
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        return_mask: bool = False
    ) -> None:
        """
        Initialize the BTAD dataset.

        Args:
            root (str): Root path to BTAD (must contain product folders).
            product (str): Product category. Must be in PRODUCTS.
            split (str): 'train' or 'test'.
            transform (Optional[Callable]): Image transform (applied to RGB).
            target_transform (Optional[Callable]): Mask transform.
            return_mask (bool): If True, returns mask in test split.

        Raises:
            ValueError: If product is invalid or split is not 'train'/'test'.
            FileNotFoundError: If dataset path does not exist.
        """
        if product not in self.PRODUCTS:
            raise ValueError(f"Invalid product '{product}'. Must be one of {self.PRODUCTS}.")
        if split not in {"train", "test"}:
            raise ValueError("split must be 'train' or 'test'.")

        self.root = Path(root).resolve()
        if not self.root.exists():
            raise FileNotFoundError(f"BTAD root not found: {self.root}")

        self.product = product
        self.split = split
        self.transform = transform or self._default_transform()
        self.target_transform = target_transform
        self.return_mask = return_mask and split == "test"

        self._samples: List[Tuple[Path, Optional[Path]]] = []
        self._load_samples()

    def _default_transform(self) -> Callable:
        """Default transform: ToTensor + Normalize (ImageNet stats)."""
        return T.Compose([
            T.Resize((512, 512)),  # BTAD images are resized to 512x512 as per paper
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def _load_samples(self) -> None:
        """Populate self._samples with (image_path, mask_path) tuples."""
        product_dir = self.root / self.product
        if not product_dir.is_dir():
            raise FileNotFoundError(f"Product directory not found: {product_dir}")

        split_dir = product_dir / self.split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Split directory not found: {split_dir}")

        # Training: only 'ok' images, no masks
        if self.split == "train":
            ok_dir = split_dir / "ok"
            if not ok_dir.is_dir():
                raise FileNotFoundError(f"'ok' directory not found in train split: {ok_dir}")
            for img_path in sorted(ok_dir.glob("*.png")):
                self._samples.append((img_path, None))
        else:
            # Test: all subdirs (e.g., 'ok', 'ko', 'scratch', 'dent', ...)
            for defect_dir in sorted(split_dir.iterdir()):
                if not defect_dir.is_dir():
                    continue
                for img_path in sorted(defect_dir.glob("*.png")):
                    # Ground truth mask path (same name + _mask.png)
                    mask_path = product_dir / "ground_truth" / defect_dir.name / f"{img_path.stem}_mask.png"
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
                # 'ok' test images have no mask → return zero mask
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
    def get_products(cls) -> List[str]:
        return cls.PRODUCTS.copy()

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(\n"
            f"  root={self.root},\n"
            f"  product='{self.product}',\n"
            f"  split='{self.split}',\n"
            f"  samples={len(self)},\n"
            f"  return_mask={self.return_mask}\n"
            f")"
        )