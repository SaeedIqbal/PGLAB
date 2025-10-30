import os
from pathlib import Path
from typing import List, Tuple, Optional, Callable, Any
from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms as T


class ISPAD(Dataset):
    """
    Industrial Screen Printing Anomaly Detection (ISP-AD) Dataset.

    This class provides a clean, efficient, and fully object-oriented interface
    to the ISP-AD dataset. It supports both training (normal-only) and testing
    (normal + anomalous) modes with optional transforms and ground truth masks.
    Process logs (squeegee pressure, temperature) are loaded alongside RGB images.

    Attributes:
        root (Path): Root directory of the dataset.
        split (str): Either 'train' or 'test'.
        transform (Optional[Callable]): Transform for RGB image.
        target_transform (Optional[Callable]): Transform for mask.
        return_mask (bool): If True, returns ground truth mask in test mode.
        _samples (List[Tuple[Path, Optional[Path], np.ndarray]]]): (rgb_path, mask_path, log_array)
    """

    def __init__(
        self,
        root: str = "/home/phd/datasets/ispad",
        split: str = "train",
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        return_mask: bool = False
    ) -> None:
        """
        Initialize the ISP-AD dataset.

        Args:
            root (str): Root path to ISP-AD.
            split (str): 'train' or 'test'.
            transform (Optional[Callable]): Transform for RGB image.
            target_transform (Optional[Callable]): Transform for mask.
            return_mask (bool): If True, returns mask in test split.

        Raises:
            ValueError: If split is not 'train'/'test'.
            FileNotFoundError: If dataset path does not exist.
        """
        if split not in {"train", "test"}:
            raise ValueError("split must be 'train' or 'test'.")

        self.root = Path(root).resolve()
        if not self.root.exists():
            raise FileNotFoundError(f"ISP-AD root not found: {self.root}")

        self.split = split
        self.transform = transform or self._default_transform()
        self.target_transform = target_transform
        self.return_mask = return_mask and split == "test"

        self._samples: List[Tuple[Path, Optional[Path], np.ndarray]] = []
        self._load_samples()

    def _default_transform(self) -> Callable:
        """Default transform: Resize to 256x256, ToTensor, Normalize."""
        return T.Compose([
            T.Resize((256, 256)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def _load_samples(self) -> None:
        """Populate self._samples with (rgb_path, mask_path, log_array) tuples."""
        split_dir = self.root / self.split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Split directory not found: {split_dir}")

        # Load process logs: CSV file named 'process_logs.csv'
        log_file = self.root / f"{self.split}_process_logs.csv"
        if not log_file.exists():
            raise FileNotFoundError(f"Process log file not found: {log_file}")

        # Read logs into a dictionary: {image_name: [pressure, temperature]}
        self._log_dict = {}
        with open(log_file, "r") as f:
            header = f.readline().strip().split(",")
            if header != ["image_name", "squeegee_pressure_MPa", "temperature_C"]:
                raise ValueError(f"Invalid log header: {header}")
            for line in f:
                parts = line.strip().split(",")
                img_name = parts[0]
                pressure = float(parts[1])
                temperature = float(parts[2])
                self._log_dict[img_name] = np.array([pressure, temperature], dtype=np.float32)

        # Iterate over all RGB images in split_dir
        for rgb_path in sorted(split_dir.glob("*.png")):
            img_name = rgb_path.stem

            # Ground truth mask path (only in test)
            mask_path = None
            if self.split == "test":
                mask_path = self.root / "ground_truth" / f"{img_name}_mask.png"
                if not mask_path.exists():
                    mask_path = None

            # Process logs
            if img_name not in self._log_dict:
                raise FileNotFoundError(f"Log entry missing for image: {img_name}")
            log_array = self._log_dict[img_name]

            self._samples.append((rgb_path, mask_path, log_array))

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, idx: int) -> Tuple[Any, ...]:
        """
        Get a sample.

        Returns:
            Tuple of (rgb, log, ...) depending on split and return_mask:
            - Train: (rgb, log)
            - Test without mask: (rgb, log)
            - Test with mask: (rgb, log, mask)
        """
        rgb_path, mask_path, log_array = self._samples[idx]

        # Load RGB
        rgb = Image.open(rgb_path).convert("RGB")
        rgb = self.transform(rgb)

        # Convert log to tensor
        log_tensor = torch.from_numpy(log_array).float()

        if self.split == "train":
            return (rgb, log_tensor)

        # Test split
        if self.return_mask:
            if mask_path is not None:
                mask = Image.open(mask_path).convert("L")
                if self.target_transform:
                    mask = self.target_transform(mask)
                else:
                    mask = T.Compose([
                        T.Resize((256, 256)),
                        T.ToTensor()
                    ])(mask)
                return (rgb, log_tensor, mask)
            else:
                # 'good' test images have no mask → return zero mask
                mask = torch.zeros(1, 256, 256, dtype=torch.float32)
                return (rgb, log_tensor, mask)
        else:
            return (rgb, log_tensor)

    @property
    def num_images(self) -> int:
        return len(self)

    def get_rgb_path(self, idx: int) -> Path:
        return self._samples[idx][0]

    def get_mask_path(self, idx: int) -> Optional[Path]:
        return self._samples[idx][1]

    def get_process_log(self, idx: int) -> np.ndarray:
        return self._samples[idx][2]

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(\n"
            f"  root={self.root},\n"
            f"  split='{self.split}',\n"
            f"  samples={len(self)},\n"
            f"  return_mask={self.return_mask}\n"
            f")"
        )