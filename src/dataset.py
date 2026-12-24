"""Step 2: PyTorch Dataset, configurable transforms, and DataLoader factory.

Viva notes:
- Why ImageNet normalization for both ResNet18 and SmallCNN?
  ResNet18 (`IMAGENET1K_V1`) expects inputs standardized by ImageNet channel statistics
  `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`. Applying the same zero-mean,
  unit-scale normalization to SmallCNN ensures a fair apples-to-apples comparison and
  stabilizes BatchNorm/gradient magnitudes from epoch 1.
- Why horizontal flip (`RandomHorizontalFlip`) but NOT vertical flip?
  Dashboard and smartphone road photos have fixed gravity/perspective (horizon at top,
  asphalt in foreground). Left-right reflection preserves road geometry, whereas upside-down
  road surfaces do not occur at inference time.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.config import load_config, resolve_path

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transforms(
    image_size: int = 160,
    is_train: bool = False,
    aug_strength: float = 0.5,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> transforms.Compose:
    """Construct train or evaluation/inference image transforms.

    Args:
        image_size: Target square resolution (e.g., 128 or 160 from Optuna).
        is_train: If True, apply stochastic data augmentation scaled by `aug_strength`.
        aug_strength: Multiplier in `[0.0, 1.0]` controlling crop scale, flip prob, and color jitter.
        mean: Per-channel RGB normalization mean.
        std: Per-channel RGB normalization standard deviation.
    """
    strength = float(max(0.0, min(1.0, aug_strength)))

    if not is_train or strength == 0.0:
        return transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )

    min_crop_scale = max(0.55, 1.0 - 0.35 * strength)
    flip_prob = 0.5 * strength
    jitter = transforms.ColorJitter(
        brightness=0.30 * strength,
        contrast=0.30 * strength,
        saturation=0.25 * strength,
        hue=0.05 * strength,
    )

    return transforms.Compose(
        [
            transforms.RandomResizedCrop(
                size=(image_size, image_size),
                scale=(min_crop_scale, 1.0),
                ratio=(0.85, 1.15),
            ),
            transforms.RandomHorizontalFlip(p=flip_prob),
            jitter,
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


class RoadDamageDataset(Dataset[tuple[torch.Tensor, int]]):
    """PyTorch Dataset reading `(image_path, label)` rows from a split CSV."""

    def __init__(
        self,
        csv_path: str | Path,
        transform: transforms.Compose | None = None,
        root_dir: str | Path | None = None,
    ) -> None:
        self.csv_path = Path(csv_path)
        if not self.csv_path.exists():
            raise FileNotFoundError(f"Split CSV not found: {self.csv_path}")

        self.df = pd.read_csv(self.csv_path)
        if "image_path" not in self.df.columns or "label" not in self.df.columns:
            raise ValueError(
                f"Split CSV {self.csv_path} must contain 'image_path' and 'label' columns."
            )

        self.transform = transform or build_transforms(image_size=160, is_train=False)
        self.root_dir = Path(root_dir) if root_dir is not None else None

    def __len__(self) -> int:
        return len(self.df)

    def _resolve_image_path(self, raw_path: str) -> Path:
        candidate = Path(raw_path)
        if candidate.is_absolute():
            return candidate
        if self.root_dir is not None:
            return self.root_dir / candidate
        return resolve_path(candidate)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        img_path = self._resolve_image_path(str(row["image_path"]))
        with Image.open(img_path) as img:
            rgb_img = img.convert("RGB")
            tensor = self.transform(rgb_img)
        label = int(row["label"])
        return tensor, label


def compute_class_weights(csv_path: str | Path) -> torch.Tensor:
    """Compute balanced inverse-frequency class weights `[w_0, w_1]` from `train.csv`.

    Formula: `w_c = N / (2 * N_c)` so weights average to ~1.0 while up-weighting
    the minority `'damaged'` (`1`) class (~40% of RDD2022) relative to `'undamaged'` (`0`).
    """
    df = pd.read_csv(csv_path)
    counts = np.bincount(df["label"].astype(int).to_numpy(), minlength=2)
    total = counts.sum()
    weights = np.where(counts > 0, total / (2.0 * np.maximum(counts, 1)), 1.0)
    return torch.tensor(weights, dtype=torch.float32)


def create_dataloaders(
    cfg: dict[str, Any] | None = None,
    image_size: int | None = None,
    batch_size: int | None = None,
    aug_strength: float | None = None,
    splits_dir: str | Path | None = None,
) -> tuple[DataLoader[Any], DataLoader[Any], DataLoader[Any], torch.Tensor]:
    """Create `(train_loader, val_loader, test_loader, class_weights)` from split CSVs."""
    cfg = cfg or load_config()
    prep_cfg = cfg["preprocessing"]
    train_cfg = cfg["training"]

    resolved_splits = Path(splits_dir) if splits_dir else resolve_path(cfg["paths"]["splits_dir"])
    img_sz = int(image_size or prep_cfg["default_image_size"])
    bsz = int(batch_size or train_cfg["default_batch_size"])
    strength = float(prep_cfg["default_aug_strength"] if aug_strength is None else aug_strength)
    mean = tuple(float(x) for x in prep_cfg["imagenet_mean"])
    std = tuple(float(x) for x in prep_cfg["imagenet_std"])
    num_workers = int(prep_cfg.get("num_workers", 0))

    train_tf = build_transforms(img_sz, is_train=True, aug_strength=strength, mean=mean, std=std)  # type: ignore[arg-type]
    eval_tf = build_transforms(img_sz, is_train=False, aug_strength=0.0, mean=mean, std=std)  # type: ignore[arg-type]

    train_csv = resolved_splits / "train.csv"
    val_csv = resolved_splits / "val.csv"
    test_csv = resolved_splits / "test.csv"

    train_ds = RoadDamageDataset(train_csv, transform=train_tf)
    val_ds = RoadDamageDataset(val_csv, transform=eval_tf)
    test_ds = RoadDamageDataset(test_csv, transform=eval_tf)

    class_weights = compute_class_weights(train_csv)

    train_loader = DataLoader(
        train_ds,
        batch_size=bsz,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=bsz,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=bsz,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader, test_loader, class_weights
