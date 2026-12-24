"""Step 3: Model architectures — `SmallCNN` (from scratch) vs. `ResNet18` (transfer learning).

Viva notes:
- Why compare `SmallCNN` from scratch against fine-tuned `ResNet18`?
  With 1,400 training photos across diverse lighting, shadows, and asphalt textures,
  a CNN trained from random Kaiming weights must learn low-level edge detectors and
  high-level crack/pothole patterns simultaneously. `ResNet18` (`IMAGENET1K_V1`) transfers
  rich visual filters pretrained on 1.28M ImageNet images, isolating the benefit of
  transfer learning under identical splits, losses, and evaluation metrics.
- Why Global Average Pooling (`AdaptiveAvgPool2d(1)`) in `SmallCNN`?
  It collapses spatial feature maps `(C, H', W') -> (C, 1, 1)` regardless of whether Optuna
  feeds `128x128` or `160x160` images, while drastically reducing parameter count and
  overfitting compared to flattening into dense layers.
"""

from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18

from src.config import load_config


class SmallCNN(nn.Module):
    """Compact 4-block CNN trained from scratch, returning 2-class logits."""

    def __init__(
        self,
        channels: Sequence[int] = (32, 64, 128, 128),
        num_classes: int = 2,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        if len(channels) < 3 or len(channels) > 4:
            raise ValueError("SmallCNN expects 3 to 4 convolutional blocks.")

        blocks: list[nn.Module] = []
        in_ch = 3
        for out_ch in channels:
            blocks.append(
                nn.Sequential(
                    nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(out_ch),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(kernel_size=2, stride=2),
                )
            )
            in_ch = out_ch

        self.features = nn.Sequential(*blocks)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(in_ch, num_classes)

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.01)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.global_pool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        return self.classifier(x)


def build_resnet18(
    num_classes: int = 2,
    pretrained: bool = True,
    freeze_early_layers: bool = True,
    freeze_all_backbone: bool = False,
    dropout: float = 0.2,
) -> nn.Module:
    """Build ResNet18 (`IMAGENET1K_V1`) with a 2-class head and configurable layer freezing."""
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet18(weights=weights)

    if freeze_all_backbone:
        for param in model.parameters():
            param.requires_grad = False
    elif freeze_early_layers:
        # Freeze early general-purpose edge/color filters (conv1, bn1, layer1, layer2);
        # fine-tune higher-level semantic blocks (layer3, layer4) and the new 2-class head.
        for layer_name in ("conv1", "bn1", "layer1", "layer2"):
            submodule = getattr(model, layer_name)
            for param in submodule.parameters():
                param.requires_grad = False

    in_features = model.fc.in_features
    model.fc = nn.Sequential(  # type: ignore[assignment]
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


def build_model(
    model_name: str,
    cfg: dict[str, Any] | None = None,
    pretrained: bool = True,
    freeze_early_layers: bool | None = None,
    freeze_all_backbone: bool | None = None,
    dropout: float | None = None,
) -> nn.Module:
    """Factory returning `'resnet18'` or `'small_cnn'` configured from `default.yaml`."""
    cfg = cfg or load_config()
    models_cfg = cfg["models"]
    num_classes = int(models_cfg.get("num_classes", 2))
    key = model_name.strip().lower()

    if key == "resnet18":
        r_cfg = models_cfg["resnet18"]
        return build_resnet18(
            num_classes=num_classes,
            pretrained=pretrained,
            freeze_early_layers=(
                bool(r_cfg.get("freeze_early_layers", True))
                if freeze_early_layers is None
                else freeze_early_layers
            ),
            freeze_all_backbone=(
                bool(r_cfg.get("freeze_all_backbone", False))
                if freeze_all_backbone is None
                else freeze_all_backbone
            ),
            dropout=float(r_cfg.get("dropout", 0.2) if dropout is None else dropout),
        )

    if key in {"small_cnn", "smallcnn", "scratch"}:
        s_cfg = models_cfg["small_cnn"]
        return SmallCNN(
            channels=list(s_cfg.get("channels", [32, 64, 128, 128])),
            num_classes=num_classes,
            dropout=float(s_cfg.get("dropout", 0.3) if dropout is None else dropout),
        )

    raise ValueError(f"Unknown model_name '{model_name}'. Expected 'resnet18' or 'small_cnn'.")


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Return total and trainable parameter counts for logging and viva comparison."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_params": total, "trainable_params": trainable}
