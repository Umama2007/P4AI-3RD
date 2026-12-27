"""Step 8: Inference engine loading final weights once from `./outputs/` and predicting
binary road damage (`"damaged"` vs `"undamaged"`) with softmax confidence.

Viva note:
- Training-serving parity: `RoadDamagePredictor` calls the exact same
  `build_transforms(image_size=..., is_train=False)` pipeline used during validation
  and test-set evaluation, preventing preprocessing skew in production.
"""

from __future__ import annotations

import io
import json
import logging
import math
import os
from typing import Any

import mlflow.pytorch
import torch
import torch.nn as nn
from PIL import Image, UnidentifiedImageError

from src.config import load_config, resolve_path
from src.dataset import build_transforms
from src.models import build_model

logger = logging.getLogger(__name__)
INDEX_TO_LABEL = {0: "undamaged", 1: "damaged"}
PROTOTYPE_DISCLAIMER = "This is a research prototype and is not a certified road inspection."


class RoadDamagePredictor:
    """Thread-safe CPU/GPU inference wrapper around the trained PyTorch classifier."""

    def __init__(
        self,
        model: nn.Module,
        image_size: int = 160,
        device: torch.device | None = None,
        disclaimer: str = PROTOTYPE_DISCLAIMER,
        model_source: str = "local",
    ) -> None:
        if int(image_size) <= 0:
            raise ValueError(f"image_size must be positive, got {image_size}.")
        self.device = device or torch.device("cpu")
        self.model = model.to(self.device).eval()
        self.image_size = int(image_size)
        self.disclaimer = disclaimer
        self.model_source = model_source
        self.transform = build_transforms(image_size=self.image_size, is_train=False)

    @classmethod
    def from_outputs(cls, cfg: dict[str, Any] | None = None) -> "RoadDamagePredictor":
        """Load final model weights once from `./outputs/` (downloading from Databricks if needed)."""
        cfg = cfg or load_config()
        final_model_dir = resolve_path(cfg["paths"]["final_model_dir"])
        metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
        disclaimer = cfg.get("app", {}).get("disclaimer", PROTOTYPE_DISCLAIMER)
        default_img_size = int(cfg["preprocessing"]["default_image_size"])

        ckpt_file = final_model_dir / "best_model.pt"
        mlflow_root_marker = final_model_dir / "MLmodel"
        mlflow_sub_marker = final_model_dir / "model" / "MLmodel"

        # If ./outputs/ is empty (e.g., fresh container boot on Hugging Face Spaces) and
        # Databricks credentials are configured, pull the final artifacts automatically.
        if (
            not ckpt_file.exists()
            and not mlflow_root_marker.exists()
            and not mlflow_sub_marker.exists()
            and os.getenv("DATABRICKS_HOST")
            and os.getenv("DATABRICKS_TOKEN")
            and os.getenv("DATABRICKS_USER")
        ):
            from src.sync_outputs import download_final_artifacts

            download_final_artifacts(cfg=cfg)

        image_size = default_img_size
        info_file = metrics_dir / "final_run_info.json"
        if info_file.exists():
            info_data = json.loads(info_file.read_text(encoding="utf-8"))
            image_size = int(info_data.get("image_size", default_img_size))

        device = torch.device("cpu")

        if mlflow_sub_marker.exists():
            model = mlflow.pytorch.load_model(str(final_model_dir / "model"), map_location=device)
            return cls(model=model, image_size=image_size, device=device, disclaimer=disclaimer, model_source="mlflow_artifact")

        if mlflow_root_marker.exists():
            model = mlflow.pytorch.load_model(str(final_model_dir), map_location=device)
            return cls(model=model, image_size=image_size, device=device, disclaimer=disclaimer, model_source="mlflow_artifact")

        if ckpt_file.exists():
            payload = torch.load(ckpt_file, map_location=device, weights_only=False)
            model_name = str(payload.get("model_name", "resnet18"))
            image_size = int(payload.get("image_size", image_size))
            model = build_model(model_name=model_name, cfg=cfg, pretrained=False)
            model.load_state_dict(payload["state_dict"])
            return cls(model=model, image_size=image_size, device=device, disclaimer=disclaimer, model_source="best_model.pt")

        raise FileNotFoundError(
            f"No model artifacts found in '{final_model_dir}'. "
            "Run `python -m src.sync_outputs --action download` first to pull the final model from Databricks."
        )

    def predict_pil(self, image: Image.Image) -> dict[str, Any]:
        """Predict label and softmax confidence for a single PIL Image."""
        rgb = image.convert("RGB")
        tensor = self.transform(rgb).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1).squeeze(0).cpu()

        prob_undamaged = float(probs[0].item())
        prob_damaged = float(probs[1].item())
        if not (math.isfinite(prob_undamaged) and math.isfinite(prob_damaged)):
            raise RuntimeError("Model produced non-finite probability values.")
        pred_idx = int(torch.argmax(probs).item())
        label = INDEX_TO_LABEL[pred_idx]
        confidence = float(probs[pred_idx].item())

        return {
            "label": label,
            "confidence": round(confidence, 6),
            "probabilities": {
                "undamaged": round(prob_undamaged, 6),
                "damaged": round(prob_damaged, 6),
            },
            "image_size": self.image_size,
            "disclaimer": self.disclaimer,
        }

    def predict_bytes(self, raw_bytes: bytes) -> dict[str, Any]:
        """Decode raw image bytes safely and run binary road damage prediction."""
        if not raw_bytes:
            raise ValueError("Uploaded image file is empty.")
        try:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                img.load()
                return self.predict_pil(img)
        except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as exc:
            logger.warning("Rejected invalid uploaded image: %s", exc)
            raise ValueError("Uploaded file is not a valid JPEG or PNG image.") from exc

