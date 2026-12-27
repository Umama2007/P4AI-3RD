"""Step 4 & Step 6: PyTorch training loop, early stopping on validation F1,
and full Databricks MLflow logging (metrics, confusion matrices, config, and model).

Viva notes:
- Why AdamW over vanilla Adam or SGD?
  AdamW decouples L2 weight decay from adaptive gradient rescaling, which significantly
  improves generalization when fine-tuning pretrained ResNet weights.
- Why early stopping on validation F1 instead of validation loss or accuracy?
  With ~60% undamaged / ~40% damaged images, F1 directly reflects the precision-recall
  trade-off on the minority 'damaged' class that road maintenance teams care about.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

import mlflow
import mlflow.pytorch
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split

from src.config import DEFAULT_CONFIG_PATH, load_config, resolve_path
from src.databricks_setup import setup_mlflow_experiment
from src.dataset import (
    RoadDamageDataset,
    build_transforms,
    compute_class_weights,
)
from src.models import build_model, count_parameters
from src.sync_outputs import upload_file_to_volume
from src.utils import (
    compute_binary_metrics,
    get_device,
    save_confusion_matrix_artifacts,
    set_seed,
)

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

LOGGED_PIP_REQUIREMENTS = [
    "torch==2.13.0",
    "torchvision==0.28.0",
    "numpy==2.5.1",
    "Pillow==11.3.0",
]


class CachedRoadDamageDataset(RoadDamageDataset):
    """RoadDamageDataset variant that reuses pre-decoded RGB PIL images across Optuna trials."""

    def __init__(
        self,
        csv_path: str | Path,
        transform: Any,
        pil_cache: dict[str, Image.Image],
    ) -> None:
        super().__init__(csv_path=csv_path, transform=transform)
        self.pil_cache = pil_cache

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        raw_key = str(row["image_path"])
        pil_img = self.pil_cache.get(raw_key)
        if pil_img is None:
            img_path = self._resolve_image_path(raw_key)
            with Image.open(img_path) as opened:
                pil_img = opened.convert("RGB")
            self.pil_cache[raw_key] = pil_img
        return self.transform(pil_img), int(row["label"])


def preload_image_cache(splits_dir: str | Path, max_side: int = 256) -> dict[str, Image.Image]:
    """Pre-decode split images once into RAM (capped at `max_side`) to eliminate disk I/O bottlenecks."""
    import pandas as pd

    cache: dict[str, Image.Image] = {}
    splits_path = Path(splits_dir)
    for split_name in ("train.csv", "val.csv", "test.csv"):
        csv_file = splits_path / split_name
        if not csv_file.exists():
            continue
        df = pd.read_csv(csv_file)
        for rel_str in df["image_path"].unique():
            key = str(rel_str)
            if key in cache:
                continue
            full_path = resolve_path(key)
            with Image.open(full_path) as img:
                rgb = img.convert("RGB")
                if max(rgb.size) > max_side:
                    rgb = rgb.resize((max_side, max_side), Image.Resampling.BILINEAR)
                cache[key] = rgb
    return cache


def evaluate_loader(
    model: nn.Module,
    loader: DataLoader[Any],
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, dict[str, float], list[int], list[int]]:
    """Run deterministic evaluation over a DataLoader without tracking gradients."""
    model.eval()
    running_loss = 0.0
    total_samples = 0
    all_true: list[int] = []
    all_pred: list[int] = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)

            batch_sz = labels.size(0)
            running_loss += float(loss.item()) * batch_sz
            total_samples += batch_sz

            preds = torch.argmax(logits, dim=1)
            all_true.extend(labels.cpu().tolist())
            all_pred.extend(preds.cpu().tolist())

    avg_loss = running_loss / max(1, total_samples)
    metrics = compute_binary_metrics(all_true, all_pred)
    return avg_loss, metrics, all_true, all_pred


def _build_loaders_for_params(
    cfg: dict[str, Any],
    image_size: int,
    batch_size: int,
    aug_strength: float,
    pil_cache: dict[str, Image.Image] | None = None,
    train_subsample: int | None = None,
    val_subsample: int | None = None,
    seed: int = 42,
) -> tuple[DataLoader[Any], DataLoader[Any], DataLoader[Any], torch.Tensor]:
    splits_dir = resolve_path(cfg["paths"]["splits_dir"])
    prep_cfg = cfg["preprocessing"]
    mean = tuple(float(x) for x in prep_cfg["imagenet_mean"])
    std = tuple(float(x) for x in prep_cfg["imagenet_std"])
    num_workers = 0 if pil_cache is not None else int(prep_cfg.get("num_workers", 0))

    train_tf = build_transforms(image_size, is_train=True, aug_strength=aug_strength, mean=mean, std=std)  # type: ignore[arg-type]
    eval_tf = build_transforms(image_size, is_train=False, aug_strength=0.0, mean=mean, std=std)  # type: ignore[arg-type]

    train_csv = splits_dir / "train.csv"
    val_csv = splits_dir / "val.csv"
    test_csv = splits_dir / "test.csv"

    if pil_cache is not None:
        base_train_ds: RoadDamageDataset = CachedRoadDamageDataset(train_csv, train_tf, pil_cache)
        base_val_ds: RoadDamageDataset = CachedRoadDamageDataset(val_csv, eval_tf, pil_cache)
    else:
        base_train_ds = RoadDamageDataset(train_csv, train_tf)
        base_val_ds = RoadDamageDataset(val_csv, eval_tf)

    # Always evaluate test.csv directly from original disk JPEGs (single-step resize,
    # matching app/inference.py and avoiding 224->160 double-resize discrepancy).
    test_ds = RoadDamageDataset(test_csv, eval_tf)

    train_ds_final: Any = base_train_ds
    if train_subsample is not None and 0 < train_subsample < len(base_train_ds):
        idx_all = np.arange(len(base_train_ds))
        labels_all = base_train_ds.df["label"].to_numpy()
        sub_idx, _ = train_test_split(
            idx_all, train_size=train_subsample, stratify=labels_all, random_state=seed
        )
        train_ds_final = Subset(base_train_ds, sorted(sub_idx.tolist()))

    val_ds_final: Any = base_val_ds
    if val_subsample is not None and 0 < val_subsample < len(base_val_ds):
        v_idx_all = np.arange(len(base_val_ds))
        v_labels = base_val_ds.df["label"].to_numpy()
        v_sub_idx, _ = train_test_split(
            v_idx_all, train_size=val_subsample, stratify=v_labels, random_state=seed
        )
        val_ds_final = Subset(base_val_ds, sorted(v_sub_idx.tolist()))

    class_weights = compute_class_weights(train_csv)
    train_loader = DataLoader(train_ds_final, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds_final, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader, class_weights


def train_and_evaluate(
    params: dict[str, Any],
    cfg: dict[str, Any] | None = None,
    use_active_mlflow_run: bool = False,
    experiment_key: str | None = None,
    run_name: str | None = None,
    tags: dict[str, str] | None = None,
    log_model_to_mlflow: bool = True,
    evaluate_on_test: bool = False,
    save_local_checkpoint: Path | None = None,
    pil_cache: dict[str, Image.Image] | None = None,
) -> dict[str, Any]:
    """Train a model with early stopping on validation F1 and log everything to MLflow.

    Args:
        params: Hyperparameter dictionary (`model_name`, `lr`, `batch_size`, `image_size`,
            `aug_strength`, `epochs`, `early_stopping_patience`, etc.).
        cfg: Optional loaded config dict.
        use_active_mlflow_run: If True, logs into the caller's active (e.g. nested Optuna) run.
        experiment_key: Databricks experiment key when opening a new run.
        run_name: Display name for the MLflow run.
        tags: Additional MLflow run tags.
        log_model_to_mlflow: Whether to call `mlflow.pytorch.log_model` at the end of training.
        evaluate_on_test: If True, evaluates the best-val-F1 checkpoint once on `test_loader`.
        save_local_checkpoint: Optional path to save best state_dict + metadata `.pt`.
        pil_cache: Optional in-memory PIL image cache for fast multi-trial tuning.

    Returns:
        Dictionary containing `run_id`, `model_uri`, validation/test metrics, and timing.
    """
    cfg = cfg or load_config()
    train_cfg = cfg["training"]
    prep_cfg = cfg["preprocessing"]

    seed = int(params.get("seed", cfg["project"]["seed"]))
    set_seed(seed)
    device = get_device()

    model_name = str(params.get("model_name", "resnet18"))
    lr = float(params.get("lr", train_cfg["default_lr"]))
    batch_size = int(params.get("batch_size", train_cfg["default_batch_size"]))
    image_size = int(params.get("image_size", prep_cfg["default_image_size"]))
    aug_strength = float(params.get("aug_strength", prep_cfg["default_aug_strength"]))
    epochs = int(params.get("epochs", train_cfg["baseline_epochs"]))
    weight_decay = float(params.get("weight_decay", train_cfg["weight_decay"]))
    scheduler_name = str(params.get("scheduler", train_cfg["scheduler"])).lower()
    patience = int(params.get("early_stopping_patience", train_cfg["early_stopping_patience"]))
    use_class_weights = bool(params.get("use_class_weights", train_cfg["use_class_weights"]))
    pretrained = bool(params.get("pretrained", True))

    if epochs <= 0:
        raise ValueError(f"epochs must be positive, got {epochs}.")
    if lr <= 0:
        raise ValueError(f"lr must be positive, got {lr}.")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}.")
    if image_size <= 0:
        raise ValueError(f"image_size must be positive, got {image_size}.")
    if not 0.0 <= aug_strength <= 1.0:
        raise ValueError(f"aug_strength must be in [0.0, 1.0], got {aug_strength}.")
    if patience <= 0:
        raise ValueError(f"early_stopping_patience must be positive, got {patience}.")

    train_loader, val_loader, test_loader, class_weights = _build_loaders_for_params(
        cfg=cfg,
        image_size=image_size,
        batch_size=batch_size,
        aug_strength=aug_strength,
        pil_cache=pil_cache,
        train_subsample=params.get("train_subsample"),
        val_subsample=params.get("val_subsample"),
        seed=int(cfg["project"]["seed"]),
    )

    model = build_model(
        model_name=model_name,
        cfg=cfg,
        pretrained=pretrained,
        freeze_early_layers=params.get("freeze_early_layers"),
        freeze_all_backbone=params.get("freeze_all_backbone"),
        dropout=params.get("dropout"),
    ).to(device)
    param_counts = count_parameters(model)

    loss_weight = class_weights.to(device) if use_class_weights else None
    criterion = nn.CrossEntropyLoss(weight=loss_weight)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)

    if scheduler_name == "cosine":
        scheduler: torch.optim.lr_scheduler.LRScheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, epochs)
        )
    elif scheduler_name == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=max(1, epochs // 2), gamma=0.5
        )
    else:
        raise ValueError(f"Unsupported scheduler '{scheduler_name}'. Use 'cosine' or 'step'.")

    if not use_active_mlflow_run:
        target_exp = experiment_key or (
            "baseline_scratch" if model_name.lower() == "small_cnn" else "resnet18"
        )
        setup_mlflow_experiment(target_exp, cfg=cfg)

    def _execute_inside_run() -> dict[str, Any]:
        active = mlflow.active_run()
        assert active is not None
        run_id = active.info.run_id

        logged_params = {
            "model_name": model_name,
            "pretrained": pretrained if model_name == "resnet18" else False,
            "lr": lr,
            "batch_size": batch_size,
            "image_size": image_size,
            "aug_strength": round(aug_strength, 4),
            "epochs_max": epochs,
            "weight_decay": weight_decay,
            "scheduler": scheduler_name,
            "early_stopping_patience": patience,
            "use_class_weights": use_class_weights,
            "device": str(device),
            "seed": seed,
            "total_params": param_counts["total_params"],
            "trainable_params": param_counts["trainable_params"],
        }
        if model_name == "resnet18":
            logged_params["freeze_early_layers"] = params.get(
                "freeze_early_layers", cfg["models"]["resnet18"]["freeze_early_layers"]
            )
        mlflow.log_params(logged_params)
        if tags:
            mlflow.set_tags(tags)
        if DEFAULT_CONFIG_PATH.exists():
            mlflow.log_artifact(str(DEFAULT_CONFIG_PATH), artifact_path="config")

        best_val_f1 = -1.0
        best_epoch = 0
        best_state = copy.deepcopy(model.state_dict())
        best_val_metrics: dict[str, float] = {}
        best_val_true: list[int] = []
        best_val_pred: list[int] = []
        epochs_without_improvement = 0
        start_time = time.perf_counter()

        for epoch in range(1, epochs + 1):
            ep_t0 = time.perf_counter()
            model.train()
            running_loss = 0.0
            seen = 0
            train_true: list[int] = []
            train_pred: list[int] = []

            for images, labels in train_loader:
                images = images.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()
                logits = model(images)
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()

                bsz = labels.size(0)
                running_loss += float(loss.item()) * bsz
                seen += bsz
                train_true.extend(labels.cpu().tolist())
                train_pred.extend(torch.argmax(logits, dim=1).cpu().tolist())

            scheduler.step()
            train_loss = running_loss / max(1, seen)
            train_metrics = compute_binary_metrics(train_true, train_pred)

            val_loss, val_metrics, val_true, val_pred = evaluate_loader(
                model, val_loader, criterion, device
            )
            ep_secs = time.perf_counter() - ep_t0

            mlflow.log_metrics(
                {
                    "train_loss": train_loss,
                    "train_accuracy": train_metrics["accuracy"],
                    "train_f1": train_metrics["f1"],
                    "val_loss": val_loss,
                    "val_accuracy": val_metrics["accuracy"],
                    "val_precision": val_metrics["precision"],
                    "val_recall": val_metrics["recall"],
                    "val_f1": val_metrics["f1"],
                    "learning_rate": float(optimizer.param_groups[0]["lr"]),
                },
                step=epoch,
            )

            print(
                f"  Epoch {epoch}/{epochs} ({ep_secs:.1f}s) | "
                f"train_loss={train_loss:.4f} train_f1={train_metrics['f1']:.4f} | "
                f"val_loss={val_loss:.4f} val_acc={val_metrics['accuracy']:.4f} "
                f"val_f1={val_metrics['f1']:.4f}",
                flush=True,
            )

            if val_metrics["f1"] > best_val_f1 + 1e-6:
                best_val_f1 = val_metrics["f1"]
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_val_metrics = dict(val_metrics)
                best_val_true = list(val_true)
                best_val_pred = list(val_pred)
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= patience:
                    print(
                        f"  Early stopping triggered at epoch {epoch} "
                        f"(best val_f1={best_val_f1:.4f} at epoch {best_epoch}).",
                        flush=True,
                    )
                    break

        total_seconds = time.perf_counter() - start_time
        model.load_state_dict(best_state)
        model.eval()

        final_summary_metrics = {
            "final_val_accuracy": best_val_metrics["accuracy"],
            "final_val_precision": best_val_metrics["precision"],
            "final_val_recall": best_val_metrics["recall"],
            "final_val_f1": best_val_metrics["f1"],
            "best_val_f1": best_val_f1,
            "best_epoch": float(best_epoch),
            "training_seconds": round(total_seconds, 2),
        }
        mlflow.log_metrics(final_summary_metrics)

        with tempfile.TemporaryDirectory() as tmp_art_dir:
            val_png, val_json = save_confusion_matrix_artifacts(
                best_val_true, best_val_pred, tmp_art_dir, prefix="val"
            )
            mlflow.log_artifact(str(val_png))
            mlflow.log_artifact(str(val_json))

            test_metrics: dict[str, float] | None = None
            test_cm_payload: dict[str, Any] | None = None
            if evaluate_on_test:
                test_loss, test_m, test_true, test_pred = evaluate_loader(
                    model, test_loader, criterion, device
                )
                test_metrics = {"test_loss": test_loss, **{f"test_{k}": v for k, v in test_m.items()}}
                mlflow.log_metrics(test_metrics)
                t_png, t_json = save_confusion_matrix_artifacts(
                    test_true, test_pred, tmp_art_dir, prefix="test"
                )
                mlflow.log_artifact(str(t_png))
                mlflow.log_artifact(str(t_json))
                test_cm_payload = json.loads(t_json.read_text(encoding="utf-8"))

        model_uri: str | None = None
        if log_model_to_mlflow:
            model_cpu = copy.deepcopy(model).cpu().eval()
            model_info = mlflow.pytorch.log_model(
                pytorch_model=model_cpu,
                name="model",
                pip_requirements=LOGGED_PIP_REQUIREMENTS,
            )
            model_uri = model_info.model_uri

        if save_local_checkpoint is not None:
            save_local_checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_name": model_name,
                    "image_size": image_size,
                    "state_dict": best_state,
                    "val_metrics": best_val_metrics,
                    "test_metrics": test_metrics,
                    "params": logged_params,
                    "run_id": run_id,
                    "model_uri": model_uri,
                },
                save_local_checkpoint,
            )

        return {
            "run_id": run_id,
            "model_uri": model_uri,
            "model_name": model_name,
            "image_size": image_size,
            "params": logged_params,
            "best_epoch": best_epoch,
            "val_metrics": best_val_metrics,
            "test_metrics": test_metrics,
            "test_confusion_matrix": test_cm_payload,
            "training_seconds": round(total_seconds, 2),
        }

    if use_active_mlflow_run:
        return _execute_inside_run()

    with mlflow.start_run(run_name=run_name or f"{model_name}-sz{image_size}-bs{batch_size}"):
        return _execute_inside_run()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SmallCNN or ResNet18 road damage classifier.")
    parser.add_argument("--model", choices=["small_cnn", "resnet18"], default="resnet18")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--aug-strength", type=float, default=None)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--evaluate-test", action="store_true")
    parser.add_argument("--save-best", action="store_true", help="Save weights as final best_model.pt and upload to Volume.")
    args = parser.parse_args()

    cfg = load_config()
    params: dict[str, Any] = {"model_name": args.model}
    if args.epochs is not None:
        if args.epochs <= 0:
            parser.error("--epochs must be a positive integer.")
        params["epochs"] = args.epochs
    if args.lr is not None:
        if args.lr <= 0:
            parser.error("--lr must be positive.")
        params["lr"] = args.lr
    if args.batch_size is not None:
        if args.batch_size <= 0:
            parser.error("--batch-size must be a positive integer.")
        params["batch_size"] = args.batch_size
    if args.image_size is not None:
        if args.image_size <= 0:
            parser.error("--image-size must be a positive integer.")
        params["image_size"] = args.image_size
    if args.aug_strength is not None:
        if not 0.0 <= args.aug_strength <= 1.0:
            parser.error("--aug-strength must be between 0.0 and 1.0.")
        params["aug_strength"] = args.aug_strength

    ckpt_path = (
        resolve_path(cfg["paths"]["final_model_dir"]) / "best_model.pt"
        if args.save_best
        else None
    )
    result = train_and_evaluate(
        params=params,
        cfg=cfg,
        run_name=args.run_name,
        log_model_to_mlflow=True,
        evaluate_on_test=args.evaluate_test,
        save_local_checkpoint=ckpt_path,
    )
    print(f"\nCompleted run_id={result['run_id']} | val_metrics={result['val_metrics']}")
    if result["test_metrics"]:
        print(f"Test metrics: {result['test_metrics']}")

    if args.save_best and ckpt_path is not None:
        models_sub = cfg["databricks"]["volume_subdirs"]["models"]
        upload_file_to_volume(ckpt_path, f"{models_sub}/best_model.pt", cfg=cfg)
        info_path = resolve_path(cfg["paths"]["metrics_dir"]) / "final_run_info.json"
        info_path.parent.mkdir(parents=True, exist_ok=True)
        info_payload = {
            "run_id": result["run_id"],
            "model_uri": result["model_uri"],
            "artifact_subpath": "model",
            "model_name": result["model_name"],
            "image_size": result["image_size"],
            "val_metrics": result["val_metrics"],
            "test_metrics": result["test_metrics"],
        }
        info_path.write_text(json.dumps(info_payload, indent=2), encoding="utf-8")
        upload_file_to_volume(info_path, f"{models_sub}/final_run_info.json", cfg=cfg)


if __name__ == "__main__":
    main()

