"""Step 7: Final training & single-pass test-set evaluation across all three baselines:
1. `SmallCNN` trained from scratch
2. `ResNet18` (`IMAGENET1K_V1`) with default hyperparameters
3. `ResNet18` (`IMAGENET1K_V1`) retrained with best Optuna hyperparameters

Loads the logged final MLflow model via `mlflow.pytorch.load_model`, evaluates once on
the held-out test set, exports CSV + Markdown comparison tables, registers/records the
final run ID, uploads outputs to the Databricks Volume, and downloads `./outputs/`
artifacts via `mlflow.artifacts.download_artifacts`.
"""

from __future__ import annotations

import argparse
import json
from typing import Any

import mlflow
import mlflow.pytorch
import pandas as pd
import torch.nn as nn

from src.config import load_config, resolve_path
from src.dataset import create_dataloaders
from src.sync_outputs import (
    download_file_from_volume,
    download_final_artifacts,
    upload_file_to_volume,
    volume_file_exists,
)
from src.train import evaluate_loader, preload_image_cache, train_and_evaluate
from src.utils import get_device, save_confusion_matrix_artifacts, set_seed


def _load_best_optuna_params(cfg: dict[str, Any]) -> dict[str, Any]:
    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
    local_best = metrics_dir / "best_optuna_params.json"
    remote_best = f"{cfg['databricks']['volume_subdirs']['optuna']}/best_params.json"

    if local_best.exists():
        return json.loads(local_best.read_text(encoding="utf-8"))
    if volume_file_exists(remote_best, cfg=cfg):
        download_file_from_volume(remote_best, local_best, cfg=cfg)
        return json.loads(local_best.read_text(encoding="utf-8"))
    raise FileNotFoundError(
        "Best Optuna parameters not found locally or on Databricks Volume. Run `python -m src.tune` first."
    )


def _format_markdown_table(df: pd.DataFrame) -> str:
    headers = list(df.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in df.itertuples(index=False):
        cells = []
        for val in row:
            if isinstance(val, float):
                cells.append(f"{val:.4f}")
            else:
                cells.append(str(val))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def evaluate_logged_mlflow_model_on_test(
    model_uri: str,
    image_size: int,
    batch_size: int,
    cfg: dict[str, Any],
) -> tuple[dict[str, float], dict[str, Any]]:
    """Reload the MLflow-logged PyTorch model from Databricks and evaluate once on `test.csv`."""
    mlflow.set_tracking_uri(cfg["databricks"].get("tracking_uri", "databricks"))
    device = get_device()
    loaded_model = mlflow.pytorch.load_model(model_uri, map_location=device)
    loaded_model.to(device)
    loaded_model.eval()

    _, _, test_loader, _ = create_dataloaders(
        cfg=cfg,
        image_size=image_size,
        batch_size=batch_size,
        aug_strength=0.0,
    )
    criterion = nn.CrossEntropyLoss()
    test_loss, metrics, y_true, y_pred = evaluate_loader(
        loaded_model, test_loader, criterion, device
    )

    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
    png_path, json_path = save_confusion_matrix_artifacts(
        y_true, y_pred, metrics_dir, prefix="final_test"
    )
    cm_payload = json.loads(json_path.read_text(encoding="utf-8"))
    metrics_with_loss = {"loss": round(test_loss, 4), **metrics}

    print("\n" + "=" * 72)
    print(f"HELD-OUT TEST SET EVALUATION (Loaded from MLflow: {model_uri})")
    print("=" * 72)
    print(f"  Accuracy : {metrics['accuracy']:.4f}")
    print(f"  F1 Score : {metrics['f1']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall   : {metrics['recall']:.4f}")
    print(f"  Confusion Matrix (rows=true [undamaged, damaged], cols=pred):")
    print(f"    [[TN={cm_payload['tn']}, FP={cm_payload['fp']}],")
    print(f"     [FN={cm_payload['fn']}, TP={cm_payload['tp']}]]")
    print(f"  Saved artifacts: {png_path.name}, {json_path.name}")
    print("=" * 72 + "\n", flush=True)
    return metrics_with_loss, cm_payload


def run_full_comparison_and_evaluation(
    force: bool = False,
    final_epochs_override: int | None = None,
    baseline_epochs_override: int | None = None,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train SmallCNN, ResNet18 (default), and ResNet18 (Optuna best) on 100% train split,
    verify logged MLflow model on held-out test set, and export comparison tables.
    """
    cfg = cfg or load_config()
    seed = int(cfg["project"]["seed"])
    set_seed(seed)

    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
    final_model_dir = resolve_path(cfg["paths"]["final_model_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)
    final_model_dir.mkdir(parents=True, exist_ok=True)

    models_sub = cfg["databricks"]["volume_subdirs"]["models"]
    metrics_sub = cfg["databricks"]["volume_subdirs"]["metrics"]

    if (
        not force
        and volume_file_exists(f"{metrics_sub}/model_comparison.csv", cfg=cfg)
        and volume_file_exists(f"{models_sub}/final_run_info.json", cfg=cfg)
    ):
        print("Comparison table and final model already exist on Databricks Volume. Running test verification only.")
        download_file_from_volume(
            f"{models_sub}/final_run_info.json", metrics_dir / "final_run_info.json", cfg=cfg
        )
        download_file_from_volume(
            f"{metrics_sub}/model_comparison.csv", metrics_dir / "model_comparison.csv", cfg=cfg
        )
        download_file_from_volume(
            f"{metrics_sub}/model_comparison.md", metrics_dir / "model_comparison.md", cfg=cfg
        )
        info = json.loads((metrics_dir / "final_run_info.json").read_text(encoding="utf-8"))
        uri = info.get("model_uri") or f"runs:/{info['run_id']}/model"
        test_m, test_cm = evaluate_logged_mlflow_model_on_test(
            model_uri=uri,
            image_size=int(info["image_size"]),
            batch_size=int(cfg["training"]["default_batch_size"]),
            cfg=cfg,
        )
        download_final_artifacts(run_id=info["run_id"], cfg=cfg)
        return {"final_run_info": info, "test_metrics": test_m, "test_confusion_matrix": test_cm}

    optuna_summary = _load_best_optuna_params(cfg)
    best_params = optuna_summary["best_params"]

    baseline_epochs = int(baseline_epochs_override or cfg["training"]["baseline_epochs"])
    final_epochs = int(final_epochs_override or cfg["training"]["final_epochs"])

    print("Pre-decoding full split images into RAM for baseline & final training...", flush=True)
    pil_cache = preload_image_cache(resolve_path(cfg["paths"]["splits_dir"]), max_side=224)

    # 1. SmallCNN from scratch (training/validation ONLY — test set untouched)
    print("\n[1/3] Training SmallCNN from scratch on 100% training split...", flush=True)
    small_res = train_and_evaluate(
        params={
            "model_name": "small_cnn",
            "lr": 1e-3,
            "batch_size": int(cfg["training"]["default_batch_size"]),
            "image_size": int(cfg["preprocessing"]["default_image_size"]),
            "aug_strength": float(cfg["preprocessing"]["default_aug_strength"]),
            "epochs": baseline_epochs,
            "seed": seed,
        },
        cfg=cfg,
        experiment_key="baseline_scratch",
        run_name="small-cnn-scratch-baseline",
        tags={"stage": "baseline_comparison", "transfer_learning": "false"},
        log_model_to_mlflow=True,
        evaluate_on_test=False,
        pil_cache=pil_cache,
    )

    # 2. ResNet18 pretrained with default hyperparameters (training/validation ONLY)
    print("\n[2/3] Training ResNet18 (IMAGENET1K_V1, default hyperparameters) on 100% training split...", flush=True)
    resnet_default_res = train_and_evaluate(
        params={
            "model_name": "resnet18",
            "lr": float(cfg["training"]["default_lr"]),
            "batch_size": int(cfg["training"]["default_batch_size"]),
            "image_size": int(cfg["preprocessing"]["default_image_size"]),
            "aug_strength": float(cfg["preprocessing"]["default_aug_strength"]),
            "epochs": max(6, baseline_epochs - 2),
            "seed": seed,
        },
        cfg=cfg,
        experiment_key="resnet18",
        run_name="resnet18-pretrained-default",
        tags={"stage": "baseline_comparison", "transfer_learning": "true", "tuned": "false"},
        log_model_to_mlflow=True,
        evaluate_on_test=False,
        pil_cache=pil_cache,
    )

    # 3. ResNet18 pretrained with best Optuna hyperparameters (training/validation ONLY)
    print(
        f"\n[3/3] Training Final ResNet18 with best Optuna hyperparameters ({best_params}) "
        f"for up to {final_epochs} epochs...",
        flush=True,
    )
    best_ckpt_local = final_model_dir / "best_model.pt"
    resnet_tuned_res = train_and_evaluate(
        params={
            "model_name": "resnet18",
            "lr": float(best_params["lr"]),
            "batch_size": int(best_params["batch_size"]),
            "image_size": int(best_params["image_size"]),
            "aug_strength": float(best_params["aug_strength"]),
            "epochs": final_epochs,
            "early_stopping_patience": int(cfg["training"]["early_stopping_patience"]),
            "seed": seed,
        },
        cfg=cfg,
        experiment_key="resnet18",
        run_name="resnet18-optuna-tuned-final",
        tags={"stage": "final_production_candidate", "transfer_learning": "true", "tuned": "true"},
        log_model_to_mlflow=True,
        evaluate_on_test=False,
        save_local_checkpoint=best_ckpt_local,
        pil_cache=pil_cache,
    )

    final_res = resnet_tuned_res
    selected_variant = "ResNet18 (Optuna Tuned)"
    final_model_uri = final_res["model_uri"] or f"runs:/{final_res['run_id']}/model"

    # Optional Unity Catalog model registration (recorded alongside Run ID)
    registered_version: str | None = None
    reg_model_slug = (
        str(cfg["databricks"].get("registered_model_name", "road-damage-classifier"))
        .strip()
        .replace("-", "_")
    )
    uc_model_name = (
        f"{cfg['databricks']['catalog']}.{cfg['databricks']['schema']}.{reg_model_slug}"
    )
    try:
        mlflow.set_registry_uri("databricks-uc")
        reg = mlflow.register_model(model_uri=final_model_uri, name=uc_model_name)
        registered_version = f"{uc_model_name} v{reg.version}"
        print(f"Registered final model in Unity Catalog: {registered_version}", flush=True)
    except Exception as exc:
        print(f"Model registry note (Run ID recorded as primary artifact pointer): {exc}", flush=True)

    # Step 7 single-pass test evaluation: reload each logged MLflow model once and evaluate
    # directly on original disk test images so all table figures and confusion matrices match.
    comparison_rows = []
    verified_test_metrics: dict[str, float] = {}
    verified_cm: dict[str, Any] = {}

    for label, run_out in [
        ("SmallCNN (From Scratch)", small_res),
        ("ResNet18 (Pretrained Default)", resnet_default_res),
        ("ResNet18 (Pretrained + Optuna Tuned)", resnet_tuned_res),
    ]:
        uri = run_out["model_uri"] or f"runs:/{run_out['run_id']}/model"
        tm_reloaded, cm_reloaded = evaluate_logged_mlflow_model_on_test(
            model_uri=uri,
            image_size=int(run_out["image_size"]),
            batch_size=int(run_out["params"]["batch_size"]),
            cfg=cfg,
        )
        if run_out["run_id"] == final_res["run_id"]:
            verified_test_metrics = tm_reloaded
            verified_cm = cm_reloaded

        vm = run_out["val_metrics"]
        comparison_rows.append(
            {
                "Model": label,
                "Image Size": int(run_out["image_size"]),
                "Val Accuracy": round(float(vm["accuracy"]), 4),
                "Val F1": round(float(vm["f1"]), 4),
                "Test Accuracy": round(float(tm_reloaded["accuracy"]), 4),
                "Test Precision": round(float(tm_reloaded["precision"]), 4),
                "Test Recall": round(float(tm_reloaded["recall"]), 4),
                "Test F1": round(float(tm_reloaded["f1"]), 4),
                "MLflow Run ID": run_out["run_id"],
            }
        )

    comp_df = pd.DataFrame(comparison_rows)
    comp_csv = metrics_dir / "model_comparison.csv"
    comp_md = metrics_dir / "model_comparison.md"
    comp_df.to_csv(comp_csv, index=False)
    md_text = _format_markdown_table(comp_df)
    comp_md.write_text(md_text, encoding="utf-8")

    print("TRANSFER LEARNING & TUNING COMPARISON TABLE:")
    print(md_text, flush=True)

    final_run_info = {
        "selected_model": selected_variant,
        "run_id": final_res["run_id"],
        "model_uri": final_model_uri,
        "registered_model": registered_version,
        "artifact_subpath": "model",
        "model_name": final_res["model_name"],
        "image_size": int(final_res["image_size"]),
        "best_optuna_params": best_params,
        "val_metrics": final_res["val_metrics"],
        "test_metrics": verified_test_metrics,
        "test_confusion_matrix": verified_cm,
    }
    info_path = metrics_dir / "final_run_info.json"
    test_metrics_path = metrics_dir / "test_metrics.json"
    info_path.write_text(json.dumps(final_run_info, indent=2), encoding="utf-8")
    test_metrics_path.write_text(
        json.dumps(
            {
                "run_id": final_res["run_id"],
                "model_uri": final_model_uri,
                "metrics": verified_test_metrics,
                "confusion_matrix": verified_cm,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Sync final weights, run info, test metrics, and comparison tables to Databricks Volume
    upload_file_to_volume(best_ckpt_local, f"{models_sub}/best_model.pt", cfg=cfg)
    upload_file_to_volume(info_path, f"{models_sub}/final_run_info.json", cfg=cfg)
    upload_file_to_volume(comp_csv, f"{metrics_sub}/model_comparison.csv", cfg=cfg)
    upload_file_to_volume(comp_md, f"{metrics_sub}/model_comparison.md", cfg=cfg)
    upload_file_to_volume(test_metrics_path, f"{metrics_sub}/test_metrics.json", cfg=cfg)
    upload_file_to_volume(
        metrics_dir / "final_test_confusion_matrix.png",
        f"{metrics_sub}/final_test_confusion_matrix.png",
        cfg=cfg,
    )
    upload_file_to_volume(
        metrics_dir / "final_test_confusion_matrix.json",
        f"{metrics_sub}/final_test_confusion_matrix.json",
        cfg=cfg,
    )

    # Download final MLflow model artifact into ./outputs/final_model/ for the FastAPI web app
    downloaded = download_final_artifacts(run_id=final_res["run_id"], cfg=cfg)
    print(f"Downloaded MLflow model artifacts into ./outputs/: {downloaded}", flush=True)
    return {
        "final_run_info": final_run_info,
        "comparison": comparison_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate road damage classifiers on held-out test set.")
    parser.add_argument("--force", action="store_true", help="Retrain comparison models even if Volume outputs exist.")
    parser.add_argument("--final-epochs", type=int, default=None)
    parser.add_argument("--baseline-epochs", type=int, default=None)
    args = parser.parse_args()
    run_full_comparison_and_evaluation(
        force=args.force,
        final_epochs_override=args.final_epochs,
        baseline_epochs_override=args.baseline_epochs,
    )


if __name__ == "__main__":
    main()

