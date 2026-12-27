"""Step 5: Optuna hyperparameter study (25 trials) with nested Databricks MLflow runs
and Unity Catalog Volume CSV checkpointing/resumption (no SQLite on Databricks storage).

Viva notes:
- Why TPE (`TPESampler`) over grid search or random search?
  Our 4D mixed continuous/discrete space (`lr`, `batch_size`, `image_size`, `aug_strength`)
  would require >= 5 * 3 * 2 * 4 = 120 runs for a coarse grid. Tree-structured Parzen
  Estimators model `p(x | y > y*)` vs `p(x | y <= y*)` sequentially, focusing budget on
  high-F1 regions within 25 trials.
- Why CSV resumption instead of SQLite on the Databricks Volume?
  Unity Catalog Volumes expose cloud object storage (S3) via FUSE/REST without POSIX byte
  locking, so SQLite databases corrupt or fail with `database is locked`. Exporting
  `study.trials_dataframe()` to CSV and reconstructing completed `FrozenTrial` records
  via `optuna.trial.create_trial` gives lock-free, human-readable resumability.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import mlflow
import optuna
import pandas as pd
from optuna.distributions import CategoricalDistribution, FloatDistribution
from optuna.samplers import TPESampler

from src.config import load_config, resolve_path
from src.databricks_setup import setup_mlflow_experiment
from src.sync_outputs import (
    download_file_from_volume,
    upload_file_to_volume,
    volume_file_exists,
)
from src.train import preload_image_cache, train_and_evaluate
from src.utils import set_seed


def _build_distributions(cfg: dict[str, Any]) -> dict[str, optuna.distributions.BaseDistribution]:
    space = cfg["optuna"]["search_space"]
    return {
        "lr": FloatDistribution(float(space["lr_min"]), float(space["lr_max"]), log=True),
        "batch_size": CategoricalDistribution([int(x) for x in space["batch_sizes"]]),
        "image_size": CategoricalDistribution([int(x) for x in space["image_sizes"]]),
        "aug_strength": FloatDistribution(
            float(space["aug_strength_min"]), float(space["aug_strength_max"])
        ),
    }


def _restore_completed_trials_from_csv(
    study: optuna.Study,
    csv_path: Path,
    distributions: dict[str, optuna.distributions.BaseDistribution],
) -> int:
    """Re-populate an in-memory Optuna study from a saved `study.trials_dataframe()` CSV."""
    df = pd.read_csv(csv_path)
    required_cols = {
        "state",
        "number",
        "value",
        "params_lr",
        "params_batch_size",
        "params_image_size",
        "params_aug_strength",
    }
    if df.empty or not required_cols.issubset(df.columns):
        return 0

    completed = df[df["state"] == "COMPLETE"].sort_values("number")
    restored = 0
    for row in completed.itertuples(index=False):
        params = {
            "lr": float(getattr(row, "params_lr")),
            "batch_size": int(getattr(row, "params_batch_size")),
            "image_size": int(getattr(row, "params_image_size")),
            "aug_strength": float(getattr(row, "params_aug_strength")),
        }
        value = float(getattr(row, "value"))
        user_attrs: dict[str, Any] = {}
        for col in df.columns:
            if col.startswith("user_attrs_"):
                attr_key = col[len("user_attrs_") :]
                val = getattr(row, col)
                if pd.notna(val):
                    user_attrs[attr_key] = val

        frozen = optuna.trial.create_trial(
            params=params,
            distributions=distributions,
            value=value,
            user_attrs=user_attrs,
        )
        study.add_trial(frozen)
        restored += 1
    return restored


def run_optuna_study(
    n_trials: int | None = None,
    trial_epochs: int | None = None,
    force_restart: bool = False,
    log_models_per_trial: bool = False,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run or resume the Optuna hyperparameter study with nested MLflow runs on Databricks."""
    cfg = cfg or load_config()
    opt_cfg = cfg["optuna"]
    seed = int(cfg["project"]["seed"])
    set_seed(seed)

    target_trials = int(n_trials if n_trials is not None else opt_cfg["n_trials"])
    epochs_per_trial = int(trial_epochs if trial_epochs is not None else opt_cfg["trial_epochs"])
    if target_trials <= 0:
        raise ValueError(f"n_trials must be positive, got {target_trials}.")
    if epochs_per_trial <= 0:
        raise ValueError(f"trial_epochs must be positive, got {epochs_per_trial}.")
    patience = int(opt_cfg.get("early_stopping_patience", 2))

    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)
    csv_name = opt_cfg.get("trials_csv_name", "optuna_trials.csv")
    local_csv = metrics_dir / csv_name
    optuna_vol_sub = cfg["databricks"]["volume_subdirs"]["optuna"]
    remote_csv_rel = f"{optuna_vol_sub}/{csv_name}"
    remote_best_rel = f"{optuna_vol_sub}/best_params.json"
    local_best_json = metrics_dir / "best_optuna_params.json"

    distributions = _build_distributions(cfg)
    study = optuna.create_study(
        study_name="road-damage-resnet18-optuna",
        direction=opt_cfg.get("direction", "maximize"),
        sampler=TPESampler(seed=seed),
    )

    restored_count = 0
    if not force_restart:
        if volume_file_exists(remote_csv_rel, cfg=cfg):
            download_file_from_volume(remote_csv_rel, local_csv, cfg=cfg)
            restored_count = _restore_completed_trials_from_csv(study, local_csv, distributions)
            print(
                f"Resumed Optuna study from Databricks Volume CSV ({remote_csv_rel}): "
                f"{restored_count} completed trials restored.",
                flush=True,
            )
        elif local_csv.exists():
            restored_count = _restore_completed_trials_from_csv(study, local_csv, distributions)
            print(f"Resumed Optuna study from local CSV: {restored_count} completed trials restored.")

    remaining_trials = max(0, target_trials - restored_count)
    if remaining_trials == 0:
        print(
            f"All {target_trials} Optuna trials are already complete! "
            f"Best val_f1={study.best_value:.4f} | params={study.best_params}",
            flush=True,
        )
        best_payload = {
            "best_val_f1": float(study.best_value),
            "best_trial_number": int(study.best_trial.number),
            "best_params": study.best_params,
            "total_completed_trials": restored_count,
        }
        local_best_json.write_text(json.dumps(best_payload, indent=2), encoding="utf-8")
        return best_payload

    print("Pre-decoding split images into RAM cache for fast multi-trial CPU tuning...", flush=True)
    pil_cache = preload_image_cache(resolve_path(cfg["paths"]["splits_dir"]), max_side=224)
    print(f"Cached {len(pil_cache)} RGB road images in RAM.", flush=True)

    exp_path = setup_mlflow_experiment("optuna", cfg=cfg)
    print(f"Logging Optuna study to Databricks experiment: {exp_path}", flush=True)

    trial_durations: list[float] = []

    with mlflow.start_run(
        run_name=f"optuna-study-target-{target_trials}-trials"
    ) as parent_run:
        mlflow.log_params(
            {
                "target_n_trials": target_trials,
                "restored_trials_at_start": restored_count,
                "new_trials_this_session": remaining_trials,
                "trial_epochs": epochs_per_trial,
                "early_stopping_patience": patience,
                "direction": opt_cfg.get("direction", "maximize"),
                "metric": opt_cfg.get("metric", "val_f1"),
                "image_sizes": str(opt_cfg["search_space"]["image_sizes"]),
                "batch_sizes": str(opt_cfg["search_space"]["batch_sizes"]),
            }
        )

        def objective(trial: optuna.Trial) -> float:
            t0 = time.perf_counter()
            lr = trial.suggest_float(
                "lr",
                float(opt_cfg["search_space"]["lr_min"]),
                float(opt_cfg["search_space"]["lr_max"]),
                log=True,
            )
            batch_size = trial.suggest_categorical(
                "batch_size", [int(x) for x in opt_cfg["search_space"]["batch_sizes"]]
            )
            image_size = trial.suggest_categorical(
                "image_size", [int(x) for x in opt_cfg["search_space"]["image_sizes"]]
            )
            aug_strength = trial.suggest_float(
                "aug_strength",
                float(opt_cfg["search_space"]["aug_strength_min"]),
                float(opt_cfg["search_space"]["aug_strength_max"]),
            )

            trial_params = {
                "model_name": "resnet18",
                "lr": lr,
                "batch_size": batch_size,
                "image_size": image_size,
                "aug_strength": aug_strength,
                "epochs": epochs_per_trial,
                "early_stopping_patience": patience,
                "train_subsample": opt_cfg.get("tune_train_subsample"),
                "val_subsample": opt_cfg.get("tune_val_subsample"),
                "seed": seed + trial.number,
            }

            print(
                f"\n--- [Trial {trial.number + 1}/{target_trials}] "
                f"lr={lr:.2e}, bs={batch_size}, sz={image_size}, aug={aug_strength:.2f} ---",
                flush=True,
            )

            with mlflow.start_run(
                run_name=f"trial-{trial.number:02d}-sz{image_size}-bs{batch_size}",
                nested=True,
            ):
                result = train_and_evaluate(
                    params=trial_params,
                    cfg=cfg,
                    use_active_mlflow_run=True,
                    tags={"optuna_trial": str(trial.number), "parent_run_id": parent_run.info.run_id},
                    log_model_to_mlflow=log_models_per_trial,
                    evaluate_on_test=False,
                    pil_cache=pil_cache,
                )

            elapsed = time.perf_counter() - t0
            trial_durations.append(elapsed)
            val_m = result["val_metrics"]
            trial.set_user_attr("mlflow_run_id", result["run_id"])
            trial.set_user_attr("val_accuracy", round(val_m["accuracy"], 4))
            trial.set_user_attr("val_precision", round(val_m["precision"], 4))
            trial.set_user_attr("val_recall", round(val_m["recall"], 4))
            trial.set_user_attr("best_epoch", int(result["best_epoch"]))
            trial.set_user_attr("duration_sec", round(elapsed, 2))

            print(
                f"--- [Trial {trial.number + 1}/{target_trials} DONE in {elapsed:.1f}s] "
                f"val_f1={val_m['f1']:.4f}, val_acc={val_m['accuracy']:.4f} ---",
                flush=True,
            )
            return float(val_m["f1"])

        def _checkpoint_callback(st: optuna.Study, tr: optuna.trial.FrozenTrial) -> None:
            # Save CSV locally and sync to Unity Catalog Volume after every completed trial
            df_trials = st.trials_dataframe()
            df_trials.to_csv(local_csv, index=False)
            upload_file_to_volume(local_csv, remote_csv_rel, overwrite=True, cfg=cfg)

        study.optimize(objective, n_trials=remaining_trials, callbacks=[_checkpoint_callback])

        trials_df = study.trials_dataframe()
        trials_df.to_csv(local_csv, index=False)
        remote_csv_uri = upload_file_to_volume(local_csv, remote_csv_rel, overwrite=True, cfg=cfg)

        best_payload = {
            "parent_mlflow_run_id": parent_run.info.run_id,
            "best_val_f1": float(study.best_value),
            "best_trial_number": int(study.best_trial.number),
            "best_trial_mlflow_run_id": study.best_trial.user_attrs.get("mlflow_run_id"),
            "best_params": study.best_params,
            "total_completed_trials": len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]),
            "mean_trial_seconds": round(sum(trial_durations) / max(1, len(trial_durations)), 2),
            "volume_trials_csv": remote_csv_uri,
        }
        local_best_json.write_text(json.dumps(best_payload, indent=2), encoding="utf-8")
        upload_file_to_volume(local_best_json, remote_best_rel, overwrite=True, cfg=cfg)

        mlflow.log_metrics(
            {
                "best_val_f1": float(study.best_value),
                "completed_trials": float(best_payload["total_completed_trials"]),
                "mean_trial_seconds": float(best_payload["mean_trial_seconds"]),
            }
        )
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_artifact(str(local_csv))
        mlflow.log_artifact(str(local_best_json))

    print("\n" + "=" * 70)
    print(f"OPTUNA STUDY SUMMARY ({best_payload['total_completed_trials']} completed trials)")
    print(f"Best Trial #{best_payload['best_trial_number']} | Best Val F1 = {best_payload['best_val_f1']:.4f}")
    print(f"Best Hyperparameters: {best_payload['best_params']}")
    print(f"Saved Volume CSV: {remote_csv_uri}")
    print("=" * 70 + "\n", flush=True)
    return best_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run or resume Optuna hyperparameter study.")
    parser.add_argument("--n-trials", type=int, default=None, help="Target cumulative completed trials.")
    parser.add_argument("--trial-epochs", type=int, default=None, help="Max epochs per Optuna trial.")
    parser.add_argument("--force", action="store_true", help="Ignore existing Volume CSV and restart from 0.")
    args = parser.parse_args()
    if args.n_trials is not None and args.n_trials <= 0:
        parser.error("--n-trials must be a positive integer.")
    if args.trial_epochs is not None and args.trial_epochs <= 0:
        parser.error("--trial-epochs must be a positive integer.")
    run_optuna_study(
        n_trials=args.n_trials,
        trial_epochs=args.trial_epochs,
        force_restart=args.force,
    )


if __name__ == "__main__":
    main()

