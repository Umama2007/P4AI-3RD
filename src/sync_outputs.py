"""Unity Catalog Volume sync and MLflow artifact downloader (`./outputs/`).

Viva note:
- Databricks Unity Catalog Volumes (`/Volumes/<CATALOG>/<SCHEMA>/<VOLUME>/`) are
  managed object-storage mounts accessed over REST via `databricks-sdk` (`w.files`).
- Checking `volume_file_exists` before data preparation or Optuna trials makes the
  pipeline idempotent and resumable without using SQLite over remote storage.
- `download_final_artifacts` uses `mlflow.artifacts.download_artifacts` so the local
  FastAPI web app and test suite load the exact logged model from `./outputs/`.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from pathlib import Path
from typing import Any

import mlflow
from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import NotFound

from src.config import get_volume_path, load_config, resolve_path
from src.databricks_setup import get_workspace_client

logger = logging.getLogger(__name__)


def volume_file_exists(
    remote_rel_path: str,
    cfg: dict[str, Any] | None = None,
    client: WorkspaceClient | None = None,
) -> bool:
    """Return True if a file already exists inside the Unity Catalog Volume."""
    cfg = cfg or load_config()
    client = client or get_workspace_client()
    remote_path = get_volume_path(remote_rel_path, cfg)
    try:
        client.files.get_metadata(remote_path)
        return True
    except NotFound:
        return False


def ensure_volume_directory(
    remote_rel_dir: str,
    cfg: dict[str, Any] | None = None,
    client: WorkspaceClient | None = None,
) -> str:
    """Ensure a subdirectory exists inside the Unity Catalog Volume."""
    cfg = cfg or load_config()
    client = client or get_workspace_client()
    dir_path = get_volume_path(remote_rel_dir, cfg).rstrip("/")
    client.files.create_directory(dir_path)
    return dir_path


def upload_file_to_volume(
    local_path: str | Path,
    remote_rel_path: str,
    overwrite: bool = True,
    cfg: dict[str, Any] | None = None,
    client: WorkspaceClient | None = None,
) -> str:
    """Upload a local file to `/Volumes/<CATALOG>/<SCHEMA>/<VOLUME>/<remote_rel_path>`."""
    cfg = cfg or load_config()
    client = client or get_workspace_client()
    src = Path(local_path)
    if not src.exists():
        raise FileNotFoundError(f"Cannot upload missing local file: {src}")

    parent_rel = str(Path(remote_rel_path).parent).replace("\\", "/")
    if parent_rel and parent_rel != ".":
        ensure_volume_directory(parent_rel, cfg=cfg, client=client)

    remote_path = get_volume_path(remote_rel_path, cfg)
    with src.open("rb") as handle:
        client.files.upload(remote_path, handle, overwrite=overwrite)
    return remote_path


def download_file_from_volume(
    remote_rel_path: str,
    local_path: str | Path,
    cfg: dict[str, Any] | None = None,
    client: WorkspaceClient | None = None,
) -> Path:
    """Download a single file from the Unity Catalog Volume to local disk."""
    cfg = cfg or load_config()
    client = client or get_workspace_client()
    remote_path = get_volume_path(remote_rel_path, cfg)
    dst = Path(local_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    response = client.files.download(remote_path)
    if response.contents is None:
        raise RuntimeError(f"Empty stream returned when downloading {remote_path}")

    with response.contents as stream, dst.open("wb") as out_handle:
        shutil.copyfileobj(stream, out_handle)
    return dst


def list_volume_files(
    remote_rel_dir: str = "",
    cfg: dict[str, Any] | None = None,
    client: WorkspaceClient | None = None,
) -> list[str]:
    """List directory entries inside a Volume directory."""
    cfg = cfg or load_config()
    client = client or get_workspace_client()
    target = get_volume_path(remote_rel_dir, cfg)
    try:
        entries = list(client.files.list_directory_contents(target))
    except NotFound:
        return []
    return [entry.path for entry in entries if entry.path]


def resolve_final_run_info(
    run_id: str | None = None,
    cfg: dict[str, Any] | None = None,
    client: WorkspaceClient | None = None,
) -> dict[str, Any]:
    """Locate `final_run_info.json` locally or from the Databricks Volume."""
    cfg = cfg or load_config()
    client = client or get_workspace_client()
    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
    local_info_path = metrics_dir / "final_run_info.json"
    remote_info_rel = f"{cfg['databricks']['volume_subdirs']['models']}/final_run_info.json"

    if run_id:
        return {"run_id": run_id, "artifact_subpath": "model"}

    if local_info_path.exists():
        return json.loads(local_info_path.read_text(encoding="utf-8"))

    if volume_file_exists(remote_info_rel, cfg=cfg, client=client):
        download_file_from_volume(remote_info_rel, local_info_path, cfg=cfg, client=client)
        return json.loads(local_info_path.read_text(encoding="utf-8"))

    raise FileNotFoundError(
        "Could not resolve final MLflow run ID. Train/evaluate the final model first "
        "or pass `--run-id <MLFLOW_RUN_ID>`."
    )


def download_final_artifacts(
    run_id: str | None = None,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Path]:
    """Download the final MLflow model artifact and test results from Databricks to `./outputs/`.

    Uses `mlflow.artifacts.download_artifacts` for MLflow run artifacts and syncs
    auxiliary evaluation tables/weights from the Unity Catalog Volume.
    """
    cfg = cfg or load_config()
    client = get_workspace_client()
    mlflow.set_tracking_uri(cfg["databricks"].get("tracking_uri", "databricks"))

    run_info = resolve_final_run_info(run_id=run_id, cfg=cfg, client=client)
    resolved_run_id = run_info["run_id"]
    artifact_subpath = run_info.get("artifact_subpath", "model")

    final_model_dir = resolve_path(cfg["paths"]["final_model_dir"])
    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
    final_model_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    # 1. Download logged PyTorch MLflow model via mlflow.artifacts.download_artifacts
    artifact_uri = run_info.get("model_uri") or f"runs:/{resolved_run_id}/{artifact_subpath}"
    downloaded_model_path = Path(
        mlflow.artifacts.download_artifacts(
            artifact_uri=artifact_uri,
            dst_path=str(final_model_dir),
        )
    )

    # 2. Download test/evaluation artifacts logged on the MLflow run if available
    for artifact_name in (
        "test_confusion_matrix.png",
        "test_confusion_matrix.json",
        "val_confusion_matrix.png",
        "val_confusion_matrix.json",
    ):
        try:
            mlflow.artifacts.download_artifacts(
                artifact_uri=f"runs:/{resolved_run_id}/{artifact_name}",
                dst_path=str(metrics_dir),
            )
        except Exception as exc:
            logger.debug("Optional MLflow artifact '%s' unavailable: %s", artifact_name, exc)

    # 3. Also pull final weights & comparison tables from Unity Catalog Volume if present
    models_subdir = cfg["databricks"]["volume_subdirs"]["models"]
    metrics_subdir = cfg["databricks"]["volume_subdirs"]["metrics"]

    volume_targets = [
        (f"{models_subdir}/best_model.pt", final_model_dir / "best_model.pt"),
        (f"{models_subdir}/final_run_info.json", metrics_dir / "final_run_info.json"),
        (f"{metrics_subdir}/model_comparison.csv", metrics_dir / "model_comparison.csv"),
        (f"{metrics_subdir}/model_comparison.md", metrics_dir / "model_comparison.md"),
        (f"{metrics_subdir}/test_metrics.json", metrics_dir / "test_metrics.json"),
    ]
    downloaded: dict[str, Path] = {"mlflow_model": downloaded_model_path}
    for remote_rel, local_dst in volume_targets:
        if volume_file_exists(remote_rel, cfg=cfg, client=client):
            download_file_from_volume(remote_rel, local_dst, cfg=cfg, client=client)
            downloaded[local_dst.name] = local_dst

    return downloaded


def main() -> None:
    """CLI entrypoint for inspecting Volume contents or downloading final artifacts."""
    parser = argparse.ArgumentParser(description="Sync outputs with Databricks Volume & MLflow.")
    parser.add_argument(
        "--action",
        choices=["status", "download"],
        default="status",
        help="'status' lists Volume contents; 'download' pulls final model & test metrics to ./outputs/.",
    )
    parser.add_argument("--run-id", default=None, help="Optional explicit MLflow run ID to download.")
    args = parser.parse_args()

    cfg = load_config()
    if args.action == "status":
        client = get_workspace_client()
        root_items = list_volume_files("", cfg=cfg, client=client)
        print(f"Unity Catalog Volume ({get_volume_path('', cfg)}): {len(root_items)} top-level items")
        for item in root_items:
            print(f"  - {item}")
    elif args.action == "download":
        results = download_final_artifacts(run_id=args.run_id, cfg=cfg)
        print("Downloaded final artifacts to ./outputs/:")
        for label, path in results.items():
            print(f"  {label}: {path}")


if __name__ == "__main__":
    main()

