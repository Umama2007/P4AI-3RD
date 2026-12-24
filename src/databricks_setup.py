"""Databricks authentication, Workspace folder creation, and MLflow tracking setup.

Viva note:
- Compute vs. Storage separation: All PyTorch training runs locally on CPU/GPU,
  while MLflow tracking calls (`mlflow.set_tracking_uri("databricks")`) send only
  lightweight REST metadata and final artifacts to Databricks.
- No tokens are ever hardcoded or printed; authentication uses environment variables
  (`DATABRICKS_HOST` + `DATABRICKS_TOKEN`) or a Databricks CLI profile.
"""

from __future__ import annotations

import os
import sys
from typing import Any

# Prevent UnicodeEncodeError on Windows cp1252 consoles when MLflow 3 prints emoji run URLs.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import mlflow
from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import NotFound, ResourceAlreadyExists
from databricks.sdk.service.workspace import ObjectType

from src.config import (
    get_databricks_user,
    get_experiment_base_path,
    get_experiment_path,
    get_volume_root,
    load_config,
)


def get_workspace_client() -> WorkspaceClient:
    """Instantiate an authenticated Databricks WorkspaceClient without exposing secrets."""
    # Fail fast with a clear message if DATABRICKS_USER is missing.
    _ = get_databricks_user()

    host = os.getenv("DATABRICKS_HOST", "").strip()
    token = os.getenv("DATABRICKS_TOKEN", "").strip()
    profile = os.getenv("DATABRICKS_CONFIG_PROFILE", "").strip()

    if host and token:
        return WorkspaceClient(host=host, token=token)
    if profile:
        return WorkspaceClient(profile=profile)

    # Fallback to default ~/.databrickscfg profile resolution if configured
    try:
        client = WorkspaceClient()
        _ = client.current_user.me()
        return client
    except Exception as exc:
        raise RuntimeError(
            "Databricks authentication is not configured. Set DATABRICKS_HOST and "
            "DATABRICKS_TOKEN in your local .env file (or configure a Databricks CLI profile). "
            "Never hardcode tokens in source files."
        ) from exc


def ensure_experiment_directory(
    client: WorkspaceClient | None = None,
    cfg: dict[str, Any] | None = None,
) -> str:
    """Ensure `/Users/<DATABRICKS_USER>/road-damage-classifier` exists as a directory.

    If `/Users/<DATABRICKS_USER>/road-damage-classifier` does not exist yet, creates it
    as a Workspace folder so the three project experiments (`road-damage-baseline-scratch`,
    `road-damage-resnet18`, `road-damage-optuna`) sit neatly underneath it.
    """
    cfg = cfg or load_config()
    client = client or get_workspace_client()
    base_path = get_experiment_base_path(cfg)

    try:
        status = client.workspace.get_status(base_path)
        if status.object_type != ObjectType.DIRECTORY:
            # If the user previously created an MLflow experiment directly at base_path,
            # explain clearly or allow parent-level fallback.
            raise RuntimeError(
                f"Workspace path '{base_path}' already exists as {status.object_type}, "
                "not a directory."
            )
    except NotFound:
        try:
            client.workspace.mkdirs(base_path)
        except ResourceAlreadyExists:
            pass

    return base_path


def setup_mlflow_experiment(
    experiment_key: str,
    cfg: dict[str, Any] | None = None,
) -> str:
    """Set Databricks tracking URI and activate the requested MLflow experiment.

    Args:
        experiment_key: One of 'baseline_scratch', 'resnet18', 'optuna', or an explicit name.
        cfg: Optional loaded configuration dictionary.

    Returns:
        Full Databricks workspace experiment path that was activated.
    """
    cfg = cfg or load_config()
    client = get_workspace_client()
    ensure_experiment_directory(client=client, cfg=cfg)

    tracking_uri = cfg["databricks"].get("tracking_uri", "databricks")
    mlflow.set_tracking_uri(tracking_uri)

    # Disable automatic system/dataset noise that could fail on Free Edition serverless limits
    os.environ.setdefault("MLFLOW_ENABLE_SYSTEM_METRICS_LOGGING", "false")

    exp_path = get_experiment_path(experiment_key, cfg)
    mlflow.set_experiment(exp_path)
    return exp_path


def verify_databricks_connection(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Verify Workspace auth, experiment folder, MLflow tracking, and Volume access."""
    cfg = cfg or load_config()
    user_email = get_databricks_user()
    client = get_workspace_client()
    me = client.current_user.me()

    base_dir = ensure_experiment_directory(client=client, cfg=cfg)
    volume_root = get_volume_root(cfg)

    # Check Unity Catalog Volume accessibility via Files API
    entries = list(client.files.list_directory_contents(volume_root))

    # Verify MLflow experiment creation/access for all three project experiments
    mlflow.set_tracking_uri(cfg["databricks"].get("tracking_uri", "databricks"))
    verified_experiments: list[str] = []
    for key in ("baseline_scratch", "resnet18", "optuna"):
        exp_path = get_experiment_path(key, cfg)
        mlflow.set_experiment(exp_path)
        verified_experiments.append(exp_path)

    return {
        "authenticated_user": me.user_name,
        "configured_databricks_user": user_email,
        "experiment_base_dir": base_dir,
        "verified_experiments": verified_experiments,
        "volume_root": volume_root,
        "volume_existing_items": len(entries),
    }


if __name__ == "__main__":
    summary = verify_databricks_connection()
    print("Databricks verification succeeded:")
    for k, v in summary.items():
        print(f"  {k}: {v}")

