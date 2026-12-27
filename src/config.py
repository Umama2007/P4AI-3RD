"""Configuration loader combining YAML defaults with environment variables.

Why separate YAML and .env?
- `configs/default.yaml` is committed to Git so hyperparameters, split ratios,
  and architectural settings are version-controlled and logged to MLflow.
- `.env` is gitignored and holds user-specific credentials (`DATABRICKS_HOST`,
  `DATABRICKS_TOKEN`, `DATABRICKS_USER`) so secrets never enter Git history.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"

# Load local .env automatically if present; existing process env vars take precedence.
load_dotenv(PROJECT_ROOT / ".env", override=False)


def get_project_root() -> Path:
    """Return the absolute path to the repository root."""
    return PROJECT_ROOT


def resolve_path(relative_or_abs: str | Path) -> Path:
    """Resolve a project-relative path against the repository root."""
    path = Path(relative_or_abs)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


REQUIRED_CONFIG_SECTIONS: tuple[str, ...] = (
    "project",
    "paths",
    "dataset",
    "preprocessing",
    "models",
    "training",
    "optuna",
    "databricks",
)


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration, validate required sections, and overlay env overrides."""
    target_path = resolve_path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not target_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {target_path}")

    with target_path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)

    if not isinstance(loaded, dict):
        raise ValueError(
            f"Configuration file {target_path} must contain a YAML mapping, got {type(loaded).__name__}."
        )
    missing_sections = [sec for sec in REQUIRED_CONFIG_SECTIONS if sec not in loaded]
    if missing_sections:
        raise ValueError(
            f"Configuration file {target_path} is missing required section(s): {', '.join(missing_sections)}."
        )

    cfg: dict[str, Any] = loaded

    # Allow environment variables to override Unity Catalog Volume coordinates.
    db_cfg = cfg.setdefault("databricks", {})
    if os.getenv("CATALOG", "").strip():
        db_cfg["catalog"] = os.environ["CATALOG"].strip()
    if os.getenv("SCHEMA", "").strip():
        db_cfg["schema"] = os.environ["SCHEMA"].strip()
    if os.getenv("VOLUME", "").strip():
        db_cfg["volume"] = os.environ["VOLUME"].strip()

    return cfg


def get_databricks_user() -> str:
    """Read DATABRICKS_USER from environment and fail clearly if missing."""
    user = os.getenv("DATABRICKS_USER", "").strip()
    if not user:
        raise RuntimeError(
            "Environment variable DATABRICKS_USER is missing or empty. "
            "Set DATABRICKS_USER=<your_databricks_email> in your local .env file "
            "(see .env.example) so MLflow runs log under "
            "'/Users/<DATABRICKS_USER>/road-damage-classifier'."
        )
    return user


def get_experiment_base_path(cfg: dict[str, Any] | None = None) -> str:
    """Return `/Users/<DATABRICKS_USER>/road-damage-classifier`."""
    cfg = cfg or load_config()
    user = get_databricks_user()
    folder = cfg["databricks"].get("experiment_folder", "road-damage-classifier").strip("/")
    return f"/Users/{user}/{folder}"


def get_experiment_path(experiment_key: str, cfg: dict[str, Any] | None = None) -> str:
    """Resolve an experiment key (e.g. 'optuna') to its full Databricks workspace path."""
    cfg = cfg or load_config()
    base = get_experiment_base_path(cfg)
    experiments_map: dict[str, str] = cfg["databricks"].get("experiments", {})
    exp_name = experiments_map.get(experiment_key, experiment_key).strip("/")
    return f"{base}/{exp_name}"


def get_volume_root(cfg: dict[str, Any] | None = None) -> str:
    """Return the Unity Catalog Volume root path `/Volumes/<CATALOG>/<SCHEMA>/<VOLUME>`."""
    cfg = cfg or load_config()
    db_cfg = cfg["databricks"]
    catalog = db_cfg["catalog"]
    schema = db_cfg["schema"]
    volume = db_cfg["volume"]
    return f"/Volumes/{catalog}/{schema}/{volume}"


def get_volume_path(relative_path: str = "", cfg: dict[str, Any] | None = None) -> str:
    """Build a POSIX path inside the configured Unity Catalog Volume."""
    root = get_volume_root(cfg).rstrip("/")
    rel = relative_path.strip("/")
    return f"{root}/{rel}" if rel else f"{root}/"

