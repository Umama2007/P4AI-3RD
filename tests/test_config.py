"""Unit tests for configuration loading, YAML validation, and Databricks path helpers."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.config import (
    REQUIRED_CONFIG_SECTIONS,
    get_databricks_user,
    get_experiment_base_path,
    get_experiment_path,
    get_volume_path,
    get_volume_root,
    load_config,
    resolve_path,
)


def test_load_default_config_contains_required_sections() -> None:
    cfg = load_config()
    for section in REQUIRED_CONFIG_SECTIONS:
        assert section in cfg
    assert cfg["dataset"]["damage_classes"] == ["D00", "D10", "D20", "D40"]
    assert cfg["models"]["num_classes"] == 2


def test_load_config_rejects_missing_and_invalid_yaml(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "does_not_exist.yaml")

    bad_list_yaml = tmp_path / "bad_list.yaml"
    bad_list_yaml.write_text("- item1\n- item2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="YAML mapping"):
        load_config(bad_list_yaml)

    incomplete_yaml = tmp_path / "incomplete.yaml"
    incomplete_yaml.write_text("project:\n  name: demo\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required section"):
        load_config(incomplete_yaml)


def test_env_overrides_unity_catalog_volume_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CATALOG", "team_cat")
    monkeypatch.setenv("SCHEMA", "ml_schema")
    monkeypatch.setenv("VOLUME", "road_vol")
    cfg = load_config()
    assert get_volume_root(cfg) == "/Volumes/team_cat/ml_schema/road_vol"
    assert get_volume_path("metrics/test_metrics.json", cfg) == (
        "/Volumes/team_cat/ml_schema/road_vol/metrics/test_metrics.json"
    )
    assert get_volume_path("", cfg) == "/Volumes/team_cat/ml_schema/road_vol/"


def test_databricks_user_and_experiment_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DATABRICKS_USER", raising=False)
    with pytest.raises(RuntimeError, match="DATABRICKS_USER"):
        get_databricks_user()

    monkeypatch.setenv("DATABRICKS_USER", "user@example.com")
    assert get_databricks_user() == "user@example.com"
    assert get_experiment_base_path() == "/Users/user@example.com/road-damage-classifier"
    assert (
        get_experiment_path("optuna")
        == "/Users/user@example.com/road-damage-classifier/road-damage-optuna"
    )


def test_resolve_path_handles_relative_and_absolute(tmp_path: Path) -> None:
    rel = resolve_path("configs/default.yaml")
    assert rel.is_absolute() and rel.exists()
    assert resolve_path(tmp_path) == tmp_path
