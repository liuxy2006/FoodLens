"""Configuration helpers for model A programs."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("configuration root must be a mapping")
    config["_config_path"] = str(path.resolve())
    return config


def resolve_path(value: str | Path, base_dir: str | Path | None = None) -> Path:
    expanded = os.path.expandvars(os.path.expanduser(str(value)))
    if "$" in expanded:
        raise ValueError(f"unresolved environment variable in path: {value}")
    path = Path(expanded)
    if not path.is_absolute() and base_dir is not None:
        path = Path(base_dir) / path
    return path.resolve()


def config_base_dir(config: dict[str, Any]) -> Path:
    return Path(config["_config_path"]).parent.parent
