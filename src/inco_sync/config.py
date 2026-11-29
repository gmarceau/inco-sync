"""Layered settings: config/default.yml overlaid by config/local.yml.

`default.yml` is committed and holds the project's defaults. `local.yml` is
gitignored and holds per-machine overrides. The two are combined with a
`ChainMap` — a key in `local.yml` fully replaces the same key in
`default.yml` (key-level overlay, no deep merge). CLI flags win over both.
"""

from __future__ import annotations

from collections import ChainMap
from pathlib import Path

import yaml

from .core import SyncError


def config_dir() -> Path:
    """Locate the project's `config/` directory by walking up from this module.

    Works for editable installs (module at `<repo>/src/inco_sync/`) and for
    venvs inside the repo (`<repo>/.venv/.../site-packages/inco_sync/`).
    """
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "config"
        if (candidate / "default.yml").exists():
            return candidate
    raise SyncError(
        "cannot locate the project's config/ directory (searched upward from "
        f"{here}); run via `uv run --project <inco-sync repo>`"
    )


def _read_yaml(path: Path) -> dict[str, object]:
    if not path.exists():
        return {}
    try:
        payload: object = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise SyncError(f"cannot read config file {path}: {error}") from error
    if payload is None:
        return {}
    if not isinstance(payload, dict):
        raise SyncError(f"config file {path} must be a YAML mapping")
    return {str(key): value for key, value in payload.items()}


def load_settings(directory: Path | None = None) -> ChainMap[str, object]:
    """default.yml overlaid by local.yml (if present): local keys win."""
    directory = directory if directory is not None else config_dir()
    default = _read_yaml(directory / "default.yml")
    if not default:
        raise SyncError(f"{directory / 'default.yml'} is missing or empty")
    local = _read_yaml(directory / "local.yml")
    return ChainMap(local, default)


def str_value(settings: ChainMap[str, object], key: str) -> str:
    value = settings.get(key)
    if not isinstance(value, str) or not value.strip():
        raise SyncError(
            f"config key {key!r} must be a non-empty string "
            "(set it in config/default.yml or config/local.yml)"
        )
    return value


def int_value(settings: ChainMap[str, object], key: str) -> int:
    value = settings.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise SyncError(
            f"config key {key!r} must be an integer "
            "(set it in config/default.yml or config/local.yml)"
        )
    return value


def path_value(settings: ChainMap[str, object], key: str) -> Path:
    return Path(str_value(settings, key)).expanduser()
