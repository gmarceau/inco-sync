# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Guillaume Marceau
"""Layered settings: config/default.yml overlaid by config/local.yml.

`default.yml` is committed and holds the project's defaults. `local.yml` is
gitignored and holds per-machine overrides. The two are combined with a
`ChainMap` — a key in `local.yml` fully replaces the same key in
`default.yml` (key-level overlay, no deep merge). The merged result is
validated by a frozen pydantic model: a missing key, a wrong type, or an
unknown key (typo) raises `ConfigError` at load, not deep in a command. CLI
flags win over both files.
"""

from __future__ import annotations

from collections import ChainMap
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from .core import CLIError


class ConfigError(CLIError):
    """An unreadable or invalid config/default.yml or config/local.yml."""


class Settings(BaseModel):
    """The effective settings, validated after the local.yml overlay."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    eca_config_path: Path
    provider: str = Field(min_length=1)
    base_url: str = Field(min_length=1)
    state_path: Path
    timeout: int = Field(gt=0)

    @field_validator("eca_config_path", "state_path", mode="after")
    @classmethod
    def _expand_home(cls, value: Path) -> Path:
        return value.expanduser()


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
    raise ConfigError(
        "cannot locate the project's config/ directory (searched upward from "
        f"{here}); run via `uv run --project <inco-sync repo>`"
    )


def _read_yaml(path: Path) -> dict[str, object]:
    if not path.exists():
        return {}
    try:
        payload: object = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise ConfigError(f"cannot read config file {path}: {error}") from error
    if payload is None:
        return {}
    if not isinstance(payload, dict):
        raise ConfigError(f"config file {path} must be a YAML mapping")
    return {str(key): value for key, value in payload.items()}


def load_settings(directory: Path | None = None) -> Settings:
    """default.yml overlaid by local.yml (if present), validated as Settings."""
    directory = directory if directory is not None else config_dir()
    default = _read_yaml(directory / "default.yml")
    if not default:
        raise ConfigError(f"{directory / 'default.yml'} is missing or empty")
    local = _read_yaml(directory / "local.yml")
    merged = dict(ChainMap(local, default))
    try:
        return Settings.model_validate(merged)
    except ValidationError as error:
        raise ConfigError(f"invalid settings in {directory}: {error}") from error
