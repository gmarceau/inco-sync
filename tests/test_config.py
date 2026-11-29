# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Guillaume Marceau
from __future__ import annotations

from pathlib import Path

import pytest

from inco_sync import config, core

DEFAULTS = (
    "eca_config_path: ~/.config/eca/config.json\n"
    "provider: inco\n"
    "base_url: https://api.inco.ai\n"
    "state_path: ~/.cache/inco-sync/catalog.json\n"
    "timeout: 30\n"
)


def write(tmp_path: Path, name: str, text: str) -> None:
    (tmp_path / name).write_text(text, encoding="utf-8")


def test_local_yml_overlays_default_yml_per_key(tmp_path: Path) -> None:
    write(tmp_path, "default.yml", DEFAULTS)
    write(tmp_path, "local.yml", "provider: other\ntimeout: 60\n")
    settings = config.load_settings(tmp_path)
    assert settings.provider == "other"  # local wins
    assert settings.timeout == 60  # local wins
    assert settings.base_url == "https://api.inco.ai"  # default fills in
    assert settings.eca_config_path == Path.home() / ".config" / "eca" / "config.json"
    assert settings.state_path == Path.home() / ".cache" / "inco-sync" / "catalog.json"


def test_no_local_yml_uses_defaults_only(tmp_path: Path) -> None:
    write(tmp_path, "default.yml", DEFAULTS)
    settings = config.load_settings(tmp_path)
    assert settings.provider == "inco"
    assert settings.timeout == 30


def test_empty_local_yml_is_no_override(tmp_path: Path) -> None:
    write(tmp_path, "default.yml", DEFAULTS)
    write(tmp_path, "local.yml", "")
    assert config.load_settings(tmp_path).provider == "inco"


def test_missing_or_empty_default_raises(tmp_path: Path) -> None:
    with pytest.raises(config.ConfigError):
        config.load_settings(tmp_path)
    write(tmp_path, "default.yml", "# only a comment\n")
    with pytest.raises(config.ConfigError):
        config.load_settings(tmp_path)


def test_non_mapping_yml_raises(tmp_path: Path) -> None:
    write(tmp_path, "default.yml", "- a\n- b\n")
    with pytest.raises(config.ConfigError):
        config.load_settings(tmp_path)


def test_missing_required_key_raises(tmp_path: Path) -> None:
    write(tmp_path, "default.yml", "provider: inco\n")
    with pytest.raises(config.ConfigError):
        config.load_settings(tmp_path)


def test_wrong_type_raises(tmp_path: Path) -> None:
    write(tmp_path, "default.yml", DEFAULTS)
    write(tmp_path, "local.yml", "provider: 3\n")
    with pytest.raises(config.ConfigError):
        config.load_settings(tmp_path)
    write(tmp_path, "local.yml", "timeout: abc\n")
    with pytest.raises(config.ConfigError):
        config.load_settings(tmp_path)


def test_non_positive_timeout_raises(tmp_path: Path) -> None:
    write(tmp_path, "default.yml", DEFAULTS)
    write(tmp_path, "local.yml", "timeout: 0\n")
    with pytest.raises(config.ConfigError):
        config.load_settings(tmp_path)


def test_unknown_key_raises(tmp_path: Path) -> None:
    write(tmp_path, "default.yml", DEFAULTS)
    write(tmp_path, "local.yml", "statepath: /tmp/x.json\n")  # typo'd key
    with pytest.raises(config.ConfigError):
        config.load_settings(tmp_path)


def test_absolute_paths_stay_absolute(tmp_path: Path) -> None:
    write(tmp_path, "default.yml", DEFAULTS)
    write(tmp_path, "local.yml", "state_path: /tmp/local-state.json\n")
    assert config.load_settings(tmp_path).state_path == Path("/tmp/local-state.json")


def test_repo_config_is_located_and_valid(tmp_path: Path) -> None:
    """The real repo layout: config/default.yml next to the project root."""
    settings = config.load_settings(config.config_dir())
    assert settings.base_url == "https://api.inco.ai"
    assert settings.provider == "inco"
    assert settings.timeout == 30
    assert settings.eca_config_path == Path.home() / ".config" / "eca" / "config.json"


def test_cli_error_hierarchy() -> None:
    """Domain errors subclass CLIError so the top-level handler prints them."""
    assert issubclass(core.SyncError, core.CLIError)
    assert issubclass(config.ConfigError, core.CLIError)
    assert not issubclass(config.ConfigError, core.SyncError)
