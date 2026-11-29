from __future__ import annotations

from collections import ChainMap
from pathlib import Path

import pytest

from inco_sync import config, core


def write(tmp_path: Path, name: str, text: str) -> None:
    (tmp_path / name).write_text(text, encoding="utf-8")


def test_local_yml_overlays_default_yml_per_key(tmp_path: Path) -> None:
    write(
        tmp_path,
        "default.yml",
        "provider: inco\nbase_url: https://api.inco.ai\nstate_path: ~/.cache/x.json\ntimeout: 30\n",
    )
    write(tmp_path, "local.yml", "provider: other\ntimeout: 60\n")
    settings = config.load_settings(tmp_path)
    assert isinstance(settings, ChainMap)
    assert settings["provider"] == "other"  # local wins
    assert settings["timeout"] == 60  # local wins
    assert settings["base_url"] == "https://api.inco.ai"  # default fills in
    assert config.str_value(settings, "provider") == "other"
    assert config.int_value(settings, "timeout") == 60
    assert config.path_value(settings, "state_path") == Path.home() / ".cache" / "x.json"


def test_no_local_yml_uses_defaults_only(tmp_path: Path) -> None:
    write(tmp_path, "default.yml", "provider: inco\n")
    settings = config.load_settings(tmp_path)
    assert settings["provider"] == "inco"


def test_empty_local_yml_is_no_override(tmp_path: Path) -> None:
    write(tmp_path, "default.yml", "provider: inco\n")
    write(tmp_path, "local.yml", "")
    settings = config.load_settings(tmp_path)
    assert settings["provider"] == "inco"


def test_missing_or_empty_default_raises(tmp_path: Path) -> None:
    with pytest.raises(core.SyncError):
        config.load_settings(tmp_path)
    write(tmp_path, "default.yml", "# only a comment\n")
    with pytest.raises(core.SyncError):
        config.load_settings(tmp_path)


def test_non_mapping_yml_raises(tmp_path: Path) -> None:
    write(tmp_path, "default.yml", "- a\n- b\n")
    with pytest.raises(core.SyncError):
        config.load_settings(tmp_path)


def test_accessor_validation(tmp_path: Path) -> None:
    write(tmp_path, "default.yml", "provider: 3\ntimeout: abc\n")
    settings = config.load_settings(tmp_path)
    with pytest.raises(core.SyncError):
        config.str_value(settings, "provider")  # an int, not a string
    with pytest.raises(core.SyncError):
        config.str_value(settings, "missing_key")
    with pytest.raises(core.SyncError):
        config.int_value(settings, "timeout")  # a string, not an integer


def test_repo_config_is_located_and_complete() -> None:
    """The real repo layout: config/default.yml next to the project root."""
    settings = config.load_settings(config.config_dir())
    for key in ("eca_config_path", "provider", "base_url", "state_path", "timeout"):
        assert key in settings
    assert config.str_value(settings, "base_url") == "https://api.inco.ai"
