# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Guillaume Marceau
"""The Settings schema. Layering and ${VAR} substitution are misty-config's, tested there."""

from __future__ import annotations

from pathlib import Path

import misty_config
import pytest

from inco_sync import cli
from inco_sync.config import Settings

DEFAULTS = (
    "eca_config_path: ~/.config/eca/config.json\n"
    "provider: inco\n"
    "base_url: https://api.inco.ai\n"
    "state_path: ~/.cache/inco-sync/catalog.json\n"
    "timeout: 30\n"
)


def load_with_local(tmp_path: Path, local: str) -> Settings:
    (tmp_path / "default.yml").write_text(DEFAULTS, encoding="utf-8")
    (tmp_path / "local.yml").write_text(local, encoding="utf-8")
    return misty_config.load(tmp_path, Settings)


def test_local_yml_overrides_default_yml(tmp_path: Path) -> None:
    settings = load_with_local(tmp_path, "provider: other\n")
    assert settings.provider == "other"
    assert settings.timeout == 30


@pytest.mark.parametrize(
    "local",
    [
        "provider: 3\n",  # wrong type
        "timeout: abc\n",  # wrong type
        "timeout: 0\n",  # not > 0
        "provider: ''\n",  # empty
        "statepath: /tmp/x.json\n",  # typo'd key
    ],
)
def test_invalid_settings_raise(tmp_path: Path, local: str) -> None:
    with pytest.raises(misty_config.ConfigError):
        load_with_local(tmp_path, local)


def test_paths_expand_home_and_absolute_stay_absolute(tmp_path: Path) -> None:
    settings = load_with_local(tmp_path, "state_path: /tmp/local-state.json\n")
    assert settings.eca_config_path == Path.home() / ".config" / "eca" / "config.json"
    assert settings.state_path == Path("/tmp/local-state.json")


def test_repo_config_is_located_and_valid() -> None:
    """The real repo layout: config/default.yml found by walking up from the package."""
    settings = misty_config.load(misty_config.find_config_dir(cli.__file__), Settings)
    assert settings.base_url == "https://api.inco.ai"
    assert settings.provider == "inco"
    assert settings.timeout == 30
