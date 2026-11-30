# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Guillaume Marceau
"""The settings schema, loaded from config/ by misty-config."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Settings(BaseModel):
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
