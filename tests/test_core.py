# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Guillaume Marceau
from __future__ import annotations

import email.message
import http.client
import json
import os
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import IO, cast

import pytest

from inco_sync import core

CATALOG_PAYLOAD: object = {
    "object": "list",
    "data": [
        {
            "id": "glm-5.3",
            "object": "model",
            "name": "GLM 5.3",
            "mode": "standard",
            "context_length": 1048576,
            "pricing": {"input": 1.4, "cached_input": 0.26, "output": 4.4},
            "reasoning": {
                "modes": {"supported": ["enabled"], "default": "enabled"},
                "efforts": {"supported": ["low", "high", "max"], "default": "max"},
            },
        },
        {
            "id": "kimi-k3.1-pro:fast",
            "name": "Kimi K3.1 Pro (Fast)",
            "mode": "fast",
            "context_length": 1048576,
            "pricing": {"input": 4.0, "cached_input": 0.2, "output": 20.0},
            "reasoning": {"efforts": {"supported": ["low", "high", "max"]}},
        },
    ],
}


def write_config(tmp_path: Path, models: dict[str, object]) -> Path:
    config: object = {
        "providers": {"inco": {"api": "openai-chat", "models": models}},
        "defaultModel": "inco/glm-5.3",
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return path


def test_parse_catalog() -> None:
    models = core.parse_catalog(CATALOG_PAYLOAD)
    assert [model.id for model in models] == ["glm-5.3", "kimi-k3.1-pro:fast"]
    glm = models[0]
    assert glm.display_name == "GLM 5.3"
    assert glm.mode == "standard"
    assert glm.context_length == 1048576
    assert glm.input_price == 1.4
    assert glm.cached_input_price == 0.26
    assert glm.output_price == 4.4
    assert glm.efforts == ("low", "high", "max")
    assert glm.price_label() == "$1.40/$4.40/1M"
    assert models[1].mode == "fast"


def test_parse_catalog_rejects_bad_payloads() -> None:
    for bad in ("[]", '{"nope": 1}', '{"data": []}'):
        with pytest.raises(core.SyncError):
            core.parse_catalog(json.loads(bad))


def test_parse_catalog_rejects_invalid_entries() -> None:
    missing_id: object = {
        "data": [{"name": "X", "mode": "standard", "context_length": 8, "pricing": {}}]
    }
    with pytest.raises(core.SyncError):
        core.parse_catalog(missing_id)
    bad_price: object = {
        "data": [
            {
                "id": "x",
                "name": "X",
                "mode": "standard",
                "context_length": 8,
                "pricing": {"input": {"deep": "dict"}},
            }
        ]
    }
    with pytest.raises(core.SyncError):
        core.parse_catalog(bad_price)
    bad_efforts: object = {
        "data": [
            {
                "id": "x",
                "name": "X",
                "mode": "standard",
                "context_length": 8,
                "reasoning": {"efforts": {"supported": 3}},
            }
        ]
    }
    with pytest.raises(core.SyncError):
        core.parse_catalog(bad_efforts)


def test_parse_catalog_rejects_constraint_violations() -> None:
    empty_id: object = {
        "data": [{"id": "", "name": "X", "mode": "standard", "context_length": 8, "pricing": {}}]
    }
    with pytest.raises(core.SyncError):
        core.parse_catalog(empty_id)
    negative_price: object = {
        "data": [
            {
                "id": "x",
                "name": "X",
                "mode": "standard",
                "context_length": 8,
                "pricing": {"input": -1.0},
            }
        ]
    }
    with pytest.raises(core.SyncError):
        core.parse_catalog(negative_price)
    zero_context: object = {
        "data": [{"id": "x", "name": "X", "mode": "standard", "context_length": 0, "pricing": {}}]
    }
    with pytest.raises(core.SyncError):
        core.parse_catalog(zero_context)


def test_parse_catalog_rejects_duplicate_ids() -> None:
    entry: object = {
        "id": "x",
        "name": "X",
        "mode": "standard",
        "context_length": 8,
        "pricing": {"input": 1.0},
    }
    payload: object = {"data": [entry, entry]}
    with pytest.raises(core.SyncError):
        core.parse_catalog(payload)


def test_parse_catalog_rejects_renamed_price_key() -> None:
    """A price-key rename by Inco must raise, not silently yield None prices."""
    renamed: object = {
        "data": [
            {
                "id": "x",
                "name": "X",
                "mode": "standard",
                "context_length": 8,
                "pricing": {"prompt_tokens": 1.0},
            }
        ]
    }
    with pytest.raises(core.SyncError):
        core.parse_catalog(renamed)


def test_parse_catalog_accepts_integer_json_prices() -> None:
    """JSON numbers without a decimal point arrive as ints; they are prices too."""
    payload: object = {
        "data": [
            {
                "id": "x",
                "name": "X",
                "mode": "standard",
                "context_length": 8,
                "pricing": {"input": 1, "output": 2},
            }
        ]
    }
    model = core.parse_catalog(payload)[0]
    assert model.input_price == 1.0
    assert model.output_price == 2.0
    assert model.price_label() == "$1.00/$2.00/1M"


def test_fmt_price_shows_sub_cent_digits() -> None:
    """Two decimals when they denote the price exactly; three when sub-cent
    digits would be lost, so a detected change is never rendered as a
    non-change ("input $0.26 -> $0.26")."""
    assert core.fmt_price(None) == "?"
    assert core.fmt_price(0.0) == "$0.00"
    assert core.fmt_price(1.4) == "$1.40"
    assert core.fmt_price(0.26) == "$0.26"
    assert core.fmt_price(20.0) == "$20.00"
    assert core.fmt_price(0.261) == "$0.261"
    assert core.fmt_price(0.264) == "$0.264"


def test_price_label_renders_sub_cent_prices() -> None:
    model = core.CatalogModel(
        id="x",
        name="X",
        mode="standard",
        context_length=8,
        pricing=core.Pricing(input=0.261, output=0.264),
    )
    assert model.price_label() == "$0.261/$0.264/1M"
    missing_output = core.CatalogModel(
        id="x", name="X", mode="standard", context_length=8, pricing=core.Pricing(input=0.261)
    )
    assert missing_output.price_label() == "?"


def test_null_and_missing_efforts_share_the_empty_encoding() -> None:
    base: dict[str, object] = {
        "id": "x",
        "name": "X",
        "mode": "standard",
        "context_length": 8,
        "pricing": {},
    }
    null_efforts = {**base, "reasoning": {"efforts": None}}
    model = core.parse_catalog({"data": [null_efforts]})[0]
    assert model.efforts == ()
    assert model.reasoning.efforts.supported == ()
    missing_reasoning = core.parse_catalog({"data": [dict(base)]})[0]
    assert missing_reasoning.efforts == ()
    assert missing_reasoning.reasoning.efforts.supported == ()
    assert model.model_dump(mode="json")["reasoning"] == {"efforts": {"supported": []}}


def test_load_entries_alias_and_settings() -> None:
    config: object = {
        "providers": {
            "inco": {
                "models": {
                    "glm-5.3": {
                        "modelName": "glm-5.3",
                        "variants": {"low": {"reasoning_effort": "low"}},
                    },
                    "aliased": {"modelName": "glm-5.3-flash:fast"},
                    "bare": {},
                }
            }
        }
    }
    entries = core.load_entries(config, "inco")
    assert [(entry.key, entry.model_name) for entry in entries] == [
        ("glm-5.3", "glm-5.3"),
        ("aliased", "glm-5.3-flash:fast"),
        ("bare", "bare"),
    ]
    settings = entries[0].settings["variants"]
    assert isinstance(settings, dict)
    assert settings["low"] == {"reasoning_effort": "low"}


def test_diff() -> None:
    catalog = core.parse_catalog(CATALOG_PAYLOAD)
    entries = [
        core.ConfigEntry(key="glm-5.3", model_name="glm-5.3", settings={}),
        core.ConfigEntry(key="old", model_name="glm-5.3:fast", settings={}),
    ]
    drift = core.diff(entries, catalog)
    assert [entry.key for entry in drift.dead] == ["old"]
    assert [model.id for model in drift.missing] == ["kimi-k3.1-pro:fast"]
    assert [entry.key for entry in drift.live] == ["glm-5.3"]
    assert not drift.clean
    assert core.diff(entries[:1], catalog).clean


def test_apply_fix_preserves_settings_and_writes_backup(tmp_path: Path) -> None:
    models: dict[str, object] = {
        "glm-5.3": {
            "modelName": "glm-5.3",
            "variants": {"low": {"reasoning_effort": "low"}},
        },
        "glm-5.3:fast": {"modelName": "glm-5.3:fast"},
    }
    path = write_config(tmp_path, models)
    original = path.read_text(encoding="utf-8")
    catalog = core.parse_catalog(CATALOG_PAYLOAD)

    drift = core.diff(core.load_entries(core.load_config(path), "inco"), catalog)
    plan = core.plan_fix(drift)
    backup = core.apply_fix(path, "inco", plan)

    assert backup.exists()
    assert backup.read_text(encoding="utf-8") == original

    new_config = core.load_config(path)
    after = core.load_entries(new_config, "inco")
    assert [entry.key for entry in after] == ["glm-5.3", "kimi-k3.1-pro:fast"]
    assert after[0].model_name == "glm-5.3"
    settings = after[0].settings["variants"]
    assert isinstance(settings, dict)
    assert settings["low"] == {"reasoning_effort": "low"}
    assert after[1].model_name == "kimi-k3.1-pro:fast"
    assert after[1].settings == {"modelName": "kimi-k3.1-pro:fast"}
    assert new_config["defaultModel"] == "inco/glm-5.3"

    # applying again is a no-op
    drift_again = core.diff(after, catalog)
    assert core.plan_fix(drift_again).empty


def test_plan_fix_without_additions() -> None:
    catalog = core.parse_catalog(CATALOG_PAYLOAD)
    entries = [core.ConfigEntry(key="old", model_name="glm-5.3:fast", settings={})]
    drift = core.diff(entries, catalog)
    plan = core.plan_fix(drift, add_missing=False)
    assert [entry.key for entry in plan.removals] == ["old"]
    assert plan.additions == ()


def test_apply_plan_returns_new_config_without_mutating_input() -> None:
    """apply_plan is pure: the input config dict is left untouched."""
    config: dict[str, object] = {
        "providers": {
            "inco": {
                "models": {
                    "old": {"modelName": "glm-5.3:fast"},
                    "glm-5.3": {
                        "modelName": "glm-5.3",
                        "variants": {"low": {"reasoning_effort": "low"}},
                    },
                }
            }
        },
        "defaultModel": "inco/glm-5.3",
    }
    catalog = core.parse_catalog(CATALOG_PAYLOAD)
    plan = core.plan_fix(core.diff(core.load_entries(config, "inco"), catalog))
    before = json.dumps(config, sort_keys=True)

    new = core.apply_plan(config, "inco", plan)

    assert json.dumps(config, sort_keys=True) == before
    assert new is not config
    assert [entry.key for entry in core.load_entries(new, "inco")] == [
        "glm-5.3",
        "kimi-k3.1-pro:fast",
    ]
    assert new["defaultModel"] == "inco/glm-5.3"
    # the input still drifts; the new config does not
    assert not core.plan_fix(core.diff(core.load_entries(config, "inco"), catalog)).empty
    assert core.plan_fix(core.diff(core.load_entries(new, "inco"), catalog)).empty


def test_apply_fix_adds_missing_model_under_colliding_aliased_key(tmp_path: Path) -> None:
    """Regression (cq3/fd6): an entry whose KEY equals a catalog id but whose
    modelName differs must not make fix skip the addition forever."""
    models: dict[str, object] = {"kimi-k3.1-pro:fast": {"modelName": "glm-5.3"}}
    path = write_config(tmp_path, models)
    catalog = core.parse_catalog(CATALOG_PAYLOAD)

    drift = core.diff(core.load_entries(core.load_config(path), "inco"), catalog)
    plan = core.plan_fix(drift)
    assert plan.removals == ()
    assert [model.id for model in plan.additions] == ["kimi-k3.1-pro:fast"]

    backup = core.apply_fix(path, "inco", plan)

    entries = core.load_entries(core.load_config(path), "inco")
    after = {entry.key: entry for entry in entries}
    # the aliased live entry survives untouched
    assert after["kimi-k3.1-pro:fast"].model_name == "glm-5.3"
    # the genuinely missing model is really written, under a fresh key
    fresh = after["kimi-k3.1-pro:fast-1"]
    assert fresh.model_name == "kimi-k3.1-pro:fast"
    assert fresh.settings == {"modelName": "kimi-k3.1-pro:fast"}
    # no infinite skip: a single fix resolves the drift
    assert core.plan_fix(core.diff(entries, catalog)).empty
    assert backup.exists()


def test_apply_fix_same_second_backups_stay_distinct(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two fix runs in one second must not clobber the earlier backup (cq2/ts8)."""

    class FrozenDatetime:
        """Stand-in for core.datetime: every now() lands in the same second."""

        @classmethod
        def now(cls, tz: object = None) -> datetime:
            return datetime(2026, 1, 1, 12, 0, 0)

    monkeypatch.setattr(core, "datetime", FrozenDatetime)

    catalog = core.parse_catalog(CATALOG_PAYLOAD)
    path = write_config(tmp_path, {"old": {"modelName": "glm-5.3:fast"}})
    original = path.read_text(encoding="utf-8")

    def fix() -> Path:
        drift = core.diff(core.load_entries(core.load_config(path), "inco"), catalog)
        return core.apply_fix(path, "inco", core.plan_fix(drift))

    backup1 = fix()
    assert backup1.name == "config.json.bak-20260101T120000"
    assert backup1.read_text(encoding="utf-8") == original

    write_config(tmp_path, {"old": {"modelName": "glm-5.3:fast"}})  # re-create the drift
    backup2 = fix()

    assert backup2.name == "config.json.bak-20260101T120000-1"
    assert backup1 != backup2
    assert backup1.exists() and backup2.exists()
    assert backup1.read_text(encoding="utf-8") == original
    assert backup2.read_text(encoding="utf-8") == original


def test_apply_fix_wraps_write_errors_and_leaves_no_tmp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failing atomic write raises SyncError, leaves the config untouched and
    no orphan tmp file behind (cq4)."""

    def failing_replace(src: object, dst: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", failing_replace)
    path = write_config(tmp_path, {"old": {"modelName": "glm-5.3:fast"}})
    original = path.read_text(encoding="utf-8")
    catalog = core.parse_catalog(CATALOG_PAYLOAD)
    plan = core.plan_fix(core.diff(core.load_entries(core.load_config(path), "inco"), catalog))

    with pytest.raises(core.SyncError):
        core.apply_fix(path, "inco", plan)

    assert path.read_text(encoding="utf-8") == original
    assert list(tmp_path.glob("*.tmp-*")) == []


def test_apply_fix_read_only_dir_raises_sync_error(tmp_path: Path) -> None:
    """A read-only config directory surfaces as SyncError, not a traceback (cq4)."""
    path = write_config(tmp_path, {"old": {"modelName": "glm-5.3:fast"}})
    original = path.read_text(encoding="utf-8")
    catalog = core.parse_catalog(CATALOG_PAYLOAD)
    plan = core.plan_fix(core.diff(core.load_entries(core.load_config(path), "inco"), catalog))

    tmp_path.chmod(0o555)
    try:
        with pytest.raises(core.SyncError):
            core.apply_fix(path, "inco", plan)
    finally:
        tmp_path.chmod(0o755)

    assert path.read_text(encoding="utf-8") == original
    assert list(tmp_path.glob("*.tmp-*")) == []


def test_resolve_api_key_file_ref(tmp_path: Path) -> None:
    key_file = tmp_path / "inco.key"
    key_file.write_text("sk-inco-test\n", encoding="utf-8")
    config: object = {
        "providers": {"inco": {"key": f"${{file:{key_file}}}", "models": {}}}
    }
    assert core.resolve_api_key(config, "inco") == "sk-inco-test"


def test_resolve_api_key_plain_and_missing() -> None:
    config: object = {"providers": {"inco": {"key": "sk-plain", "models": {}}}}
    assert core.resolve_api_key(config, "inco") == "sk-plain"
    empty: object = {"providers": {"inco": {"models": {}}}}
    assert core.resolve_api_key(empty, "inco") is None


def test_urls() -> None:
    assert core.catalog_url("https://api.inco.ai") == "https://api.inco.ai/v1/models"
    assert core.catalog_url("https://api.inco.ai/v1/") == "https://api.inco.ai/v1/models"
    assert core.chat_url("https://api.inco.ai") == "https://api.inco.ai/v1/chat/completions"
    assert core.chat_url("https://api.inco.ai/v1") == "https://api.inco.ai/v1/chat/completions"


@pytest.mark.parametrize(
    "error",
    [
        TimeoutError("read timed out"),
        ConnectionResetError("connection reset by peer"),
        http.client.IncompleteRead(b"truncated body"),
    ],
)
def test_fetch_catalog_wraps_read_phase_errors(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    """Read-phase escapes (cq1) must surface as SyncError, not raw tracebacks
    whose exit code 1 collides with EXIT_DRIFT."""

    class BrokenResponse:
        status = 200

        def read(self) -> bytes:
            raise error

        def __enter__(self) -> BrokenResponse:
            return self

        def __exit__(self, *exc_info: object) -> None:
            return None

    def fake_urlopen(request: object, timeout: object = None) -> BrokenResponse:
        return BrokenResponse()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(core.SyncError, match="request to"):
        core.fetch_catalog("https://api.inco.ai", None, 1.0)


def test_fetch_catalog_http_error_body_unreadable(monkeypatch: pytest.MonkeyPatch) -> None:
    """An HTTPError whose body cannot be read still yields SyncError, not a
    traceback raised out of the error handler itself (cq1)."""

    class BrokenBody:
        def read(self) -> bytes:
            raise ConnectionResetError("reset while reading error body")

        def close(self) -> None:
            return None

    def fake_urlopen(request: object, timeout: object = None) -> object:
        raise urllib.error.HTTPError(
            "https://api.inco.ai/v1/models",
            502,
            "Bad Gateway",
            email.message.Message(),
            cast(IO[bytes], BrokenBody()),
        )

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(core.SyncError, match="HTTP 502"):
        core.fetch_catalog("https://api.inco.ai", None, 1.0)


def test_catalog_changes() -> None:
    old = [
        core.CatalogModel(
            id="a",
            name="A",
            mode="standard",
            context_length=8,
            pricing=core.Pricing(input=1.0, output=2.0),
        ),
        core.CatalogModel(
            id="gone",
            name="G",
            mode="standard",
            context_length=8,
            pricing=core.Pricing(input=1.0, output=2.0),
        ),
    ]
    new = [
        core.CatalogModel(
            id="a",
            name="A",
            mode="standard",
            context_length=8,
            pricing=core.Pricing(input=1.5, output=2.0),
        ),
        core.CatalogModel(
            id="b",
            name="B",
            mode="fast",
            context_length=8,
            pricing=core.Pricing(input=0.1, output=0.2),
        ),
    ]
    change = core.catalog_changes(old, new)
    assert change is not None
    assert [model.id for model in change.added] == ["b"]
    assert change.removed == ("gone",)
    assert [
        (c.id, c.input_before, c.output_before, c.input_after, c.output_after)
        for c in change.price_changes
    ] == [("a", 1.0, 2.0, 1.5, 2.0)]
    assert core.catalog_changes(None, new) is None


def test_state_roundtrip(tmp_path: Path) -> None:
    state = tmp_path / "catalog.json"
    catalog = core.parse_catalog(CATALOG_PAYLOAD)
    core.save_state(state, catalog)
    loaded = core.load_state(state)
    assert loaded is not None
    assert loaded.models == tuple(catalog)
    assert loaded.fetched_at.tzinfo is not None
    assert core.load_state(tmp_path / "missing.json") is None
    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("not json", encoding="utf-8")
    assert core.load_state(corrupt) is None


def test_save_state_write_failure_keeps_previous_state_intact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed save leaves the previous state complete, never a torn file (cq6)."""
    state = tmp_path / "catalog.json"
    catalog = core.parse_catalog(CATALOG_PAYLOAD)
    core.save_state(state, catalog)
    before = state.read_text(encoding="utf-8")

    def failing_replace(src: object, dst: object) -> None:
        raise OSError("disk full")

    with monkeypatch.context() as patched:
        patched.setattr(os, "replace", failing_replace)
        with pytest.raises(core.SyncError):
            core.save_state(state, catalog)

    assert state.read_text(encoding="utf-8") == before
    assert list(tmp_path.glob("*.tmp-*")) == []
    # recovery: the next save works once the filesystem recovers
    core.save_state(state, catalog)
    loaded = core.load_state(state)
    assert loaded is not None
    assert loaded.models == tuple(catalog)


def test_save_state_unwritable_parent_raises_sync_error(tmp_path: Path) -> None:
    """mkdir/write failures in save_state surface as SyncError, not tracebacks (cq4)."""
    blocker = tmp_path / "blocker"
    blocker.write_text("in the way", encoding="utf-8")
    state = blocker / "catalog.json"
    catalog = core.parse_catalog(CATALOG_PAYLOAD)

    with pytest.raises(core.SyncError):
        core.save_state(state, catalog)

    assert list(tmp_path.rglob("*.tmp-*")) == []


def test_load_state_accepts_legacy_string_timestamp(tmp_path: Path) -> None:
    """Older state files stored fetched_at as a naive ISO string."""
    legacy = tmp_path / "legacy.json"
    legacy.write_text(
        json.dumps({"fetched_at": "2026-11-29T12:34:56", "models": []}), encoding="utf-8"
    )
    loaded = core.load_state(legacy)
    assert loaded is not None
    assert loaded.fetched_at.tzinfo is not None


def test_load_state_rejects_garbage_timestamp(tmp_path: Path) -> None:
    """A garbage timestamp fails validation: first-run semantics (no changes)."""
    garbage = tmp_path / "garbage.json"
    garbage.write_text(
        json.dumps({"fetched_at": "yesterday, roughly", "models": []}), encoding="utf-8"
    )
    assert core.load_state(garbage) is None
