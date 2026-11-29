# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Guillaume Marceau
from __future__ import annotations

import json
from pathlib import Path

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
