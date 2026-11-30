# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Guillaume Marceau
"""CLI-level tests: the real plumbum command tree, driven via sys.argv and capsys.

The network is faked at the public seams only — core.fetch_catalog and
core.ping — so the tests exercise the whole CLI: flag parsing, resolution
precedence, reports, prompts, and exit codes. No private of core (such as
_http_json) is ever patched. Every test passes --config (and --state where
the command takes it), so nothing touches the real ECA config or cache.
"""

from __future__ import annotations

import builtins
import json
import sys
from pathlib import Path

import misty_config
import pytest

from inco_sync import __version__, cli, core
from inco_sync.config import Settings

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


def catalog() -> list[core.CatalogModel]:
    return core.parse_catalog(CATALOG_PAYLOAD)


def catalog_with_input_price(price: float) -> list[core.CatalogModel]:
    """The glm-5.3 catalog entry carrying a given sub-cent input price.

    Sub-cent prices are realistic (the live catalog lists a 0.26 cached_input),
    and the change oracle compares exact floats, so a 0.261 -> 0.264 change is
    really detected and must not render as "$0.26 -> $0.26".
    """
    return [
        core.CatalogModel(
            id="glm-5.3",
            name="GLM 5.3",
            mode="standard",
            context_length=1048576,
            pricing=core.Pricing(input=price, cached_input=0.26, output=4.4),
        )
    ]


class FakeFetch:
    """Stands in for core.fetch_catalog: records its calls, returns a canned catalog."""

    def __init__(self, models: list[core.CatalogModel]) -> None:
        self.models = models
        self.calls: list[tuple[str, str | None, float]] = []

    def __call__(
        self, base_url: str, api_key: str | None, timeout: float
    ) -> list[core.CatalogModel]:
        self.calls.append((base_url, api_key, timeout))
        return self.models


class FakePing:
    """Stands in for core.ping: records its calls, returns canned results."""

    def __init__(self, results: dict[str, core.PingResult]) -> None:
        self.results = results
        self.calls: list[tuple[str, str | None, str, float]] = []

    def __call__(
        self, base_url: str, api_key: str | None, model: str, timeout: float
    ) -> core.PingResult:
        self.calls.append((base_url, api_key, model, timeout))
        return self.results[model]


def ping_result(ok: bool) -> core.PingResult:
    return core.PingResult(
        model="",
        ok=ok,
        status=200 if ok else 404,
        latency_ms=12 if ok else 3,
        detail="" if ok else "gone",
    )


def write_eca_config(
    tmp_path: Path, models: dict[str, object], key: str | None = None
) -> Path:
    """Write a minimal ECA config.json with provider 'inco' and the given models."""
    provider: dict[str, object] = {"api": "openai-chat", "models": models}
    if key is not None:
        provider["key"] = key
    payload: object = {"providers": {"inco": provider}, "defaultModel": "inco/glm-5.3"}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def run_cli(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], *args: str
) -> int:
    """Run inco-sync with the given arguments; return the exit code."""
    monkeypatch.setattr(sys, "argv", ["inco-sync", *args])
    with pytest.raises(SystemExit) as caught:
        cli.main()
    code = caught.value.code
    assert isinstance(code, int), f"unexpected exit code {code!r}"
    return code


def _input_yes(prompt: object = "") -> str:
    return "y"


def _input_no(prompt: object = "") -> str:
    return "n"


def _input_eof(prompt: object = "") -> str:
    raise EOFError


def test_version_flag_prints_the_package_version(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    code = run_cli(monkeypatch, capsys, "--version")
    assert code == 0
    assert __version__ in capsys.readouterr().out


# --- check ---


def test_check_clean_exit_zero(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    fetch = FakeFetch(catalog())
    monkeypatch.setattr(core, "fetch_catalog", fetch)
    config_path = write_eca_config(tmp_path, {"glm-5.3": {"modelName": "glm-5.3"}})
    state_path = tmp_path / "state.json"

    code = run_cli(
        monkeypatch, capsys, "check", "--config", str(config_path), "--state", str(state_path)
    )

    assert code == 0
    out = capsys.readouterr().out
    assert "(public)" in out
    assert "1/1 configured entries live" in out
    assert fetch.calls == [("https://api.inco.ai", None, 30)]
    assert state_path.exists()


def test_check_dead_entries_exit_one(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    fetch = FakeFetch(catalog())
    monkeypatch.setattr(core, "fetch_catalog", fetch)
    models: dict[str, object] = {
        "glm-5.3": {"modelName": "glm-5.3"},
        "retired-model": {"modelName": "retired-model"},
    }
    config_path = write_eca_config(tmp_path, models)
    state_path = tmp_path / "state.json"

    code = run_cli(
        monkeypatch, capsys, "check", "--config", str(config_path), "--state", str(state_path)
    )

    assert code == 1
    out = capsys.readouterr().out
    assert "dead entries" in out
    assert "x retired-model" in out
    assert "1/2 configured entries live" in out


def test_check_json_uses_the_unified_model_projection(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    fetch = FakeFetch(catalog())
    monkeypatch.setattr(core, "fetch_catalog", fetch)
    config_path = write_eca_config(tmp_path, {"glm-5.3": {"modelName": "glm-5.3"}})
    state_path = tmp_path / "state.json"

    code = run_cli(
        monkeypatch,
        capsys,
        "check",
        "--json",
        "--config",
        str(config_path),
        "--state",
        str(state_path),
        "--api-key",
        "sk-from-flag",
    )

    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["catalog_count"] == 2
    assert payload["key_scoped"] is True
    assert payload["live"] == ["glm-5.3"]
    assert payload["dead"] == []
    missing = payload["missing"]
    assert [model["id"] for model in missing] == ["kimi-k3.1-pro:fast"]
    # the unified projection: the nested API shape catalog --json emits, not flat keys
    assert missing[0]["pricing"] == {"input": 4.0, "cached_input": 0.2, "output": 20.0}
    assert "input_price" not in missing[0]
    assert payload["changes_since_last"] is None


def test_check_reports_changes_since_previous_state(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    config_path = write_eca_config(tmp_path, {"glm-5.3": {"modelName": "glm-5.3"}})
    state_path = tmp_path / "state.json"
    monkeypatch.setattr(core, "fetch_catalog", FakeFetch(catalog()[:1]))
    run_cli(
        monkeypatch, capsys, "check", "--config", str(config_path), "--state", str(state_path)
    )
    capsys.readouterr()  # discard the first report

    monkeypatch.setattr(core, "fetch_catalog", FakeFetch(catalog()))
    code = run_cli(
        monkeypatch,
        capsys,
        "check",
        "--json",
        "--config",
        str(config_path),
        "--state",
        str(state_path),
    )

    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    changes = payload["changes_since_last"]
    assert changes["added"] == ["kimi-k3.1-pro:fast"]
    assert changes["removed"] == []
    assert changes["price_changes"] == []


def test_check_renders_sub_cent_price_changes_visibly(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """A detected sub-cent change must not print as a non-change: the human
    report shows enough digits to tell $0.261 from $0.264 (fd9/dm3)."""
    config_path = write_eca_config(tmp_path, {"glm-5.3": {"modelName": "glm-5.3"}})
    state_path = tmp_path / "state.json"
    monkeypatch.setattr(core, "fetch_catalog", FakeFetch(catalog_with_input_price(0.261)))
    run_cli(monkeypatch, capsys, "check", "--config", str(config_path), "--state", str(state_path))
    capsys.readouterr()  # discard the first report

    monkeypatch.setattr(core, "fetch_catalog", FakeFetch(catalog_with_input_price(0.264)))
    code = run_cli(
        monkeypatch, capsys, "check", "--config", str(config_path), "--state", str(state_path)
    )

    assert code == 0
    out = capsys.readouterr().out
    assert "input $0.261 -> $0.264" in out
    assert "input $0.26 -> $0.26" not in out


def test_check_json_keeps_raw_float_prices(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """--json carries price changes as raw floats; display formatting stays out of it."""
    config_path = write_eca_config(tmp_path, {"glm-5.3": {"modelName": "glm-5.3"}})
    state_path = tmp_path / "state.json"
    monkeypatch.setattr(core, "fetch_catalog", FakeFetch(catalog_with_input_price(0.261)))
    run_cli(monkeypatch, capsys, "check", "--config", str(config_path), "--state", str(state_path))
    capsys.readouterr()

    monkeypatch.setattr(core, "fetch_catalog", FakeFetch(catalog_with_input_price(0.264)))
    code = run_cli(
        monkeypatch,
        capsys,
        "check",
        "--json",
        "--config",
        str(config_path),
        "--state",
        str(state_path),
    )

    assert code == 0
    changes = json.loads(capsys.readouterr().out)["changes_since_last"]
    assert changes["price_changes"] == [
        {
            "id": "glm-5.3",
            "input_before": 0.261,
            "output_before": 4.4,
            "input_after": 0.264,
            "output_after": 4.4,
        }
    ]


# --- fix ---


def test_fix_applies_plan_after_yes_prompt(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    monkeypatch.setattr(core, "fetch_catalog", FakeFetch(catalog()))
    config_path = write_eca_config(tmp_path, {"retired-model": {"modelName": "retired-model"}})
    monkeypatch.setattr(builtins, "input", _input_yes)

    code = run_cli(
        monkeypatch,
        capsys,
        "fix",
        "--config",
        str(config_path),
        "--state",
        str(tmp_path / "state.json"),
    )

    assert code == 0
    assert "rewrote" in capsys.readouterr().out
    after = core.load_entries(core.load_config(config_path), "inco")
    assert [entry.key for entry in after] == ["glm-5.3", "kimi-k3.1-pro:fast"]


def test_fix_abort_on_no_answer(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    monkeypatch.setattr(core, "fetch_catalog", FakeFetch(catalog()))
    config_path = write_eca_config(tmp_path, {"retired-model": {"modelName": "retired-model"}})
    original = config_path.read_text(encoding="utf-8")
    monkeypatch.setattr(builtins, "input", _input_no)

    code = run_cli(
        monkeypatch,
        capsys,
        "fix",
        "--config",
        str(config_path),
        "--state",
        str(tmp_path / "state.json"),
    )

    assert code == 1
    out = capsys.readouterr().out
    assert "aborted: config left unchanged" in out
    assert config_path.read_text(encoding="utf-8") == original


def test_fix_abort_on_eof(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    monkeypatch.setattr(core, "fetch_catalog", FakeFetch(catalog()))
    config_path = write_eca_config(tmp_path, {"retired-model": {"modelName": "retired-model"}})
    original = config_path.read_text(encoding="utf-8")
    monkeypatch.setattr(builtins, "input", _input_eof)

    code = run_cli(
        monkeypatch,
        capsys,
        "fix",
        "--config",
        str(config_path),
        "--state",
        str(tmp_path / "state.json"),
    )

    assert code == 1
    out = capsys.readouterr().out
    assert "aborted: config left unchanged" in out
    assert config_path.read_text(encoding="utf-8") == original


def test_fix_dry_run_writes_nothing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    monkeypatch.setattr(core, "fetch_catalog", FakeFetch(catalog()))
    config_path = write_eca_config(tmp_path, {"retired-model": {"modelName": "retired-model"}})
    original = config_path.read_text(encoding="utf-8")
    state_path = tmp_path / "state.json"

    code = run_cli(
        monkeypatch, capsys, "fix", "--dry-run", "--config", str(config_path), "--state", str(state_path)
    )

    assert code == 0
    out = capsys.readouterr().out
    assert "dry run: nothing written" in out
    assert config_path.read_text(encoding="utf-8") == original
    # the config rewrite is the only write a dry run skips: the state snapshot
    # is still kept, and no backup exists
    assert sorted(path.name for path in tmp_path.iterdir()) == ["config.json", "state.json"]


def test_fix_no_add_removes_only(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    monkeypatch.setattr(core, "fetch_catalog", FakeFetch(catalog()))
    models: dict[str, object] = {
        "glm-5.3": {"modelName": "glm-5.3"},
        "retired-model": {"modelName": "retired-model"},
    }
    config_path = write_eca_config(tmp_path, models)

    code = run_cli(
        monkeypatch,
        capsys,
        "fix",
        "--yes",
        "--no-add",
        "--config",
        str(config_path),
        "--state",
        str(tmp_path / "state.json"),
    )

    assert code == 0
    after = core.load_entries(core.load_config(config_path), "inco")
    assert [entry.key for entry in after] == ["glm-5.3"]


# --- ping ---


def test_ping_without_api_key_fails_cleanly(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    config_path = write_eca_config(tmp_path, {"glm-5.3": {"modelName": "glm-5.3"}})

    code = run_cli(monkeypatch, capsys, "ping", "--config", str(config_path))

    assert code == 2
    assert "no API key resolved" in capsys.readouterr().err


def test_ping_exit_code_reflects_failures(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    models: dict[str, object] = {
        "glm-5.3": {"modelName": "glm-5.3"},
        "retired-model": {"modelName": "retired-model"},
    }
    config_path = write_eca_config(tmp_path, models, key="sk-from-config")
    fake = FakePing({"glm-5.3": ping_result(True), "retired-model": ping_result(False)})
    monkeypatch.setattr(core, "ping", fake)

    code = run_cli(
        monkeypatch, capsys, "ping", "--config", str(config_path), "--timeout", "7"
    )

    assert code == 1
    out = capsys.readouterr().out
    assert "OK" in out
    assert "FAIL" in out
    # every ping gets the timeout resolved once, up front
    assert fake.calls == [
        ("https://api.inco.ai", "sk-from-config", "glm-5.3", 7),
        ("https://api.inco.ai", "sk-from-config", "retired-model", 7),
    ]


def test_settings_are_loaded_once_per_command(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    models: dict[str, object] = {
        "glm-5.3": {"modelName": "glm-5.3"},
        "retired-model": {"modelName": "retired-model"},
    }
    config_path = write_eca_config(tmp_path, models, key="sk-from-config")
    real_load = misty_config.load
    loads: list[Path] = []

    def counting_load(directory: Path, model: type[Settings]) -> Settings:
        loads.append(directory)
        return real_load(directory, model)

    monkeypatch.setattr(misty_config, "load", counting_load)
    monkeypatch.setattr(
        core, "ping", FakePing({"glm-5.3": ping_result(True), "retired-model": ping_result(False)})
    )

    code = run_cli(monkeypatch, capsys, "ping", "--config", str(config_path))

    assert code == 1  # one of the two pings failed
    assert len(loads) == 1


# --- catalog ---


def test_catalog_json_lenient_without_eca_config(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    fetch = FakeFetch(catalog())
    monkeypatch.setattr(core, "fetch_catalog", fetch)

    code = run_cli(
        monkeypatch,
        capsys,
        "catalog",
        "--json",
        "--config",
        str(tmp_path / "missing.json"),
        "--api-key",
        "sk-from-flag",
    )

    assert code == 0
    assert fetch.calls == [("https://api.inco.ai", "sk-from-flag", 30)]
    payload = json.loads(capsys.readouterr().out)
    assert [model["id"] for model in payload] == ["glm-5.3", "kimi-k3.1-pro:fast"]
    # the same projection check --json uses: nested API shape, not flat keys
    assert payload[0]["pricing"]["input"] == 1.4
    assert "input_price" not in payload[0]


def test_catalog_human_output(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    monkeypatch.setattr(core, "fetch_catalog", FakeFetch(catalog()))

    code = run_cli(monkeypatch, capsys, "catalog", "--config", str(tmp_path / "missing.json"))

    assert code == 0
    out = capsys.readouterr().out
    assert "glm-5.3" in out
    assert "$1.40/$4.40/1M" in out


# --- flags and precedence ---


def test_flags_override_config_and_settings(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    fetch = FakeFetch(catalog())
    monkeypatch.setattr(core, "fetch_catalog", fetch)
    config_path = write_eca_config(
        tmp_path, {"glm-5.3": {"modelName": "glm-5.3"}}, key="sk-from-config"
    )
    state_path = tmp_path / "state.json"

    code = run_cli(
        monkeypatch,
        capsys,
        "check",
        "--config",
        str(config_path),
        "--state",
        str(state_path),
        "--base-url",
        "https://flags.example/api",
        "--api-key",
        "sk-from-flag",
        "--timeout",
        "11",
    )

    assert code == 0
    assert "1/1 configured entries live" in capsys.readouterr().out
    assert fetch.calls == [("https://flags.example/api", "sk-from-flag", 11)]


def test_defaults_fall_back_to_eca_config_then_settings(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    fetch = FakeFetch(catalog())
    monkeypatch.setattr(core, "fetch_catalog", fetch)
    config_path = write_eca_config(
        tmp_path, {"glm-5.3": {"modelName": "glm-5.3"}}, key="sk-from-config"
    )
    state_path = tmp_path / "state.json"

    code = run_cli(
        monkeypatch, capsys, "check", "--config", str(config_path), "--state", str(state_path)
    )

    assert code == 0
    assert fetch.calls == [("https://api.inco.ai", "sk-from-config", 30)]
    out = capsys.readouterr().out
    assert "(key-scoped)" in out


def test_empty_api_key_flag_forces_anonymous(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    fetch = FakeFetch(catalog())
    monkeypatch.setattr(core, "fetch_catalog", fetch)
    config_path = write_eca_config(
        tmp_path, {"glm-5.3": {"modelName": "glm-5.3"}}, key="sk-from-config"
    )
    state_path = tmp_path / "state.json"

    code = run_cli(
        monkeypatch,
        capsys,
        "check",
        "--json",
        "--config",
        str(config_path),
        "--state",
        str(state_path),
        "--api-key",
        "",
    )

    assert code == 0
    assert fetch.calls == [("https://api.inco.ai", "", 30)]
    payload = json.loads(capsys.readouterr().out)
    assert payload["key_scoped"] is False


@pytest.mark.parametrize("value", ["-5", "0"])
def test_nonpositive_timeout_flag_is_rejected(
    value: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    fetch = FakeFetch(catalog())
    monkeypatch.setattr(core, "fetch_catalog", fetch)
    config_path = write_eca_config(tmp_path, {"glm-5.3": {"modelName": "glm-5.3"}})
    state_path = tmp_path / "state.json"

    code = run_cli(
        monkeypatch,
        capsys,
        "check",
        "--config",
        str(config_path),
        "--state",
        str(state_path),
        "--timeout",
        value,
    )

    assert code == 2
    err = capsys.readouterr().err
    assert "error:" in err
    assert "--timeout" in err
    assert fetch.calls == []
    assert not state_path.exists()


@pytest.mark.parametrize("command", ["ping", "catalog"])
def test_state_flag_is_only_accepted_where_used(
    command: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    code = run_cli(monkeypatch, capsys, command, "--state", str(tmp_path / "state.json"))

    assert code == 2
    assert "--state" in capsys.readouterr().out


# --- top-level hardening ---


def test_interrupt_exits_130(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    def interrupting_fetch(
        base_url: str, api_key: str | None, timeout: float
    ) -> list[core.CatalogModel]:
        raise KeyboardInterrupt

    monkeypatch.setattr(core, "fetch_catalog", interrupting_fetch)
    config_path = write_eca_config(tmp_path, {"glm-5.3": {"modelName": "glm-5.3"}})

    code = run_cli(
        monkeypatch,
        capsys,
        "check",
        "--config",
        str(config_path),
        "--state",
        str(tmp_path / "state.json"),
    )

    assert code == 130


def test_broken_pipe_exits_quietly(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    def closed_reader_fetch(
        base_url: str, api_key: str | None, timeout: float
    ) -> list[core.CatalogModel]:
        raise BrokenPipeError

    monkeypatch.setattr(core, "fetch_catalog", closed_reader_fetch)
    config_path = write_eca_config(tmp_path, {"glm-5.3": {"modelName": "glm-5.3"}})

    code = run_cli(
        monkeypatch,
        capsys,
        "check",
        "--config",
        str(config_path),
        "--state",
        str(tmp_path / "state.json"),
    )

    assert code == 1
    assert capsys.readouterr().err == ""
