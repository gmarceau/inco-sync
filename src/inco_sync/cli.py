# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Guillaume Marceau
"""Command-line interface for inco-sync."""

from __future__ import annotations

import contextlib
import json
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TypeVar

import misty_config
from plumbum import cli
from pydantic import ValidationError

from . import __version__, core
from .config import Settings

EXIT_OK = 0
EXIT_DRIFT = 1
EXIT_ERROR = 2
EXIT_INTERRUPT = 130

_T = TypeVar("_T")


@dataclass(frozen=True)
class ResolvedContext:
    """Everything a command needs, resolved once from settings, flags, and ECA's config.

    Loading it once per command keeps the settings yml files parsed exactly
    once (the CLI used to re-load them up to three times per run). Fields
    follow the resolution precedence; a flag given as an empty string is an
    explicit override, not a fall-through to the next layer.
    """

    config_path: Path
    provider_name: str
    eca_config: dict[str, object] | None
    entries: list[core.ConfigEntry]
    api_key: str | None
    base_url: str
    settings: Settings
    timeout: int
    state_path: Path


@dataclass(frozen=True)
class Snapshot:
    """One fetch-diff-save pass: the live catalog, the drift, and what changed."""

    catalog: list[core.CatalogModel]
    drift: core.Drift
    changes: core.CatalogChange | None
    fetched_at: datetime | None


def _softly(func: Callable[..., _T], /, *args: object) -> _T | None:
    """Call func(*args), degrading to None when it fails with a SyncError.

    The lenient half of the shared resolver: `catalog` keeps working when
    ECA's config is missing or half-broken, instead of failing the command.
    """
    try:
        return func(*args)
    except core.SyncError:
        return None


def _key_scoped(api_key: str | None) -> bool:
    """Whether requests will carry a key; an explicit empty key is anonymous."""
    return bool(api_key)


def _model_json(model: core.CatalogModel) -> dict[str, object]:
    """The single JSON shape of a catalog model: the API's nested form.

    `check --json` and `catalog --json` spell the same entity, so both go
    through here — `model_dump`'s nested `pricing` / `reasoning` blocks, the
    shape Inco's API sends, never flattened price keys.
    """
    payload: dict[str, object] = model.model_dump(mode="json")
    return payload


def _snapshot(context: ResolvedContext) -> Snapshot:
    """Fetch the live catalog, diff it against the entries, persist it as state.

    The pipeline check and fix share: fetch, diff, compare against the previous
    state (loaded before saving, so changes are since-last-run), then save the
    fresh catalog as the new state.
    """
    catalog = core.fetch_catalog(context.base_url, context.api_key, context.timeout)
    drift = core.diff(context.entries, catalog)
    state = core.load_state(context.state_path)
    previous = state.models if state is not None else None
    changes = core.catalog_changes(previous, catalog)
    fetched_at = state.fetched_at if state is not None else None
    core.save_state(context.state_path, catalog)
    return Snapshot(catalog=catalog, drift=drift, changes=changes, fetched_at=fetched_at)


def _json_report(context: ResolvedContext, snap: Snapshot) -> dict[str, object]:
    """Build the machine-readable report of one check run."""
    drift = snap.drift
    changes = snap.changes
    report: dict[str, object] = {
        "catalog_url": core.catalog_url(context.base_url),
        "key_scoped": _key_scoped(context.api_key),
        "catalog_count": len(snap.catalog),
        "live": [entry.model_name for entry in drift.live],
        "dead": [{"entry": entry.key, "model": entry.model_name} for entry in drift.dead],
        "missing": [_model_json(model) for model in drift.missing],
        "changes_since_last": None
        if changes is None
        else {
            "added": [model.id for model in changes.added],
            "removed": list(changes.removed),
            "price_changes": [
                {
                    "id": change.id,
                    "input_before": change.input_before,
                    "output_before": change.output_before,
                    "input_after": change.input_after,
                    "output_after": change.output_after,
                }
                for change in changes.price_changes
            ],
        },
    }
    return report


def _print_report(context: ResolvedContext, snap: Snapshot) -> None:
    """Print the human-readable report of one check run."""
    drift = snap.drift
    changes = snap.changes
    scope = "key-scoped" if _key_scoped(context.api_key) else "public"
    print(f"catalog: {len(snap.catalog)} models from {core.catalog_url(context.base_url)} ({scope})")
    if drift.dead:
        print("\ndead entries (configured, but gone from the catalog):")
        for entry in drift.dead:
            print(f"  x {entry.key} (sends {entry.model_name!r})")
    if drift.missing:
        print("\navailable in catalog, not configured:")
        for model in drift.missing:
            print(f"  + {model.id}  {model.price_label()}")
    total = len(drift.live) + len(drift.dead)
    print(f"\n{len(drift.live)}/{total} configured entries live")
    if changes is not None and (changes.added or changes.removed or changes.price_changes):
        when = (
            snap.fetched_at.strftime("%Y-%m-%d %H:%M:%S %Z")
            if snap.fetched_at is not None
            else "time unknown"
        )
        print(f"\ncatalog changes since last check ({when}):")
        for model in changes.added:
            print(f"  + {model.id}")
        for model_id in changes.removed:
            print(f"  - {model_id}")
        for change in changes.price_changes:
            parts: list[str] = []
            if change.input_before != change.input_after:
                parts.append(
                    f"input {core.fmt_price(change.input_before)}"
                    f" -> {core.fmt_price(change.input_after)}"
                )
            if change.output_before != change.output_after:
                parts.append(
                    f"output {core.fmt_price(change.output_before)}"
                    f" -> {core.fmt_price(change.output_after)}"
                )
            print(f"  ~ {change.id} " + ", ".join(parts))


class IncoSyncApp(cli.Application):
    """Keep ECA's inco provider models in sync with Inco's live catalog.

    exit codes: 0 = clean, 1 = drift (dead entries / failed pings),
    2 = error (CLIError or misty_config.ConfigError, printed to stderr by the
    top-level entry point),
    130 = interrupted (Ctrl-C)
    """

    VERSION = __version__


class CommonApp(cli.Application):
    """The flags every command takes: where to find settings, the config, and the API."""

    config = cli.SwitchAttr(
        "--config",
        str,
        default=None,
        help="Path to ECA's config.json (default: eca_config_path from config/default.yml)",
    )
    provider = cli.SwitchAttr(
        "--provider",
        str,
        default=None,
        help="Provider name in ECA's config (default: provider from config/default.yml)",
    )
    base_url = cli.SwitchAttr(
        "--base-url",
        str,
        default=None,
        help="Inco API base URL (default: the provider's url from ECA's config)",
    )
    api_key = cli.SwitchAttr(
        "--api-key",
        str,
        default=None,
        help="API key override ('' forces anonymous; default: resolved from ECA config)",
    )
    timeout = cli.SwitchAttr(
        "--timeout",
        int,
        default=None,
        help="HTTP timeout in seconds (default: timeout from config/default.yml)",
    )

    def _resolve(self, lenient: bool = False, state: str | None = None) -> ResolvedContext:
        """Resolve flags, ECA's config, and the settings yml once, into a ResolvedContext.

        Precedence, per value: a CLI flag > ECA's config (the provider's key
        and url) > config/default.yml overlaid by config/local.yml. A flag
        given as an empty string is an explicit override, not a fall-through,
        so `--api-key ""` forces anonymous requests instead of resolving the
        ECA config's key (there is no api-key setting in the yml files). In
        lenient mode, a missing or broken ECA config degrades to the yml
        defaults and an anonymous key instead of raising, so `catalog` works
        before ECA is even configured.
        """
        settings = misty_config.load(misty_config.find_config_dir(__file__), Settings)
        config_path = (
            Path(self.config).expanduser()
            if self.config is not None
            else settings.eca_config_path
        )
        provider_name = self.provider if self.provider is not None else settings.provider

        eca_config: dict[str, object] | None
        entries: list[core.ConfigEntry]
        api_key: str | None
        base_url: str | None
        if lenient:
            eca_config = _softly(core.load_config, config_path)
            soft_entries = _softly(core.load_entries, eca_config, provider_name)
            entries = soft_entries if soft_entries is not None else []
            api_key = (
                self.api_key
                if self.api_key is not None
                else _softly(core.resolve_api_key, eca_config, provider_name)
            )
            base_url = (
                self.base_url
                if self.base_url is not None
                else _softly(core.provider_url, eca_config, provider_name)
            )
        else:
            eca_config = core.load_config(config_path)
            entries = core.load_entries(eca_config, provider_name)
            api_key = (
                self.api_key
                if self.api_key is not None
                else core.resolve_api_key(eca_config, provider_name)
            )
            base_url = (
                self.base_url
                if self.base_url is not None
                else core.provider_url(eca_config, provider_name)
            )
        if base_url is None:
            base_url = settings.base_url

        state_path = Path(state).expanduser() if state is not None else settings.state_path
        return ResolvedContext(
            config_path=config_path,
            provider_name=provider_name,
            eca_config=eca_config,
            entries=entries,
            api_key=api_key,
            base_url=base_url,
            settings=settings,
            timeout=self._validated_timeout(settings),
            state_path=state_path,
        )

    def _validated_timeout(self, settings: Settings) -> int:
        """The effective timeout; a --timeout override is validated through Settings.

        Routing the flag through the Settings model keeps its gt=0 constraint
        single-sourced, so `--timeout -5` fails here with a clean CLIError
        (exit 2) instead of reaching urlopen and raising a raw ValueError.
        """
        if self.timeout is None:
            return settings.timeout
        try:
            overridden = Settings.model_validate(
                {**settings.model_dump(), "timeout": self.timeout}
            )
        except ValidationError as error:
            raise core.CLIError(
                f"--timeout must be an integer greater than 0 (got {self.timeout})"
            ) from error
        return overridden.timeout


class StatefulApp(CommonApp):
    """Commands that persist the catalog snapshot between runs, hence --state."""

    state = cli.SwitchAttr(
        "--state",
        str,
        default=None,
        help="State file path (default: state_path from config/default.yml)",
    )


@IncoSyncApp.subcommand("check")
class CheckApp(StatefulApp):
    """Diff ECA's configured models against the live catalog. Exit 1 on dead entries."""

    json_output = cli.Flag("--json", help="Machine-readable JSON output")

    def main(self) -> int:
        context = self._resolve(state=self.state)
        snap = _snapshot(context)
        if self.json_output:
            print(json.dumps(_json_report(context, snap), indent=2))
        else:
            _print_report(context, snap)
        return EXIT_OK if snap.drift.clean else EXIT_DRIFT


@IncoSyncApp.subcommand("fix")
class FixApp(StatefulApp):
    """Rewrite ECA's config to match the catalog (backs up the file first)."""

    yes = cli.Flag("--yes", help="Apply without asking")
    dry_run = cli.Flag("--dry-run", help="Show the plan without writing anything")
    no_add = cli.Flag("--no-add", help="Only remove dead entries; do not add new models")

    def main(self) -> int:
        context = self._resolve(state=self.state)
        snap = _snapshot(context)
        plan = core.plan_fix(snap.drift, add_missing=not self.no_add)

        if plan.empty:
            print("nothing to do: config matches the catalog")
            return EXIT_OK

        print(f"plan for {context.config_path} (provider {context.provider_name!r}):")
        for entry in plan.removals:
            print(f"  - remove {entry.key} (sends {entry.model_name!r}, no longer in catalog)")
        for model in plan.additions:
            print(f"  + add {model.id}  {model.price_label()}")

        if self.dry_run:
            print("\ndry run: nothing written")
            return EXIT_OK
        if not self.yes:
            try:
                answer = input("\napply? [y/N] ")
            except EOFError:
                answer = ""
            if answer.strip().lower() not in ("y", "yes"):
                print("aborted: config left unchanged")
                return EXIT_DRIFT

        backup = core.apply_fix(context.config_path, context.provider_name, plan)
        print(f"\nrewrote {context.config_path} (backup: {backup})")
        print("ECA hot-reloads model entries: new chats can use them immediately.")
        return EXIT_OK


@IncoSyncApp.subcommand("ping")
class PingApp(CommonApp):
    """Send a tiny completion per configured model to prove the key can call it."""

    models = cli.SwitchAttr(
        "--model", str, list=True, help="Ping only these models (repeatable; entry or modelName)"
    )

    def main(self) -> int:
        context = self._resolve()
        api_key = context.api_key
        if not api_key:
            raise core.CLIError("no API key resolved (ping needs authenticated requests)")

        selected = context.entries
        if self.models:
            wanted = set(self.models)
            selected = [
                entry
                for entry in context.entries
                if entry.key in wanted or entry.model_name in wanted
            ]
        if not selected:
            raise core.CLIError("no matching entries")

        failures = 0
        for entry in selected:
            result = core.ping(context.base_url, api_key, entry.model_name, context.timeout)
            mark = "OK  " if result.ok else "FAIL"
            detail = f"  {result.detail}" if result.detail else ""
            status = result.status if result.status is not None else "---"
            print(f"{mark}  {entry.model_name:<28} HTTP {status}  {result.latency_ms} ms{detail}")
            if not result.ok:
                failures += 1
        return EXIT_OK if failures == 0 else EXIT_DRIFT


@IncoSyncApp.subcommand("catalog")
class CatalogApp(CommonApp):
    """Print the live catalog with prices."""

    json_output = cli.Flag("--json", help="Machine-readable JSON output")

    def main(self) -> int:
        context = self._resolve(lenient=True)
        catalog = core.fetch_catalog(context.base_url, context.api_key, context.timeout)

        if self.json_output:
            payload: object = [_model_json(model) for model in catalog]
            print(json.dumps(payload, indent=2))
            return EXIT_OK
        for model in catalog:
            context_length = model.context_length if model.context_length is not None else "?"
            print(f"{model.id:<28} {model.mode:<9} ctx={context_length}  {model.price_label()}")
        return EXIT_OK


def main() -> None:
    """Run the app; translate interrupts, broken pipes, and user errors to exit codes."""
    try:
        IncoSyncApp.run()
    except KeyboardInterrupt:
        sys.exit(EXIT_INTERRUPT)
    except BrokenPipeError:
        # Our piped output's reader closed early: exit quietly. Pointing stdout
        # at devnull keeps the interpreter's final flush from raising (and
        # printing "Exception ignored" noise) on the way out.
        with contextlib.suppress(OSError, ValueError):
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        sys.exit(1)
    except (core.CLIError, misty_config.ConfigError) as error:
        print(f"error: {error}", file=sys.stderr)
        sys.exit(EXIT_ERROR)


if __name__ == "__main__":
    main()
