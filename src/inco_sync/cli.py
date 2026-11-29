"""Command-line interface for inco-sync."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from plumbum import cli

from . import config, core

EXIT_OK = 0
EXIT_DRIFT = 1
EXIT_ERROR = 2


class IncoSyncApp(cli.Application):
    """Keep ECA's inco provider models in sync with Inco's live catalog.

    exit codes: 0 = clean, 1 = drift (dead entries / failed pings), 2 = error
    """

    VERSION = "0.1.0"


class CommonApp(cli.Application):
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
        "--api-key", str, default=None, help="API key override (default: resolved from ECA config)"
    )
    timeout = cli.SwitchAttr(
        "--timeout",
        int,
        default=None,
        help="HTTP timeout in seconds (default: timeout from config/default.yml)",
    )
    state = cli.SwitchAttr(
        "--state",
        str,
        default=None,
        help="State file path (default: state_path from config/default.yml)",
    )

    def _resolve(
        self,
    ) -> tuple[Path, str, dict[str, object], list[core.ConfigEntry], str | None, str]:
        """Load the settings, the ECA config, its entries, the key, and the base URL.

        Precedence: CLI flag > config/local.yml > config/default.yml; the base
        URL additionally prefers the provider's `url` from ECA's config.
        """
        settings = config.load_settings()
        config_path = (
            Path(self.config).expanduser()
            if self.config is not None
            else config.path_value(settings, "eca_config_path")
        )
        provider_name = (
            self.provider if self.provider is not None else config.str_value(settings, "provider")
        )
        eca_config = core.load_config(config_path)
        entries = core.load_entries(eca_config, provider_name)
        api_key = self.api_key or core.resolve_api_key(eca_config, provider_name)
        base_url = (
            self.base_url
            or core.provider_url(eca_config, provider_name)
            or config.str_value(settings, "base_url")
        )
        return config_path, provider_name, eca_config, entries, api_key, base_url

    def _state_path(self) -> Path:
        if self.state is not None:
            return Path(self.state).expanduser()
        return config.path_value(config.load_settings(), "state_path")

    def _timeout(self) -> int:
        if self.timeout is not None:
            return self.timeout
        return config.int_value(config.load_settings(), "timeout")


def _fmt_price(price: float | None) -> str:
    return "?" if price is None else f"${price:.2f}"


@IncoSyncApp.subcommand("check")
class CheckApp(CommonApp):
    """Diff ECA's configured models against the live catalog. Exit 1 on dead entries."""

    json_output = cli.Flag("--json", help="Machine-readable JSON output")

    def main(self) -> int:
        try:
            _, _, _, entries, api_key, base_url = self._resolve()
            catalog = core.fetch_catalog(base_url, api_key, self._timeout())
            drift = core.diff(entries, catalog)
            state_path = self._state_path()
            state = core.load_state(state_path)
            previous = state.models if state is not None else None
            changes = core.catalog_changes(previous, catalog)
            fetched_at = state.fetched_at if state is not None else None
            core.save_state(state_path, catalog)
        except core.SyncError as error:
            print(f"error: {error}", file=sys.stderr)
            return EXIT_ERROR

        if self.json_output:
            report: object = {
                "catalog_url": core.catalog_url(base_url),
                "key_scoped": api_key is not None,
                "catalog_count": len(catalog),
                "live": [entry.model_name for entry in drift.live],
                "dead": [
                    {"entry": entry.key, "model": entry.model_name} for entry in drift.dead
                ],
                "missing": [
                    {
                        "id": model.id,
                        "input_price": model.input_price,
                        "output_price": model.output_price,
                    }
                    for model in drift.missing
                ],
                "changes_since_last": None
                if changes is None
                else {
                    "added": [model.id for model in changes.added],
                    "removed": list(changes.removed),
                    "price_changes": [
                        {
                            "id": change.id,
                            "before": change.before,
                            "after": change.after,
                        }
                        for change in changes.price_changes
                    ],
                },
            }
            print(json.dumps(report, indent=2))
        else:
            scope = "key-scoped" if api_key else "public"
            print(f"catalog: {len(catalog)} models from {core.catalog_url(base_url)} ({scope})")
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
            if changes is not None and (
                changes.added or changes.removed or changes.price_changes
            ):
                print(f"\ncatalog changes since last check ({fetched_at or 'time unknown'}):")
                for model in changes.added:
                    print(f"  + {model.id}")
                for model_id in changes.removed:
                    print(f"  - {model_id}")
                for change in changes.price_changes:
                    parts = []
                    if change.before[0] != change.after[0]:
                        parts.append(
                            f"input {_fmt_price(change.before[0])} -> {_fmt_price(change.after[0])}"
                        )
                    if change.before[1] != change.after[1]:
                        parts.append(
                            f"output {_fmt_price(change.before[1])} -> {_fmt_price(change.after[1])}"
                        )
                    print(f"  ~ {change.id} " + ", ".join(parts))
        return EXIT_OK if drift.clean else EXIT_DRIFT


@IncoSyncApp.subcommand("fix")
class FixApp(CommonApp):
    """Rewrite ECA's config to match the catalog (backs up the file first)."""

    yes = cli.Flag("--yes", help="Apply without asking")
    dry_run = cli.Flag("--dry-run", help="Show the plan without writing anything")
    no_add = cli.Flag("--no-add", help="Only remove dead entries; do not add new models")

    def main(self) -> int:
        try:
            config_path, provider_name, _, entries, api_key, base_url = self._resolve()
            catalog = core.fetch_catalog(base_url, api_key, self._timeout())
            drift = core.diff(entries, catalog)
            plan = core.plan_fix(drift, add_missing=not self.no_add)
            core.save_state(self._state_path(), catalog)
        except core.SyncError as error:
            print(f"error: {error}", file=sys.stderr)
            return EXIT_ERROR

        if plan.empty:
            print("nothing to do: config matches the catalog")
            return EXIT_OK

        print(f"plan for {config_path} (provider {provider_name!r}):")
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

        backup = core.apply_fix(config_path, provider_name, plan)
        print(f"\nrewrote {config_path} (backup: {backup})")
        print("ECA hot-reloads model entries: new chats can use them immediately.")
        return EXIT_OK


@IncoSyncApp.subcommand("ping")
class PingApp(CommonApp):
    """Send a tiny completion per configured model to prove the key can call it."""

    models = cli.SwitchAttr(
        "--model", str, list=True, help="Ping only these models (repeatable; entry or modelName)"
    )

    def main(self) -> int:
        try:
            _, _, _, entries, api_key, base_url = self._resolve()
        except core.SyncError as error:
            print(f"error: {error}", file=sys.stderr)
            return EXIT_ERROR
        if api_key is None:
            print(
                "error: no API key resolved (ping needs authenticated requests)",
                file=sys.stderr,
            )
            return EXIT_ERROR

        selected = entries
        if self.models:
            wanted = set(self.models)
            selected = [
                entry for entry in entries if entry.key in wanted or entry.model_name in wanted
            ]
        if not selected:
            print("error: no matching entries", file=sys.stderr)
            return EXIT_ERROR

        failures = 0
        for entry in selected:
            result = core.ping(base_url, api_key, entry.model_name, self._timeout())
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
        settings = config.load_settings()
        provider_name = (
            self.provider if self.provider is not None else config.str_value(settings, "provider")
        )
        eca_config: object = None
        config_path = (
            Path(self.config).expanduser()
            if self.config is not None
            else config.path_value(settings, "eca_config_path")
        )
        if config_path.exists():
            try:
                eca_config = core.load_config(config_path)
            except core.SyncError:
                eca_config = None
        api_key = self.api_key
        if api_key is None and isinstance(eca_config, dict):
            try:
                api_key = core.resolve_api_key(eca_config, provider_name)
            except core.SyncError:
                api_key = None
        base_url = self.base_url
        if base_url is None and isinstance(eca_config, dict):
            base_url = core.provider_url(eca_config, provider_name)
        if base_url is None:
            base_url = config.str_value(settings, "base_url")
        try:
            catalog = core.fetch_catalog(base_url, api_key, self._timeout())
        except core.SyncError as error:
            print(f"error: {error}", file=sys.stderr)
            return EXIT_ERROR

        if self.json_output:
            payload: object = [model.model_dump(mode="json") for model in catalog]
            print(json.dumps(payload, indent=2))
            return EXIT_OK
        for model in catalog:
            context = model.context_length if model.context_length is not None else "?"
            print(f"{model.id:<28} {model.mode:<9} ctx={context}  {model.price_label()}")
        return EXIT_OK


def main() -> None:
    IncoSyncApp.run()


if __name__ == "__main__":
    main()
