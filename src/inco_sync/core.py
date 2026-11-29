# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 Guillaume Marceau
from __future__ import annotations

import contextlib
import http.client
import json
import os
import re
import shutil
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

_FILE_REF = re.compile(r"^\$\{file:(?P<path>[^}]+)\}$")
_ENV_REF = re.compile(r"^\$\{env:(?P<name>[^}]+)\}$")


class CLIError(Exception):
    """A user-facing error: printed to stderr by the top-level entry point."""


class SyncError(CLIError):
    """A sync failure: bad ECA config, bad response, or a failed request."""


# --- catalog ---


class Pricing(BaseModel):
    """The `pricing` block of a /v1/models entry; prices are USD per 1M tokens.

    Strict and closed: a renamed price key fails validation (`extra="forbid"`)
    instead of silently yielding `None` prices. JSON numbers without a decimal
    point arrive as Python ints, so ints are widened to floats; strings and
    bools are still rejected.
    """

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    input: float | None = Field(default=None, ge=0)
    cached_input: float | None = Field(default=None, ge=0)
    output: float | None = Field(default=None, ge=0)

    @field_validator("input", "cached_input", "output", mode="before")
    @classmethod
    def _json_number(cls, value: object) -> object:
        return float(value) if isinstance(value, int) and not isinstance(value, bool) else value


class Efforts(BaseModel):
    """The `efforts` block of a `reasoning` entry; `supported` is ordered."""

    model_config = ConfigDict(frozen=True, strict=True)

    supported: tuple[str, ...] = ()

    @field_validator("supported", mode="before")
    @classmethod
    def _json_array(cls, value: object) -> object:
        return tuple(value) if isinstance(value, list) else value


class Reasoning(BaseModel):
    """The `reasoning` block of a catalog entry; no block means no efforts."""

    model_config = ConfigDict(frozen=True, strict=True)

    efforts: Efforts = Field(default_factory=Efforts)

    @field_validator("efforts", mode="before")
    @classmethod
    def _null_efforts(cls, value: object) -> object:
        return {} if value is None else value


def fmt_price(price: float | None) -> str:
    """The one USD-per-1M-token price formatter for all human output.

    Two decimals when they denote the price exactly ($1.40, $0.26); three when
    sub-cent digits would be lost ($0.261), so a detected price change never
    prints as a non-change ("input $0.26 -> $0.26"). `--json` bypasses this
    helper and carries raw floats.
    """
    if price is None:
        return "?"
    body = f"{price:.2f}"
    if float(body) != price:
        body = f"{price:.3f}"
    return f"${body}"


class CatalogModel(BaseModel):
    """One entry of Inco's /v1/models catalog, validated by pydantic.

    Inco reshaping this payload is the failure mode this tool exists for, so
    parsing is strict: the fields every entry carries are required, values are
    constrained, and the `pricing` block is closed, so a shape change raises
    instead of silently producing `None` prices. Entries carry extra keys
    (`object`, `owned_by`, ...) which are ignored. Flattened accessors
    (`input_price`, `efforts`, ...) keep the rest of the code free of nested
    lookups.
    """

    model_config = ConfigDict(frozen=True, strict=True)

    id: str = Field(min_length=1)
    name: str
    mode: str
    context_length: int = Field(ge=1)
    pricing: Pricing
    reasoning: Reasoning = Field(default_factory=Reasoning)

    @property
    def display_name(self) -> str:
        return self.name or self.id

    @property
    def input_price(self) -> float | None:
        return self.pricing.input

    @property
    def cached_input_price(self) -> float | None:
        return self.pricing.cached_input

    @property
    def output_price(self) -> float | None:
        return self.pricing.output

    @property
    def efforts(self) -> tuple[str, ...]:
        return self.reasoning.efforts.supported

    def price_label(self) -> str:
        if self.input_price is None or self.output_price is None:
            return "?"
        return f"{fmt_price(self.input_price)}/{fmt_price(self.output_price)}/1M"


def parse_catalog(payload: object) -> list[CatalogModel]:
    if not isinstance(payload, dict):
        raise SyncError("catalog response is not a JSON object")
    data = payload.get("data")
    if not isinstance(data, list):
        raise SyncError("catalog response has no 'data' list")
    try:
        models = [CatalogModel.model_validate(entry) for entry in data]
    except ValidationError as error:
        raise SyncError(f"catalog entry failed validation: {error}") from error
    seen: set[str] = set()
    for model in models:
        if model.id in seen:
            raise SyncError(f"catalog lists model id {model.id!r} more than once")
        seen.add(model.id)
    if not models:
        raise SyncError("catalog response lists no models")
    return models


def _snippet(payload: object) -> str:
    text = json.dumps(payload) if isinstance(payload, (dict, list)) else str(payload)
    return text[:200]


def _http_json(
    url: str, api_key: str | None, payload: object | None, timeout: float
) -> tuple[int, object]:
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(
        url, data=data, headers=headers, method="POST" if data is not None else "GET"
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status = response.status
            body = response.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as error:
        status = error.code
        try:
            body = error.read().decode("utf-8", "replace")
        except (TimeoutError, http.client.HTTPException, OSError) as read_error:
            raise SyncError(
                f"request to {url} failed: HTTP {error.code} (body unreadable: {read_error})"
            ) from read_error
    except urllib.error.URLError as error:
        raise SyncError(f"request to {url} failed: {error.reason}") from error
    except (TimeoutError, http.client.HTTPException, OSError) as error:
        # Read-phase escapes (TimeoutError, ConnectionResetError, IncompleteRead, ...)
        # must surface as SyncError, not raw tracebacks whose exit code 1 collides
        # with EXIT_DRIFT. HTTPError and URLError are OSError subclasses, so they
        # must be matched first.
        raise SyncError(f"request to {url} failed: {error}") from error
    try:
        parsed: object = json.loads(body) if body else None
    except json.JSONDecodeError as error:
        raise SyncError(f"{url} returned non-JSON (HTTP {status}): {body[:200]!r}") from error
    return status, parsed


def catalog_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    return base + ("/models" if base.endswith("/v1") else "/v1/models")


def chat_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    return base + ("/chat/completions" if base.endswith("/v1") else "/v1/chat/completions")


def fetch_catalog(base_url: str, api_key: str | None, timeout: float = 30.0) -> list[CatalogModel]:
    status, payload = _http_json(catalog_url(base_url), api_key, None, timeout)
    if status != 200:
        raise SyncError(f"catalog request failed: HTTP {status}: {_snippet(payload)}")
    return parse_catalog(payload)


# --- ECA config ---


@dataclass(frozen=True)
class ConfigEntry:
    """One entry of the provider's `models` map in ECA's config."""

    key: str
    model_name: str
    settings: dict[str, object]


def load_config(config_path: Path) -> dict[str, object]:
    try:
        with config_path.open(encoding="utf-8") as handle:
            config: object = json.load(handle)
    except OSError as error:
        raise SyncError(f"cannot read {config_path}: {error}") from error
    except json.JSONDecodeError as error:
        raise SyncError(f"{config_path} is not valid JSON: {error}") from error
    if not isinstance(config, dict):
        raise SyncError(f"{config_path} is not a JSON object")
    return config


def _providers(config: object) -> dict[str, object]:
    if not isinstance(config, dict):
        raise SyncError("config is not a JSON object")
    providers = config.get("providers")
    if not isinstance(providers, dict):
        raise SyncError("config has no 'providers' map")
    return providers


def _provider_block(config: object, provider: str) -> dict[str, object]:
    providers = _providers(config)
    block = providers.get(provider)
    if not isinstance(block, dict):
        raise SyncError(f"config has no provider {provider!r}")
    return block


def _models_map(config: object, provider: str) -> dict[str, object]:
    models = _provider_block(config, provider).get("models")
    if not isinstance(models, dict):
        raise SyncError(f"provider {provider!r} has no 'models' map")
    return models


def load_entries(config: object, provider: str) -> list[ConfigEntry]:
    entries: list[ConfigEntry] = []
    for key, value in _models_map(config, provider).items():
        settings = value if isinstance(value, dict) else {}
        model_name = settings.get("modelName", key)
        if not isinstance(model_name, str):
            model_name = key
        entries.append(ConfigEntry(key=key, model_name=model_name, settings=settings))
    return entries


def provider_url(config: object, provider: str) -> str | None:
    url = _provider_block(config, provider).get("url")
    return url if isinstance(url, str) else None


def resolve_api_key(config: object, provider: str) -> str | None:
    """Resolve the provider's API key the way ECA does; never print it."""
    block = _providers(config).get(provider)
    if not isinstance(block, dict):
        return None
    raw = block.get("key")
    if not isinstance(raw, str) or not raw.strip():
        return None
    raw = raw.strip()
    file_match = _FILE_REF.match(raw)
    if file_match:
        path = Path(file_match.group("path")).expanduser()
        try:
            value = path.read_text(encoding="utf-8").strip()
        except OSError as error:
            raise SyncError(f"cannot read key file {path}: {error}") from error
        return value or None
    env_match = _ENV_REF.match(raw)
    if env_match:
        return os.environ.get(env_match.group("name"))
    if raw.startswith("${"):
        raise SyncError(f"unsupported key reference {raw!r}")
    return raw


# --- diff and fix ---


@dataclass(frozen=True)
class Drift:
    dead: list[ConfigEntry]
    missing: list[CatalogModel]
    live: list[ConfigEntry]

    @property
    def clean(self) -> bool:
        return not self.dead


def diff(entries: list[ConfigEntry], catalog: list[CatalogModel]) -> Drift:
    catalog_ids = {model.id for model in catalog}
    configured = {entry.model_name for entry in entries}
    return Drift(
        dead=[entry for entry in entries if entry.model_name not in catalog_ids],
        missing=[model for model in catalog if model.id not in configured],
        live=[entry for entry in entries if entry.model_name in catalog_ids],
    )


@dataclass(frozen=True)
class FixPlan:
    removals: tuple[ConfigEntry, ...]
    additions: tuple[CatalogModel, ...]

    @property
    def empty(self) -> bool:
        return not self.removals and not self.additions


def plan_fix(drift: Drift, add_missing: bool = True) -> FixPlan:
    return FixPlan(
        removals=tuple(drift.dead),
        additions=tuple(drift.missing) if add_missing else (),
    )


def apply_plan(config: dict[str, object], provider: str, plan: FixPlan) -> dict[str, object]:
    """Apply the plan to a copy of the config and return it; nothing is written.

    Surviving entries keep their position and settings (variants, extraPayload, ...);
    new entries are appended as plain `{"modelName": ...}`. Additions follow diff
    semantics: one is skipped only when some entry already *sends* that model. If
    the addition's natural key is taken by an aliased entry (same key, different
    modelName), the model is written under a fresh key (`<id>-1`, ...) instead of
    being dropped — otherwise a genuinely missing model would be skipped forever
    while `fix` keeps reporting success.
    """
    new_config: dict[str, object] = dict(config)
    new_providers: dict[str, object] = dict(_providers(config))
    new_block: dict[str, object] = dict(_provider_block(config, provider))
    new_models: dict[str, object] = dict(_models_map(config, provider))
    new_config["providers"] = new_providers
    new_providers[provider] = new_block
    new_block["models"] = new_models
    for removal in plan.removals:
        new_models.pop(removal.key, None)
    model_names = {entry.model_name for entry in load_entries(new_config, provider)}
    for addition in plan.additions:
        if addition.id in model_names:
            continue
        key = addition.id
        suffix = 1
        while key in new_models:
            key = f"{addition.id}-{suffix}"
            suffix += 1
        new_models[key] = {"modelName": addition.id}
        model_names.add(addition.id)
    return new_config


def _next_backup_path(config_path: Path) -> Path:
    """Pick a backup path that does not exist yet.

    The stamp has only second granularity and `shutil.copy2` silently overwrites,
    so two fix runs within one second would destroy the only pre-fix backup; a
    collision gets a counter suffix instead.
    """
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    candidate = config_path.with_name(f"{config_path.name}.bak-{stamp}")
    counter = 0
    while candidate.exists():
        counter += 1
        candidate = config_path.with_name(f"{config_path.name}.bak-{stamp}-{counter}")
    return candidate


def _write_atomic(path: Path, text: str) -> None:
    """Write `text` to `path` atomically: tmp file first, then `os.replace`.

    A crash mid-write can never tear the destination — readers see the old file
    or the complete new one. Write failures raise SyncError, and the tmp file is
    removed even then, so no `*.tmp-*` orphan is left behind.
    """
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    except OSError as error:
        raise SyncError(f"cannot write {path}: {error}") from error
    finally:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)


def write_config_atomic(path: Path, config: dict[str, object]) -> Path:
    """Back up `path`, then atomically write the new config; returns the backup path.

    Both the backup copy and the write turn read-only or full filesystems into
    SyncError instead of tracebacks; on failure the original file is left intact.
    """
    backup = _next_backup_path(path)
    try:
        shutil.copy2(path, backup)
    except OSError as error:
        raise SyncError(f"cannot back up {path} to {backup}: {error}") from error
    _write_atomic(path, json.dumps(config, indent=2) + "\n")
    return backup


def apply_fix(config_path: Path, provider: str, plan: FixPlan) -> Path:
    """Rewrite the config per the plan; returns the backup path.

    Surviving entries keep their position and settings (variants, extraPayload, ...);
    new entries are appended as plain `{"modelName": ...}`.
    """
    return write_config_atomic(config_path, apply_plan(load_config(config_path), provider, plan))


# --- ping ---


@dataclass(frozen=True)
class PingResult:
    model: str
    ok: bool
    status: int | None
    latency_ms: int
    detail: str


def ping(base_url: str, api_key: str | None, model: str, timeout: float = 60.0) -> PingResult:
    payload: object = {
        "model": model,
        "max_tokens": 64,
        "messages": [{"role": "user", "content": "Reply with exactly: OK"}],
    }
    started = time.monotonic()
    try:
        status, body = _http_json(chat_url(base_url), api_key, payload, timeout)
    except SyncError as error:
        return PingResult(
            model=model,
            ok=False,
            status=None,
            latency_ms=int((time.monotonic() - started) * 1000),
            detail=str(error),
        )
    latency_ms = int((time.monotonic() - started) * 1000)
    if status == 200:
        return PingResult(model=model, ok=True, status=status, latency_ms=latency_ms, detail="")
    return PingResult(
        model=model, ok=False, status=status, latency_ms=latency_ms, detail=_snippet(body)
    )


# --- state: what changed since the last run ---


class CatalogState(BaseModel):
    """Snapshot of the last-seen catalog, persisted between runs."""

    model_config = ConfigDict(frozen=True)

    fetched_at: datetime
    models: tuple[CatalogModel, ...]

    @field_validator("fetched_at", mode="before")
    @classmethod
    def _coerce_fetched_at(cls, value: object) -> object:
        """Accept ISO strings from older state files; always yield UTC-aware."""
        if isinstance(value, str):
            parsed = datetime.fromisoformat(value)
        elif isinstance(value, datetime):
            parsed = value
        else:
            return value
        return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed


@dataclass(frozen=True)
class PriceChange:
    """One model whose input/output prices changed since the last run."""

    id: str
    input_before: float | None
    output_before: float | None
    input_after: float | None
    output_after: float | None


@dataclass(frozen=True)
class CatalogChange:
    added: tuple[CatalogModel, ...]
    removed: tuple[str, ...]
    price_changes: tuple[PriceChange, ...]


def load_state(state_path: Path) -> CatalogState | None:
    if not state_path.exists():
        return None
    try:
        payload: object = json.loads(state_path.read_text(encoding="utf-8"))
        return CatalogState.model_validate(payload)
    except (OSError, json.JSONDecodeError, ValidationError):
        return None


def save_state(state_path: Path, catalog: list[CatalogModel]) -> None:
    """Persist the snapshot atomically: a crash mid-write cannot tear the state file."""
    state = CatalogState(fetched_at=datetime.now(UTC), models=tuple(catalog))
    _write_atomic(state_path, json.dumps(state.model_dump(mode="json"), indent=2) + "\n")


def catalog_changes(
    previous: Sequence[CatalogModel] | None, current: Sequence[CatalogModel]
) -> CatalogChange | None:
    if previous is None:
        return None
    previous_by_id = {model.id: model for model in previous}
    current_ids = {model.id for model in current}
    price_changes = []
    for model in current:
        old = previous_by_id.get(model.id)
        if old is None:
            continue
        if (old.input_price, old.output_price) != (model.input_price, model.output_price):
            price_changes.append(
                PriceChange(
                    id=model.id,
                    input_before=old.input_price,
                    output_before=old.output_price,
                    input_after=model.input_price,
                    output_after=model.output_price,
                )
            )
    return CatalogChange(
        added=tuple(model for model in current if model.id not in previous_by_id),
        removed=tuple(model.id for model in previous if model.id not in current_ids),
        price_changes=tuple(price_changes),
    )
