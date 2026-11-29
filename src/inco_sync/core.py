from __future__ import annotations

import json
import os
import re
import shutil
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

DEFAULT_CONFIG_PATH = Path.home() / ".config" / "eca" / "config.json"
DEFAULT_PROVIDER = "inco"
DEFAULT_BASE_URL = "https://api.inco.ai"
DEFAULT_STATE_PATH = Path.home() / ".cache" / "inco-sync" / "catalog.json"

_FILE_REF = re.compile(r"^\$\{file:(?P<path>[^}]+)\}$")
_ENV_REF = re.compile(r"^\$\{env:(?P<name>[^}]+)\}$")


class SyncError(Exception):
    """A user-facing error: bad config, bad response, or a failed request."""


# --- catalog ---


@dataclass(frozen=True)
class CatalogModel:
    id: str
    display_name: str
    mode: str
    context_length: int | None
    input_price: float | None
    cached_input_price: float | None
    output_price: float | None
    efforts: tuple[str, ...]

    def price_label(self) -> str:
        if self.input_price is None or self.output_price is None:
            return "?"
        return f"${self.input_price:.2f}/${self.output_price:.2f}/1M"

    def to_dict(self) -> dict[str, object]:
        """Serialize in the /v1/models entry shape, so parse round-trips."""
        return {
            "id": self.id,
            "name": self.display_name,
            "mode": self.mode,
            "context_length": self.context_length,
            "pricing": {
                "input": self.input_price,
                "cached_input": self.cached_input_price,
                "output": self.output_price,
            },
            "reasoning": {"efforts": {"supported": list(self.efforts)}},
        }


def _parse_model(entry: dict[str, object]) -> CatalogModel:
    def text(key: str, default: str = "") -> str:
        value = entry.get(key)
        return value if isinstance(value, str) else default

    def opt_int(key: str) -> int | None:
        value = entry.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        return None

    def opt_float(mapping: object, key: str) -> float | None:
        if isinstance(mapping, dict):
            value = mapping.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                return float(value)
        return None

    efforts: tuple[str, ...] = ()
    reasoning = entry.get("reasoning")
    if isinstance(reasoning, dict):
        efforts_map = reasoning.get("efforts")
        if isinstance(efforts_map, dict):
            supported = efforts_map.get("supported")
            if isinstance(supported, list):
                efforts = tuple(e for e in supported if isinstance(e, str))

    return CatalogModel(
        id=text("id"),
        display_name=text("name") or text("id"),
        mode=text("mode", "standard"),
        context_length=opt_int("context_length"),
        input_price=opt_float(entry.get("pricing"), "input"),
        cached_input_price=opt_float(entry.get("pricing"), "cached_input"),
        output_price=opt_float(entry.get("pricing"), "output"),
        efforts=efforts,
    )


def parse_catalog(payload: object) -> list[CatalogModel]:
    if not isinstance(payload, dict):
        raise SyncError("catalog response is not a JSON object")
    data = payload.get("data")
    if not isinstance(data, list):
        raise SyncError("catalog response has no 'data' list")
    models = [_parse_model(entry) for entry in data if isinstance(entry, dict)]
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
        body = error.read().decode("utf-8", "replace")
    except urllib.error.URLError as error:
        raise SyncError(f"request to {url} failed: {error.reason}") from error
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


def apply_fix(config_path: Path, provider: str, plan: FixPlan) -> Path:
    """Rewrite the config per the plan; returns the backup path.

    Surviving entries keep their position and settings (variants, extraPayload, ...);
    new entries are appended as plain `{"modelName": ...}`.
    """
    config = load_config(config_path)
    models = _models_map(config, provider)
    for removal in plan.removals:
        models.pop(removal.key, None)
    for addition in plan.additions:
        if addition.id not in models:
            models[addition.id] = {"modelName": addition.id}

    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    backup = config_path.with_name(f"{config_path.name}.bak-{timestamp}")
    shutil.copy2(config_path, backup)
    tmp = config_path.with_name(f"{config_path.name}.tmp-{os.getpid()}")
    tmp.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, config_path)
    return backup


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


@dataclass(frozen=True)
class PriceChange:
    id: str
    before: tuple[float | None, float | None]
    after: tuple[float | None, float | None]


@dataclass(frozen=True)
class CatalogChange:
    added: tuple[CatalogModel, ...]
    removed: tuple[str, ...]
    price_changes: tuple[PriceChange, ...]


def load_state(state_path: Path) -> list[CatalogModel] | None:
    if not state_path.exists():
        return None
    try:
        payload: object = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    models = payload.get("models")
    if not isinstance(models, list):
        return None
    return [_parse_model(entry) for entry in models if isinstance(entry, dict)]


def state_fetched_at(state_path: Path) -> str | None:
    if not state_path.exists():
        return None
    try:
        payload: object = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if isinstance(payload, dict):
        fetched_at = payload.get("fetched_at")
        if isinstance(fetched_at, str):
            return fetched_at
    return None


def save_state(state_path: Path, catalog: list[CatalogModel]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    payload: object = {
        "fetched_at": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "models": [model.to_dict() for model in catalog],
    }
    state_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def catalog_changes(
    previous: list[CatalogModel] | None, current: list[CatalogModel]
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
                    before=(old.input_price, old.output_price),
                    after=(model.input_price, model.output_price),
                )
            )
    return CatalogChange(
        added=tuple(model for model in current if model.id not in previous_by_id),
        removed=tuple(model.id for model in previous if model.id not in current_ids),
        price_changes=tuple(price_changes),
    )
