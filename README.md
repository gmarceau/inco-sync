# inco-sync

[![REUSE status](https://api.reuse.software/badge/github.com/gmarceau/inco-sync)](https://api.reuse.software/info/github.com/gmarceau/inco-sync)

Keep ECA's [Inco](https://platform.inco.ai) provider model list in sync with Inco's live catalog.

Inco restructures its catalog now and then — models get added, removed or renamed (e.g. the
2026-11 switch to explicit `:fast` / `:batch` / `:standard` mode suffixes, which killed
`glm-5.3:fast` and replaced `kimi-k3` with `kimi-k3.1-pro`). ECA chats then fail with
HTTP 404 `model_not_found`. This tool fetches the live catalog (`GET /v1/models`), diffs it
against the `providers.inco.models` map in ECA's `config.json`, and can rewrite the model
list to match — preserving hand-tuned per-model settings such as `variants`.

## Install

Requires [uv](https://docs.astral.sh/uv/) (Python ≥ 3.12) and [go-task](https://taskfile.dev)
for development:

```bash
git clone https://github.com/gmarceau/inco-sync.git
cd inco-sync
uv sync
```

## Usage

```bash
uv run inco-sync check            # diff + what changed since last run
uv run inco-sync fix --dry-run    # show the reconcile plan
uv run inco-sync fix              # apply (asks first, writes a .bak backup)
uv run inco-sync ping             # tiny completion per model, proves the key works
uv run inco-sync catalog          # print the live catalog with prices
```

- `check` — exits `1` when configured models are dead (gone from the catalog); unconfigured
  catalog models are reported informationally. Also reports catalog changes (added / removed /
  price changes) since the previous run, using `~/.cache/inco-sync/catalog.json` as state.
- `fix` — removes dead entries and adds unconfigured catalog models. Surviving entries keep
  their position and settings; new entries are plain `{"modelName": ...}`. A timestamped
  `config.json.bak-*` is written next to the config before rewriting.
- `ping` — sends a minimal chat completion per configured model; distinguishes "model gone"
  (404) from "key has no access" and other errors.
- `catalog` — lists model id, mode, context length and prices.

The API key is resolved from the provider's `key` in ECA's config (`${file:...}`, `${env:...}`
or a plain string) and is never printed. `check` and `catalog` also work without a key (public
catalog); `ping` needs one.

Errors — `misty_config.ConfigError` for the settings files, `CLIError` / `SyncError` for
ECA-config/API failures — are printed to stderr by the top-level entry point, which exits 2.

## Configuration: `config/default.yml` + `config/local.yml`

Settings are loaded with [misty-config](https://github.com/gmarceau/misty-config-py).
Project settings live in `config/default.yml` (committed). A gitignored
`config/local.yml` is deep-merged over it (all current keys are scalars, so a
key in `local.yml` simply replaces the default). A value of the exact form
`${VAR}` is read from the environment; an unset variable is an error. CLI flags
win over both:

```text
--config/--provider/--state/--timeout/--base-url  >  config/local.yml  >  config/default.yml
```

Keys: `eca_config_path`, `provider`, `base_url`, `state_path`, `timeout`
(`~` in paths is expanded). The merged settings are validated by a frozen
pydantic model (`extra="forbid"`): a missing key, a wrong type, or a typo'd
key raises a clear error at load, not deep inside a command.

Typical `config/local.yml` (e.g. routing the tool through the Inco logging
proxy while debugging, keeping it out of git):

```yaml
base_url: http://127.0.0.1:8788
timeout: 120
```


## Readjusting when Inco changes something

1. Symptom: a chat or subagent fails with
   `The model 'X' does not exist or your key has no access to it` (404 `model_not_found`).
2. Run `inco-sync check` (or the `/inco-sync` command in ECA): it names the dead entries,
   what the catalog offers now, and the prices.
3. Run `inco-sync fix`, or edit `~/.config/eca/config.json` by hand.
4. ECA hot-reloads model entries — no restart needed; new chats can use the models
   immediately.
5. When a `:fast` tier disappears, consider a `reasoning_effort` variant on the standard
   model instead (see the `glm-5.3` `variants` in ECA's config).

## Development

```bash
task check   # pytest + mypy --strict
```

## License

[GPL-3.0-or-later](LICENSE) — © Guillaume Marceau.
