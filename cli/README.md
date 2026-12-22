# rpent-cli

Lightweight, zero-dependency launcher for the unified `rpent` CLI. It locates
the active RPent repository checkout (`--root > cwd > RPENT_REPO_ROOT`) and
delegates to `rpent.cli.entry` before any robot virtual environment exists.

## Install

Requires a local Python `>=3.10` interpreter when run with `--offline`:

```bash
uv tool install --offline ./cli      # or: pip install --no-build-isolation ./cli
```

## Usage

Place all command options (including `--root` and `--venv`) after `<command>`:

- **Environment commands** (`install`, `list`, `check`, `doctor`) run inside a
  checkout (or pass `--root <dir>` / set `RPENT_REPO_ROOT`). `--venv` applies
  only to `install` and `doctor`.
- **Runtime commands** (`run`, `check-llm`, `memory`, `flywheel`) accept
  `--venv <dir>` (not `--root`). Outside a checkout, the launcher delegates
  only runtime commands to `--venv <dir>` or the active `VIRTUAL_ENV`.

```bash
rpent install --robot libero --venv .venv-libero
rpent list --root /path/to/RPent
rpent doctor --venv .venv-libero
rpent run --venv .venv-libero --robot libero --suite libero_spatial --task 0 --seed 0
rpent check-llm --venv .venv-libero --planner api --model anthropic:claude-opus-4-8
```
