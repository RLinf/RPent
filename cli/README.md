# rpent-cli

Zero-dependency global CLI launcher for [RPent](https://github.com/RLinf/RPent).

Built with an in-tree stdlib-only PEP 517/660 backend (`requires = []`), so
installation works completely offline without downloading build dependencies.

Install once outside your robot virtual environments so `rpent` is available
before any `.venv-*` exists and stays in sync with your current checkout:

```bash
uv tool install --offline ./cli      # or: pip install --no-build-isolation ./cli
```

Then run RPent commands inside a checkout (or with `RPENT_REPO_ROOT` /
`--root <dir>`). Prefer placing `--root` and `--venv` after `<command>`:

```bash
rpent install --robot libero --venv .venv-libero
rpent list --root /path/to/RPent
rpent doctor --venv .venv-libero
rpent run --venv .venv-libero --robot libero --suite libero_spatial --task 0 --seed 0
rpent check-llm --venv .venv-libero --planner api --model anthropic:claude-opus-4-8
```

Legacy forms (`rpent --venv .venv-libero ...`, `rpent --robot ...`) remain
supported.
