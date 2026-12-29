# rpent-cli

Zero-dependency global CLI launcher for [RPent](https://github.com/RLinf/RPent).

Install once outside your robot virtual environments so `rpent` is available
before any `.venv-*` exists and stays in sync with your current checkout:

```bash
uv tool install ./cli      # or: pip install ./cli
```

Then run RPent commands inside a checkout (or with `RPENT_REPO_ROOT` set):

```bash
rpent install --robot metaworld
rpent doctor --robot metaworld
rpent run --robot metaworld --task reach-v3 --planner api --model openai:gpt-5.5
```

Or target an explicit virtualenv with `--venv`:

```bash
rpent install --robot libero --venv .venv-libero
rpent doctor --venv .venv-libero
rpent run --venv .venv-libero --robot libero --suite libero_spatial --task 0 --seed 0
rpent --venv .venv-libero check-llm --planner api --model anthropic:claude-opus-4-8
```
