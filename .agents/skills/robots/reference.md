# Robot integration, manifest, and GPU E2E reference

Concrete shapes for [SKILL.md](SKILL.md). Always verify against the current source on `main` before copying.

## 1. Lazy package exports (`robots/<robot>/__init__.py`)

Export `get_robot_spec` and `open_session` lazily via `__getattr__` with `if TYPE_CHECKING:` mirrors so `import robots.<robot>` and `enumerate_robots()` never import heavyweight dependencies (`tests/tooling/layout.py` enforces this):

```python
from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from robots.my_robot.robot_spec import get_robot_spec, open_session

__all__ = ["get_robot_spec", "open_session"]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from robots.my_robot import robot_spec

        return getattr(robot_spec, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
```

## 2. Owned daemons vs. borrowed endpoints (`init_runtime`)

Select services with `select_runtime_components` and manage owned processes through `rpent/robots/runtime.py` so startup failure tears down earlier owned daemons and never touches externally started endpoints:

```python
selected = select_runtime_components(args, runtime_specs, requested=components)
daemons: dict[str, ProcessDaemon] = {}
env_daemon, env_rpc = try_spawn_server(daemons, dashboard_events, "env", spawn_env)
try_wait_server(daemons, dashboard_events, "env", env_rpc, env_daemon, timeout_s=120.0)
```

When `components` (`set[str] | None`) is passed by the Dashboard, start only the requested subset and return `(list(daemons.values()), runtime_handles)`. For tool-driven simulator episodes, set `open_episode=episode_provider(__package__)` on `RobotSpec`; if the backend can run without an action model (for example `Code as Policy` or analytic primitives), set `supports_no_am=True`.

## 3. Component manifests, conflicts, and package data (`component.toml`)

- Put integration-only dependencies in `robots/<robot>/component.toml` (or `components/{sim,models,tools,infra}/<name>/component.toml`) using `schema = 2`:
  ```toml
  schema = 2
  name = "robot-my_robot"
  probe = "robots.my_robot"
  planner = true
  requires = ["infra-rlinf"]
  dependencies = [
      "upstream-pkg @ git+https://github.com/RLinf/upstream.git@rpent",
  ]
  ```
- Git refs must be a 40-char commit SHA, a version tag (`v1.2.3`), or a dedicated integration/release branch (`rpent`, `rpent_v<M>.<m>`, `rpent/<name>`, `release/v<M>.<m>`).
- Declare mutually exclusive components in `env_conflicts`, cross-robot imports in `imports` (requires a `requires` relationship between the two robots), and component-local `uv` resolver overrides in `overrides` (following `components/sim/robodojo/requirements/robodojo-override.txt`).
- When adding non-Python data files (`*.yaml`, `*.json`, `*.md`, `*.txt`), add them to `[tool.setuptools.package-data]` in `pyproject.toml` and confirm `MANIFEST.in` includes them so sdist and source-wheel installs work outside the checkout (`.github/workflows/package.yml`).
- Validate locally with `./rpent-install.sh check --all` and `./tests/tooling/run.sh layout`.

## 4. Declarative GPU E2E suites and `driver.py`

Add `tests/e2e_tests/suites/<suite>.toml` declaring `component`, optional `env`/`base_args`/`[setup]`/`[tool_args]`, and one `[[cases]]` entry per action-model backend (`name`, optional `gpus`, `models`, `args`, `env`, `require_env`, `opt_in_env`, `action_tool`, `action_count_field`). `tests/e2e_tests/run_gpu_suite.sh`, `tests/tooling/ci_targets.py`, and `.github/workflows/embodied-gpu-e2e.yml` discover all `suites/*.toml` files automatically.

Preview CI impact and host prerequisites before running GPU jobs:

```bash
python3 .agents/skills/robots/driver.py list
python3 .agents/skills/robots/driver.py plan
python3 .agents/skills/robots/driver.py check-resources <suite|all>
python3 .agents/skills/robots/driver.py dry-run <suite> --mode ci
```
