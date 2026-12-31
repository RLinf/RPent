---
name: robots
description: "RPent robot integrations, component manifests, installer, packaging, layout, and GPU e2e (robots/, components/, cli/, rpent/robots/, rpent/components/, rpent/install/, rpent/cli/{checkout,entry,install}.py, requirements/install.sh, rpent-install.sh, pyproject.toml, setup.py, MANIFEST.in, tests/e2e_tests/, tests/tooling/, GPU/package workflows): add or extend a robot integration's RobotSpec, Env/VLA, toolkit, prompt, runtime, component.toml manifest, packaging metadata, and GPU e2e suites, then check and verify them. Use before editing any robot/component package, manifest, installer, packaging rule, layout checker, or e2e suite."
paths:
  - robots/**
  - components/**
  - cli/**
  - rpent/robots/**
  - rpent/components/**
  - rpent/install/**
  - rpent/cli/checkout.py
  - rpent/cli/entry.py
  - rpent/cli/install.py
  - requirements/install.sh
  - rpent-install.sh
  - pyproject.toml
  - setup.py
  - MANIFEST.in
  - tests/e2e_tests/**
  - tests/tooling/**
  - ".github/workflows/embodied-gpu-e2e*.yml"
  - .github/workflows/optin-gpu-e2e.yml
  - .github/workflows/package.yml
---

# Robots, Components, Packaging, and GPU E2E

Each concrete robot integration lives under `robots/<robot>/` and plugs into RPent through `RobotSpec`, stateless `ToolSpec` / `Toolkit`, shared RPC facades (`rpent/components/`), and shared daemon helpers (`rpent/robots/runtime.py`). Component dependencies, Python bounds, overrides, and conflicts live in `component.toml` (`schema = 2`) manifests under `robots/` and `components/{sim,models,tools,infra}/`, installed via `./rpent-install.sh` (`rpent/install/`). Repository import boundaries are enforced by `tests/tooling/layout.py`, packaging splits core wheel vs. source/sdist in `setup.py` and `MANIFEST.in`, and GPU suites run through `tests/e2e_tests/run_gpu_suite.sh`, `tests/tooling/ci_targets.py`, and `.github/workflows/{embodied-gpu-e2e,optin-gpu-e2e}.yml`. Concrete shapes live in [reference.md](reference.md).

## Conventions

1. **Reuse RPent and RLinf components first.** Start with [add_robot.rst](../../../docs/source-en/rst_source/development/add_robot.rst), [add_primitive.rst](../../../docs/source-en/rst_source/development/add_primitive.rst), and [add_action_model.rst](../../../docs/source-en/rst_source/development/add_action_model.rst), then read `rpent/robots/robot_spec.py`, `rpent/robots/base.py`, `rpent/robots/runtime.py`, and the closest current sibling under `robots/`. Prefer RLinf's supported Env/VLA implementations with thin RPent adapters; explain any necessary divergence in the PR.
2. **Contain robot-specific policy in `robots/<robot>/`.** Never add robot-name branches to `rpent/cli/`, `rpent/dashboard/`, `rpent/planner/`, `rpent/session/`, or `rpent/code_policy/`. Use `RobotSpec` hooks and capability flags (`validate_args`, `prepare_memory`, `prepare_prompt_vars`, `resolve_dashboard`, `finalize_run`, `run_flash`, `flywheel`, `open_episode`, `is_real_robot`, `supports_exploration`, `supports_human_interactive_exploration`, `supports_no_am`). Keep layer boundaries clean (`tests/tooling/layout.py`): no `pydantic_ai` in `rpent/tools/`, `components/sim/`, or `robots/`; no `rpent.tools`/`rpent.prompt`/`rpent.planner` in `components/sim/` or robot env servers.
3. **Keep package imports lazy.** `robots/<robot>/__init__.py` must export via `__getattr__`, `components/models/<name>/__init__.py` must avoid eager runtime imports, and `robot_spec.py` must not import simulator, VLA, perception, or hardware SDK packages at module top level. `import rpent`, `enumerate_robots()`, and `rpent --help` must work in `infra-minimal` and in the core wheel.
4. **Make daemon ownership explicit.** Filter services with `select_runtime_components`, spawn and wait through `try_spawn_server` and `try_wait_server`, roll back earlier owned daemons on startup failure via `stop_owned_daemons`, handle Dashboard component subsets cleanly, and never terminate borrowed external endpoints.
5. **Pin component dependencies in `component.toml`.** Put integration-only dependencies in `component.toml` (`schema = 2`) under `robots/<robot>/` or `components/{sim,models,tools,infra}/<name>/`, never in `pyproject.toml` (only core runtime dependencies and the `planner` extra belong in `pyproject.toml`). Pin git dependencies to a 40-char commit SHA, version tag (`v1.2.3`), or integration/release branch (`rpent`, `rpent_v<M>.<m>`, `rpent/<name>`, `release/v<M>.<m>`). Declare incompatible components in `env_conflicts`, cross-robot imports in `imports`, and component-local resolver overrides in `overrides`. Keep `[tool.setuptools.package-data]` in `pyproject.toml` and `MANIFEST.in` in sync for non-Python assets (`*.yaml`, `*.json`, `*.md`, `*.txt`). RPent targets Linux `x86_64` only, so `component.toml` manifests omit platform fields and installer resolution stays fixed to `x86_64-manylinux` (`PLATFORM_TAG` in `rpent/install/resolve.py`).
6. **Declare E2E suites in `tests/e2e_tests/suites/<name>.toml`.** GPU CI (`run_gpu_suite.sh`, `suite.py`, `ci_targets.py`, and `.github/workflows/embodied-gpu-e2e.yml`) auto-discovers every `suites/*.toml` file. Add one `[[cases]]` entry per action-model backend, use relative `assets/`/`models/`/`venvs/` paths and `{gpu}`/`{gpuN}` placeholders, and document prerequisites in the simulator guide.

## Write

### Add or extend a robot integration

1. **Package exports (`robots/<robot>/__init__.py`).** Expose `get_robot_spec` and `get_toolkit` lazily via `__getattr__` with `if TYPE_CHECKING:` mirrors (as in `robots/libero/__init__.py` and `robots/robotwin/__init__.py`).
2. **Spec and config (`robots/<robot>/robot_spec.py`).** Populate `RobotSpec` and `RunConfig` for identity, prompts, CLI args (`add_cli_args`, `validate_args`), config parsing (`parse_config`), and runner hooks (`open_episode`, `supports_no_am`, `finalize_run`, etc.). Inspect current fields in `rpent/robots/robot_spec.py` instead of copying a stale sibling.
3. **Env/VLA RPC adapters.** Reuse `BaseEnvClient`/`BaseEnvFacade` and, when needed, `BaseVLAClient`/`BaseVLAFacade`. Match both sides of RPC routes, observation and action formats, reset/session semantics, and server constraints.
4. **Toolkit and primitives.** Define stateless `ToolSpec` declarations (`rpent/tools/base.py`) and register them on `Toolkit` without importing `pydantic_ai`. Reuse `rpent/spatial/` for geometry/projection, `rpent/tools/robot/` + `rpent/tools/perception.py` for shared RGB-D observation storage and `back_project`/`segment`, and `components/tools/geometry/` when an opt-in geometry sub-agent is needed. Keep large observations out of tool-result text, mark `execution_uncertain = True` when a failed call may have mutated state, and check tool exposure across supported planners.
5. **Prompts.** Build `PromptBundle` from robot-owned templates. Verify rendered variables, tool names, and concise instructions, following [docs](../docs/SKILL.md) for prose quality.
6. **Runtime lifecycle.** Implement `init_runtime` with `rpent/robots/runtime.py` helpers for both complete CLI startup and selected Dashboard component subsets. Keep robot-specific result schemas in `finalize_run`.
7. **Manifests, packaging, tests, and docs.** Add or update `component.toml` (plus `pyproject.toml` `[tool.setuptools.package-data]` / `MANIFEST.in` for non-Python assets), add offline unit tests under `tests/unit_tests/robots/<robot>/`, add a declarative GPU e2e suite under `tests/e2e_tests/suites/<robot>.toml`, and update paired EN/ZH docs and README highlights ([docs](../docs/SKILL.md)).

## Check

```bash
./tests/tooling/run.sh static                       # authoritative CI static gate (exports, lazy imports, packaging, e2e suites, shell syntax)
python3 .agents/skills/robots/check.py              # files changed against main
python3 .agents/skills/robots/check.py --ci         # repo-wide CI static gate (static + manifests + layout)
python3 .agents/skills/robots/check.py --ci-static  # backward-compatible alias for static checks only
python3 .agents/skills/robots/check.py FILE ...
```

Global install/runtime path triggers live in `tests/tooling/ci_paths.py` (shared by `tests/tooling/ci_targets.py` and `tests/tooling/static_checks.py`). In [unittest.yml](../../../.github/workflows/unittest.yml)'s `static` job, `./tests/tooling/run.sh static` runs alongside `./tests/tooling/run.sh layout` and `./rpent-install.sh check --all` (`static_checks.py` checks lazy imports on `robots/` entries, while `tests/tooling/layout.py` checks lazy entries across both `robots/` and `components/models/`).

Findings use the shared format of [README.md](../README.md#findings):

| Rule | Severity | Reports |
|---|---|---|
| `robots/manifest` | major | invalid `component.toml` schema, unpinned/generic git ref, unknown `requires`/`env_conflicts`/`imports`, missing override file, or unresolvable component dependency graph (`rpent.install`) |
| `robots/layout` | major | unregistered `rpent/` top-level package (`CORE_TOP_LEVEL_PACKAGES`), component manifest omission, layer import-direction violation, `rpent/spatial` purity break, `pydantic_ai` leak, env-server agent import, or eager `robots/*`/`components/models/*` `__init__.py` (`tests/tooling/layout.py`) |
| `robots/exports` | major or critical | a Python package under `robots/<name>/` whose `__init__.py` does not expose both `get_robot_spec` and `get_toolkit` (or has a syntax error) |
| `robots/lazy-import` | major | a top-level import of an optional simulator, VLA, perception, or hardware SDK package in `robots/<name>/__init__.py` or `robot_spec.py` |
| `robots/packaging` | major or critical | `pyproject.toml` invalid TOML, unpinned git dependencies, or invalid `[tool.setuptools.package-data]`/`[tool.uv] conflicts`, or broken `setup.py` / `MANIFEST.in` package discovery |
| `robots/e2e-syntax` | critical | a changed shell script under `tests/e2e_tests/`, `tests/tooling/`, or `rpent-install.sh` that fails `bash -n` |
| `robots/e2e-targets` | major or critical | invalid TOML, missing `component` or `cases`, duplicate/missing case `name`, unknown component/model name in `suites/*.toml`, `{gpuN}` exceeding `gpus`, or placeholder paths |

Then judge what the script cannot:

- [ ] No robot-specific logic leaked into shared `rpent/` modules; existing RLinf/RPent Env/VLA/runtime/spatial/artifact helpers are reused.
- [ ] Startup failure tears down every earlier owned daemon and leaves borrowed endpoints running.
- [ ] Tool schemas, handlers, structured action specs, and rendered prompts agree on every tool name and placeholder across supported planners (including `Code as Policy` when supported).
- [ ] Offline unit tests cover config, CLI args, dispatch, prompts, and lifecycle without requiring the robot component; real-component and policy-chain checks exist for simulator integrations.
- [ ] Paired EN/ZH simulator or real-world robot guides and [Testing and CI](https://rpent.readthedocs.io/en/latest/rst_source/development/testing.html) match actual `component.toml` install commands, env vars, and flags.

## Verify

1. **Read-only CI plan and resource preflight** (runs offline in ~1 second via [driver.py](driver.py)):

   ```bash
   python3 .agents/skills/robots/driver.py list
   python3 .agents/skills/robots/driver.py plan
   python3 .agents/skills/robots/driver.py check-resources <suite|all>
   python3 .agents/skills/robots/driver.py dry-run <suite> --case <case>
   ```

2. **Offline unit tests and static checks** (always required before PR):

   ```bash
   ./tests/tooling/run.sh layout
   ./rpent-install.sh check --all
   pytest tests/unit_tests/rpent/robots/ tests/unit_tests/installs/ tests/unit_tests/tooling/ tests/unit_tests/robots/<robot>/ -v
   ```

3. **Supported GPU e2e suites** (on a host with dedicated NVIDIA GPU(s), EGL, and target checkpoints/assets; check `nvidia-smi` first and never interrupt another user's job; single-GPU suites take one ordinal like `0`, while multi-GPU suites such as `robodojo` and `all` need two like `0,1`):

   ```bash
   export CUDA_VISIBLE_DEVICES=0  # Use e.g. 0,1 for 2-GPU suites (robodojo) or all
   export MUJOCO_GL=egl
   export PYOPENGL_PLATFORM=egl
   bash tests/e2e_tests/run_gpu_suite.sh \
     <suite|all> \
     /path/to/new-output-dir \
     /path/to/new-venv-root
   ```

   To debug one case inside an existing environment (`./rpent-install.sh install robot-<name> infra-dev --venv .venv-<name>-dev`):

   ```bash
   CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl \
     RPENT_E2E_SUITE=<suite> RPENT_E2E_CASE=<case> \
     .venv-<name>-dev/bin/python -m pytest tests/e2e_tests/test_suites.py -v
   ```

   Inspect JUnit XML, server logs, `tool-coverage.json`, and `*-daemon-cleanup.txt` in the output directory. For opt-in suites such as `optin-gpu-e2e.yml` (`robot-robodojo-xpolicylab`), [EFE](../../../tests/e2e_tests/efe/), and [dual Franka](../../../tests/e2e_tests/dual_franka/), check prerequisites before running.

4. **Distinguish integration from task success.** A bounded policy-chain test proves action execution, recorded `finish`, saved state/observation artifacts, and owned-daemon cleanup; report native environment success (`terminated` or benchmark verifier reward) separately.

## When to stop and ask

Stop and ask the user when a component dependency conflicts with a core RPent or `planner` pin (`pydantic`, `fastapi`, `numpy`, `pydantic-ai-slim`, `huggingface_hub`) and neither `env_conflicts` nor a component-local `overrides` file is clearly right; when required simulator assets or checkpoints are unavailable for requested GPU verification; or when physical robot hardware requires operator supervision.
