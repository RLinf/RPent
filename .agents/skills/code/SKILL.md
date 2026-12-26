---
name: code
description: "RPent code, tests, tools, and CI (rpent/, robots/, components/, tests/, .github/, pyproject.toml, setup.py, MANIFEST.in, .pre-commit-config.yaml, rpent-install.sh, any .py or .sh file): read before writing or changing them, then check and verify the change. Covers RPent's design patterns (extension points, containment, daemon ownership, lazy imports, no unnecessary protection code, stateless ToolSpec, rpent/spatial purity), code conventions, offline CPU unit-test layout, license headers, and verification evidence. Use before adding or changing a planner, session, toolkit, code policy, spatial helper, robot adapter, evaluation hook, CLI/Dashboard path, or test, and to check or verify such a change."
paths:
  - rpent/**
  - robots/**
  - components/**
  - tests/**
  - .github/**
  - pyproject.toml
  - setup.py
  - MANIFEST.in
  - .pre-commit-config.yaml
  - rpent-install.sh
  - "**/*.py"
  - "**/*.sh"
---

# Code

RPent's design patterns live in [patterns.md](patterns.md), and the rules CI and reviewers enforce live in [AGENTS.md](../../../AGENTS.md). This skill says what to read before changing code, checks the change afterwards, and guides test selection and verification. Robot integration contracts, packaging extras, and GPU e2e wiring belong to the [robots](../robots/SKILL.md) skill, and docs and README highlights to the [docs](../docs/SKILL.md) skill.

## Write

1. Find the closest current sibling on `main` and start from it (`git log <base> -- <dir>` shows which sibling is recent, so you follow current contracts rather than legacy code).
2. Plug into the extension point the component kind already has (AGENTS.md § Extending RPent) instead of adding robot- or planner-name branches to shared code. Keep PRs vertically sliced: every new public function, class, hook, or parameter should have a real in-PR production caller (otherwise keep it private, reuse an existing helper under `rpent/utils/` or sibling modules, or land it with the consumer PR).
3. Read [patterns.md](patterns.md): its design philosophy first, then the Design, Code, and Tests patterns that apply to the change.
4. Mirror the production module layout under `tests/unit_tests/` (`rpent/`, `robots/<robot>/`, `components/`, `installs/`, `tooling/`, `skills/`), test through the public contract offline on CPU, and mock only external edges ([Testing and CI](https://rpent.readthedocs.io/en/latest/rst_source/development/testing.html)).
5. Keep optional simulator, VLA, and hardware imports inside the function or branch that uses them so `import rpent`, `enumerate_robots()`, and `rpent --help` work in a core-only environment.
6. Before you finish, go through [mistakes.md](mistakes.md), run the check below, and run the relevant unit tests.

## Check

```bash
python3 .agents/skills/code/check.py              # read-only checks on files changed against main
python3 .agents/skills/code/check.py --fix        # auto-fix via pre-commit / ruff --fix + format
python3 .agents/skills/code/check.py --ci         # repo-wide init + layout gate
python3 .agents/skills/code/check.py FILE ...
python3 .agents/skills/route.py test tests/unit_tests/... -v  # run pytest in local/main-worktree venv
```

Findings use the shared format of [README.md](../README.md#findings):

| Rule | Severity | Reports |
|---|---|---|
| `code/pre-commit` | major | read-only `ruff check --preview` and `ruff format --check` fail (default), or `pre-commit run --files` fails when `--fix` is explicitly passed |
| `code/layout` | major | `tests/tooling/layout.py` reports an unregistered `rpent/` top-level package (`CORE_TOP_LEVEL_PACKAGES`), component manifest omission, layer import boundary, `rpent/spatial` purity, `pydantic_ai` isolation, or lazy `__init__.py` violation (runs automatically in default read-only mode and under `--ci`) |
| `code/init` | major | a directory with Python files under `rpent/`, `robots/`, or `components/` without `__init__.py` |
| `code/license` | major or minor | a new Python file without `# Copyright <year> The RPent Authors.` (major), or with a year other than the current one (minor) |
| `code/defensive-attr-probe` | major or minor | an added `hasattr` or 3-arg `getattr(..., default)` in `rpent/` product code (`major` when probing `self`, `minor` otherwise — reserve for optional external/runtime-version APIs, never to appease mocks/stubs) |
| `code/no-print` | major | an added `print(...)` call in `rpent/` runtime code outside `rpent/cli/`, intentional terminal-I/O modules, `if __name__ == "__main__":` blocks, or lines marked `# noqa: T201` |
| `code/unconsumed-symbol` | minor | a newly added public `def`/`class` under `rpent/`, `robots/`, or `components/` with no non-test caller (wire a production caller, privatize with `_`, or explain the follow-up consumer in the PR description) |
| `code/test-layout` | minor | a new `test_*.py` file placed directly under `tests/unit_tests/` instead of a component subdirectory |
| `code/shell-syntax` | critical | a changed shell script that fails `bash -n` |

Then judge what a script cannot decide, comparing every changed function against its version on `main` ([mistakes.md](mistakes.md) lists the concrete forms):

- [ ] Shared orchestration code (`rpent/cli/`, `rpent/dashboard/`, `rpent/session/`, `rpent/tools/`, `rpent/code_policy/`) gains no branch that names a specific robot or planner, and `rpent/planner/` gains no robot-specific branch (patterns.md § Generalize; don't special-case, § Contain component code).
- [ ] Each resource has one owner, the fix solves the root cause at the owning layer rather than stacking symptom patches, and no brittle string-parsing or error-message heuristics replace explicit types or parsers (§ Small abstractions with one owner, § Fix at the owning layer).
- [ ] Owned daemons register via `rpent/robots/runtime.py` (`select_runtime_components`, `try_spawn_server`, `try_wait_server`, `stop_owned_daemons`), tear down on partial startup failure, and never stop borrowed external endpoints (§ Small abstractions with one owner).
- [ ] Public APIs are minimal and intuitive with no protection code for states callers cannot produce, no bypass kwargs (`ignore_*`/`skip_*`/`allow_*`) or defensive bloat, validation once at the owning boundary, and no `getattr`/`hasattr` weakening for incomplete mocks (§ No unnecessary protection code).
- [ ] Behavior is preserved across supported planners under `rpent/planner/` (`api`, `claude_code`, `codex`, `gemini_cli`, `opencode`, `flash`), CLI and Dashboard entry points, and robots, or the difference is named, documented, and tested (§ Preserve behavior).
- [ ] No new function, field, CLI flag, or prompt variable without a non-test caller or consumer, and no drive-by edits outside the task scope.
- [ ] Code conventions hold: `rpent.utils.logging.get_logger()` instead of `print`, concrete type hints (`if TYPE_CHECKING:`, `@overload`, minimal `Any`) and Google-style docstrings on public APIs, brief phase comments on core hot paths, concise contract comments elsewhere, and error messages stating expected vs. found (§ Code).
- [ ] Tests fail without the change, run offline on CPU, use real objects or local loopback transports, and never weaken assertions (§ Tests).

## Verify

Before opening a pull request, run the repository checks in an isolated environment ([CONTRIBUTING.md](../../../CONTRIBUTING.md), [Testing and CI](https://rpent.readthedocs.io/en/latest/rst_source/development/testing.html)):

```bash
pre-commit run --all-files
pytest tests/unit_tests -v
```

When changing `rpent/planner/`, `rpent/prompt/`, `rpent/tools/`, or `rpent/code_policy/`, always run the cross-planner and prompt/tool contract suites (`pytest tests/unit_tests/rpent/planner/test_planner_matrix_contracts.py tests/unit_tests/robots/test_prompt_contracts.py -v`) alongside the modified module's unit tests.

Inspect any files rewritten by hooks and re-run affected tests. Note that [unittest.yml](../../../.github/workflows/unittest.yml) runs `infra-unit_cpu` across Python 3.10–3.12; one local environment does not cover the whole matrix.

When reporting validation evidence:

- Record the revision or working diff, exact commands, environment, results, artifact paths, and skipped checks with reasons.
- Distinguish a failed check from unavailable prerequisites and from an untested path.
- Keep bounded integration checks (action execution, recorded `finish`, saved artifacts, owned-daemon cleanup) distinct from native task success (`terminated`). Never infer task success from planner prose or a clean exit code.
