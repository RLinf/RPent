# Mistakes agents make in RPent code

Coding agents repeat a small set of mistakes in RPent, and reviewers send them back each time. Check this list before reporting a change as done. Each entry names the mistake, the fix, and the rule in [patterns.md](patterns.md) or [AGENTS.md](../../../AGENTS.md).

## Design

| Mistake | Fix | Rule |
|---|---|---|
| A branch in `rpent/cli/`, `rpent/dashboard/`, `rpent/session/`, `rpent/tools/`, or `rpent/code_policy/` that checks `robot == "..."` or `planner == "..."` | Put the behavior behind a `RobotSpec` hook/flag, `Toolkit` method, or `Planner` method | patterns.md § Generalize; don't special-case |
| Copying an existing Env/VLA client, server, or toolkit with minor edits for a new robot | Reuse or parameterize `BaseEnvClient`/`BaseEnvFacade`/`BaseVLAClient`/`BaseVLAFacade` or `Toolkit` | § Generalize; don't special-case |
| Spawning a daemon before registering it in `daemons`, or tearing down an externally provided endpoint | Select with `select_runtime_components`, register via `try_spawn_server`/`try_wait_server` (`rpent/robots/runtime.py`), and stop only owned daemons | § Small abstractions with one owner |
| Treating planner `finish` or a clean CLI exit as benchmark task success | Report native environment `terminated`/verifier outcome separately from bounded `finish` completion | AGENTS.md § Runtime ownership and success semantics |
| Putting robot-specific prompts, coordinate transforms, or simulator quirks in shared `rpent/` modules, or importing `pydantic_ai` in `rpent/tools/` / `robots/` / `components/sim/` | Keep robot policy in `robots/<robot>/`, pure geometry in `rpent/spatial/` (stdlib + NumPy only), and verify with `tests/tooling/layout.py` | § Contain component code |
| Fixing a shared RPC, session, or toolkit bug only in one robot adapter, or stacking repeated edge-case patches over a flawed boundary | Fix the owning layer or underlying abstraction in `rpent/` so all robots and planners benefit | § Fix at the owning layer |
| Brittle string parsing, error-message substring matching, or magic-prefix heuristics | Use an explicit enum, dataclass, protocol field, or existing authoritative parser | § Fix at the owning layer |
| Public constructors cluttered with internal buffer sizes or tuning knobs (`*_bytes`, `*_threshold*`) | Keep internal constants private with sensible defaults; expose only caller-facing choices | § Small abstractions with one owner |
| A refactor that changes behavior on an untouched planner (`rpent/planner/`: `api`, `codex`, `claude_code`, `gemini_cli`, `opencode`, `flash`), Code as Policy, or Dashboard path | Trace every entry point and planner against `main`; name, document, and test intended differences | § Preserve behavior |
| Shipping new public functions, classes, hooks, or parameters with zero in-repo production callers (horizontal split without a consumer), or adding overlapping helpers instead of extending an existing one | Wire a production caller in the same PR, keep internal helpers private (`_name`), reuse `rpent/utils/` / sibling helpers, or land with the consumer PR (`code/unconsumed-symbol` warns on these) | § Small abstractions with one owner |
| Adding a new status string literal or physical threshold default (such as normalized `[0, 1]` gripper tolerances) without checking sibling dataclasses or metric robots | Reuse sibling status vocabularies (e.g. `ServoResult.status`) and validate/document units across both normalized and metric robots | § Small abstractions with one owner |
| Mutating in-flight synchronization state (`Event`, `Condition`, `in_flight` map) without `try ... finally` wakeup/cleanup, or adding a batch path (`batch_*`, `execute_readonly_batch`) that diverges from single-call budget, cancellation, `reset()`, or error semantics | Always notify waiters (`done.set()`) and clean up inside `try ... finally`; enforce identical budget, cancellation, episode-reset, and error contracts on single and batch paths | § Small abstractions with one owner |

## Defensive and dead code

| Mistake | Fix | Rule |
|---|---|---|
| `hasattr`, `getattr(x, "y", None)`, `isinstance` ladders, or `None` checks for guaranteed internal contracts | Trust internal contracts; validate external inputs once at the owning boundary | § No unnecessary protection code |
| Replacing `obj.attr` with `getattr`/`hasattr` or adding fallback guards in product code so incomplete test mocks pass | Keep direct member access; construct the real object or satisfy its contract in the test | § No unnecessary protection code |
| `try: ... except Exception:` that logs and continues in a broken state, bare `except: pass`, or wrapping arbitrary exceptions into a broad `RuntimeError` that outer tool handlers silently turn into `ToolResult` errors | Let unexpected errors propagate, or raise a dedicated typed exception with `raise ... from exc` | § No unnecessary protection code |
| Retries, `time.sleep` waits, background sweep threads, cascading bypass kwargs (`ignore_*`/`skip_*`/`allow_*`), or compatibility shims for unproven failures | Enforce ownership at the boundary and fail fast, or add a test demonstrating the failure | § No unnecessary protection code |
| Unused helpers, CLI flags, prompt variables, or commented-out code | Delete them | patterns.md § Code |
| Returning base64 images or huge arrays in tool-result text | Save artifacts to disk and return concise paths/metadata | § Prompts and tool contracts |

## Conventions

| Mistake | Fix | Rule |
|---|---|---|
| Top-level import of `torch`, `mujoco`, `robosuite`, `libero`, `openpi`, `rlinf`, `sam3`, `isaacsim`, or hardware SDKs | Import optional dependencies inside the function or branch that uses them | AGENTS.md § Optional dependencies and lazy imports |
| `print(...)` in runtime code | Use `rpent.utils.logging.get_logger(...)` | AGENTS.md § Logging and errors |
| Hardcoded machine paths, GPU indices, ports, or API keys | Read from CLI args, config, or environment variables | patterns.md § Code |
| Comments that narrate code, record PR review IDs (`F1`, `F2`), or tell fix history; or complex RPC/scheduler/planner hot paths with no phase comments | State contracts/invariants concisely, and add brief phase comments on core hot paths | AGENTS.md § Comments and docstrings |
| Public functions or classes without concrete type hints or Google-style docstrings, or overuse of `Any` | Add concrete types (`Literal`, `Protocol`, `TypedDict`, `@overload`, `if TYPE_CHECKING:`) and Google-style docstrings | AGENTS.md § Ruff, types, and style |
| New Python file without `# Copyright <year> The RPent Authors.`, or Python directory without `__init__.py` | Add them; `code/check.py` reports both | AGENTS.md § Package layout and headers |

## Accuracy

| Mistake | Fix |
|---|---|
| Guessing a flag, tool name, prompt placeholder, or RPC route from memory | Read the owning code and grep all callers before using it |
| Renaming a public symbol, CLI flag, or tool schema without updating callers, prompts, tests, and EN/ZH docs | Search the whole repository and update all references in the same change |

## Tests

| Mistake | Fix | Rule |
|---|---|---|
| Dumping a new `test_*.py` directly under `tests/unit_tests/` | Place it under `tests/unit_tests/{rpent,robots/<robot>,components,installs,tooling,skills}/` | [Testing and CI](https://rpent.readthedocs.io/en/latest/rst_source/development/testing.html) |
| Unit tests that require GPUs, network access, model checkpoints, or simulator extras | Keep `tests/unit_tests/` offline on CPU with local loopback or edge fakes; put GPU checks under `tests/e2e_tests/` | AGENTS.md § Tests |
| Tests that mostly assert mocks were called or mirror internal implementation details | Test observable behavior through the public contract | patterns.md § Tests |
| Weakening an assertion or skipping a failing test so CI goes green | Fix the underlying bug, or explain to the user why the contract changed | CONTRIBUTING.md § Project red lines |
| Writing vacuous tests that still pass if the fix or check is removed (e.g. placing a line-threshold test in an always-triggered path, matching a wrong path/token, or omitting negative/empty cases) | Pair positive and negative/boundary assertions in the same test (below vs. above threshold, empty `frozenset()`, leading `-`, invalid inputs) so reverting the fix fails the test | AGENTS.md § Tests |
| Writing skill, tooling, or CLI scripts that assume Python 3.11+, installed optional packages, a local `main` branch, repo-root `CWD`, or online `uv` access | Support Python 3.10 (`tomli` fallback), degrade with `skipped:` when optional deps are missing, handle detached/shallow checkouts, resolve paths against `root`, and pass `--flag="$VAL"` for untrusted values | AGENTS.md § Optional dependencies and lazy imports |

## Process

| Mistake | Fix |
|---|---|
| Starting before checking the closest current sibling on `main` and open PRs/issues | Inspect `main` and open PRs first |
| Reporting done without running checks, or claiming skipped tests passed | Run `python3 .agents/skills/route.py check` and `pytest tests/unit_tests -v`, reporting exact commands and results |
| Leaving `TODO(agent)` or placeholder code | Finish it or stop and ask; document known limits in the PR description |
| Pushing, opening/editing a PR, or posting a review without user approval | Wait for explicit user approval after previewing the content |
