# PR review checklist

Checklist for steps 2–4 of [SKILL.md](SKILL.md), ordered by finding category. Architectural patterns live in [code/patterns.md](../code/patterns.md); area checks live in `code`, `robots`, and `docs`. Cross-reference `main` via `git show "$BASE:<path>"` and `git grep "<pattern>" "$BASE"`, citing `path:line` on `$PR_HEAD` (plus `main:path:line` for cross-checks).

> **Verification rule (including blind-pass subagents):**
> - Before reporting any finding that cites an untouched file, symbol, camera/tool name, or parameter name, directly read or `git grep` that file on `$PR_HEAD`—never fill in untouched-file identifiers from memory.
> - Re-verify every cited `path:line` (including those returned by blind-pass subagents) against line-numbered source on `$PR_HEAD` before reporting or posting—never estimate line numbers.
> - For every `critical` or `major` logic finding, quote and evaluate the complete multi-line conditional expression and run a minimal local Python probe when feasible.
> - Check `preflight.py`'s `untouched_subclasses` and `untouched_siblings` lists alongside `untouched_consumers` whenever a diff modifies shared base classes or updates multiple robots or planners.

## correctness

- [ ] **Logic & boundaries**: off-by-one, inverted conditions, wrong defaults, swapped args, mutated shared state, empty/`None` inputs, missing optional config, first/last step, timeout/step limit, real-robot vs. simulator reset semantics.
- [ ] **Concurrency, cancellation & RPC**: cancellation of queued/active tool calls (`Toolkit._scheduler`, `ToolCancelled`), concurrent MCP tool serialization, 2-tier msgpack/JSON RPC framing and localhost proxy bypass, thread safety, event-loop blocking, Dashboard vs. CLI event delivery.
- [ ] **Resources & lifecycle**: orphaned subprocess daemons on startup failure, stopping borrowed external endpoints, fail-fast readiness checks when a child crashes early, leaked handles/sockets/temp dirs, non-idempotent `stop()`/`close()`, and `ToolResult.execution_uncertain` propagation on failed side-effecting tools.
- [ ] **Success semantics**: planner `finish` / `FINISH_TOOLS` never conflated with native environment `terminated` or verifier reward.
- [ ] **Error handling**: no silent `except` or swallowed control-flow exceptions; preserve causes (`raise ... from exc`); validate external inputs once at the owning boundary without over-validating internal contracts ([code/patterns.md](../code/patterns.md#no-unnecessary-protection-code)).
- [ ] **Default paths & regressions**: compare every changed function against `main` across supported planners (`rpent/planner/`: `api`, `claude_code`, `codex`, `gemini_cli`, `opencode`, `flash`, `rollout`), Code as Policy (`rpent/code_policy/`), CLI, Dashboard, and robots; verify the planner capability matrix (`CHECK_PLANNERS`, `CONTEXT_PLANNERS`, `POLICY_MODES`, `BUILTIN_CONTEXT_STRATEGIES`) and confirm opt-in features do not change default startup or teardown.
- [ ] **Caller and consumer sweep**: audit `preflight.py`'s `untouched_consumers` and grep all callers, subclasses, planners, manifests, workflows, checkers, tests, and docs at `$PR_HEAD` for any changed signature, `RobotSpec` hook, RPC route, `ToolSpec`/tool schema, CLI flag, or prompt variable.
- [ ] **Claims vs. diff**: verify PR description claims ("behavior-preserving", "all robots/docs updated", test coverage, metrics, hardware runs) against the diff and test results.

## design

A mismatch with RPent conventions, bloated workaround, or dead boilerplate is a design defect, not a style nit.

- [ ] **Scope and boundary gate**: before hunting local bugs, challenge PR scope and ownership — verify any new `rpent/<pkg>/` top-level package is justified, named as a neutral capability layer (surviving `v2`/`r2` successors, never a versioned project/model codename like `foo_v1`), registered in `CORE_TOP_LEVEL_PACKAGES` (`tests/tooling/layout.py`) and paired EN/ZH `architecture.rst`, free of downstream `components/tools/*` argument vocabularies or single-model/trainer defaults, and that any new `server`/`client`/`transport`/`cli` layer belongs in RPent rather than duplicating `rpent/utils/rpc/` or living in an external training/orchestration framework.
- [ ] **Root-cause fixes & clear APIs**: when repeated edge-case patches pile up, fix the underlying abstraction or ownership boundary instead of stacking another patch ([code/patterns.md § Fix at the owning layer](../code/patterns.md#fix-at-the-owning-layer)); use explicit types, enums, or parsers instead of string or error-message heuristics; keep public APIs small and intuitive with sensible defaults, brief phase comments on core hot paths, and one clear PR scope.
- [ ] **Sibling & extension points**: matches the newest idiomatic sibling on `main` (`git log "$BASE" -- <dir>`); plugs into `RobotSpec` (`open_episode`, `supports_no_am`, etc.), stateless `ToolSpec`/`Toolkit`, `Planner`, `BaseEnvClient`/`BaseVLAClient`/`BaseWAMClient`, `runtime.py` (`select_runtime_components`, `try_spawn_server`, `stop_owned_daemons`), `rpent/spatial/`, and `components/tools/rgbd/`.
- [ ] **Layer boundaries & lazy imports**: satisfies `tests/tooling/layout.py` (`CORE_TOP_LEVEL_PACKAGES`, `rpent` ← `components/sim` ← `components/models` ← `robots`, stdlib+NumPy-only `rpent/spatial`, no `pydantic_ai` in tools/sim/robots, no agent imports in env servers, lazy `__getattr__` robot/model entries); `import rpent`, `enumerate_robots()`, and `rpent --help` work in `infra-minimal` and the core wheel.
- [ ] **Boundary validation & no defensive bloat**: audit `code/defensive-attr-probe` and `preflight.py`'s `design_signals` (`lock-sprawl`, `bypass-kwargs`, `daemon-thread-sprawl`, `if-elif-dispatch`, `feature-switch`); never weaken product code for incomplete mocks/stubs; ensure every `Suggested fix` fixes design/ownership rather than adding defensive workarounds.
- [ ] **Prompts and tools**: rendered variables, `ToolSpec` declarations, structured action specs, and tool names match `Toolkit.list_tools()` across planners and Code as Policy (`CodePolicyTools` excludes `MEMORY_TOOLS` and exposes `OPERATOR_TOOLS` at top level, never under `robo.*`; tools mode never leaks `robo.`); large payloads stay out of tool-result text; instructions stay concise.
- [ ] **Dead code and scope creep**: every added or refactored product function, field, flag, and prompt variable has a real non-test consumer; no unrelated reformatting or extra edits.

## reuse

- [ ] **Duplication**: reuses existing RPent and RLinf helpers (`rpent/components/`, `rpent/robots/runtime.py`, `rpent/spatial/`, `rpent/tools/motion/`, `rpent/utils/rpc/`, `rpent/utils/daemon.py`, `components/tools/rgbd/`, `tests/e2e_tests/runner.py`, and shared docs guides/partials); before accepting a new `server`, `client`, `transport`, or `cli` layer, verify it neither duplicates `rpent/utils/rpc/` nor belongs in an external framework.
- [ ] **Citation**: cite the existing helper as `main:<path>:<line>` when flagging reuse; name the closest comparison when nothing applies.

## tests, docs, and docs-style

Area scripts and checklists run in step 3 ([code § Check](../code/SKILL.md#check), [robots § Check](../robots/SKILL.md#check), [docs § Check](../docs/SKILL.md#check)). Review these PR-wide checks alongside them:

- [ ] **Coverage, manifests, and CI**: user-facing changes include offline CPU tests that fail without the change; new robot or model integrations ship valid `component.toml` (`schema = 2`) manifests, `pyproject.toml` package-data / `MANIFEST.in` entries when needed, offline unit tests, declarative `tests/e2e_tests/suites/<name>.toml` coverage, paired EN/ZH docs, and README highlights. Verify `ci_targets.py` selects expected install/eval jobs.
- [ ] **Docs readability & usability**: follow [docs § Check](../docs/SKILL.md#check) and `docs/rules/` for plain human prose, native Chinese, copyable `./rpent-install.sh` and `rpent` commands, no internal code citations leaking into user guides, no legacy `pip install -e ".[robot]"` instructions, no non-runnable placeholders, and no negative-contrast restatement. Use a fresh-reader subagent only for new or heavily rewritten EN/ZH user docs.
- [ ] **Sibling alignment**: compare new simulator/robot guides against the closest current sibling on `main` and check `conf.py` redirects for moved pages.

## style

Flag only real problems; Ruff lint/format, `__init__.py`, `code/no-print`, and license headers come from `code/check.py`, and code conventions from [code/patterns.md § Code](../code/patterns.md#code).

- [ ] **Commits and PR metadata**: Conventional Commits on commits; valid PR title, filled Description/Testing/Manual verification/Checklist (`lint_pr.py lint --pr <N>`).
