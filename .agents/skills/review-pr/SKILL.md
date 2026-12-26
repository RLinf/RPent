---
name: review-pr
description: Reviews an RPent pull request, re-reviews its revisions, or reviews an explicitly selected local diff for correctness, design, and code reuse against RPent's patterns, runs preflight contract analysis and area checks (code, docs, robots) through those skills and a reproduction when the host can, reports concise, deduplicated findings with evidence, and, when the user asks, posts them as one GitHub review. Use only when the user asks to review, re-review, check before merge, or post review comments; do not use when asked only to explain or summarize a PR, draft a PR description, or open or merge a PR.
---

# Review a PR

Produce one concise, deduplicated review matching `lint_review.py template` plus `### Inline comments` and `## Check summary` (not posted). Never edit or push the PR branch; post to GitHub only when the user asks ([posting.md](posting.md)). For an explicitly selected local diff, compare against `RLinf/RPent:main` and stop after step 6 (writing in the user's language).

Area checks live in [code](../code/SKILL.md), [docs](../docs/SKILL.md), and [robots](../robots/SKILL.md). Read [code/patterns.md](../code/patterns.md) and [reference.md](reference.md) before step 2.

## 1. Set up

Cross-reference against `main` of `github.com/RLinf/RPent`, never the local working tree:

```bash
N=<PR number>
REMOTE=$(git remote -v | awk '/github\.com[:\/]RLinf\/RPent(\.git)? \(fetch\)/ {print $1; exit}')
if [ -n "$REMOTE" ]; then
  git fetch "$REMOTE" main "pull/$N/head:pr-$N"
  BASE="$REMOTE/main"
else
  git fetch git@github.com:RLinf/RPent.git main:refs/remotes/upstream/main "pull/$N/head:pr-$N"
  BASE="upstream/main"
fi
PR_HEAD="pr-$N"
SKILLS="$(git rev-parse --show-toplevel)/.agents/skills"

gh pr view "$N" --repo RLinf/RPent --json title,body,author,headRefOid,commits,files
gh pr checks "$N" --repo RLinf/RPent
git log --oneline "$BASE..$PR_HEAD"
git diff --stat "$BASE...$PR_HEAD"
gh api "repos/RLinf/RPent/pulls/$N/reviews" --paginate
gh api "repos/RLinf/RPent/pulls/$N/comments" --paginate
gh api "repos/RLinf/RPent/issues/$N/comments" --paginate
```

Check out `$PR_HEAD` in a separate git worktree for area checks and verification. Without `gh`, read `<PR URL>.diff` and files on `github.com/RLinf/RPent/blob/main/<path>`.

On Round 2+ re-reviews, inspect earlier reviews and open inline threads first, verify every claimed fix directly in the code, keep carried-forward open threads as `Posted = thread` (reply on the thread; keep original IDs on open main-comment findings; number new findings after the highest earlier ID), and name fixed earlier findings in the verdict.

## 2. Read the code for design first

Before running `preflight.py` or `route.py check`, read the PR goal, diff stat, closest current `main` siblings (`git log "$BASE" -- <dir>`), and changed files directly so script output does not narrow what you look at:

- **Code** (product `.py` files under `rpent/`, `robots/`, `components/`; skip long unit-test files on this pass): check against `AGENTS.md` and [code/patterns.md](../code/patterns.md). Look at overall structure first: single-scope PR, clear daemon/resource ownership and lifecycle, small cohesive classes and minimal public APIs, extending `RobotSpec`/`Toolkit`/`Planner` instead of `if/elif` robot or planner branches, layer boundaries (`rpent/spatial`, no `pydantic_ai` in tools/sim/robots, stateless `ToolSpec`), explicit types instead of string heuristics, brief phase comments on core hot paths, and no defensive boilerplate for callers that violate the contract.
- **Robots, manifests, packaging & CI** (`robots/`, `components/`, `rpent/install/`, `rpent-install.sh`, `pyproject.toml`, `setup.py`, `MANIFEST.in`, `tests/e2e_tests/`, `tests/tooling/`, `.github/workflows/`): check against [robots/SKILL.md § Conventions](../robots/SKILL.md#conventions)—clean `component.toml` (`schema = 2`) manifests, lazy `__getattr__` package entries, explicit `select_runtime_components` / `try_spawn_server` / `stop_owned_daemons` lifecycle, declarative `suites/*.toml` coverage, and `rpent-install` usage.
- **Docs** (`docs/`, `README*.md`, `CONTRIBUTING*.md`): read new pages, index pages, and 3–5 representative edited pages (leave bulk checks to `route.py check` in step 3). Check first-time reader clarity, plain EN and native ZH writing, copyable `./rpent-install.sh` and `rpent` commands, distinction between planner `finish` and native `terminated`, and sibling alignment against [docs/SKILL.md](../docs/SKILL.md).

Write down your design findings before moving on.

## 3. Run preflight, area checks, live tests, and CI audit

In the PR worktree, run the preflight contract brief, area checks, and PR linter together (on Round 2+ re-reviews, pass `--base "$BASE" --since <last_reviewed_sha>` to `preflight.py` so merged upstream commits stay excluded):

```bash
python3 "$SKILLS/review-pr/preflight.py" --base "$BASE"
python3 "$SKILLS/route.py" list --base "$BASE"
python3 "$SKILLS/route.py" check --ci --base "$BASE"
python3 "$SKILLS/create-pr/lint_pr.py" lint --pr "$N"
```

When reviewing an unpushed local or rebased branch, lint the local title and draft body with `lint_pr.py lint --title "..." --body-file <file>` instead of `--pr "$N"`. Review unrouted files directly, follow each routed area's `SKILL.md § Check` items, and report any script that could not run in `Check summary`.

**Always run live checks and inspect CI logs:**
1. **CI failures and missing runs**: run `gh pr checks "$N" --repo RLinf/RPent` at the start and again before finalizing. If a non-draft PR is missing required GitHub Actions workflows (`Unit tests`, `Pre-commit`, `Docs`, `PR title`) on `$PR_HEAD`, state that explicitly in the verdict and `Check summary`. For any failed job, fetch its log (`gh api --allow-escape-sequences repos/RLinf/RPent/actions/jobs/<job_id>/logs`) and determine whether it is a PR bug or a runner flake; if log download times out on `results-receiver.actions.githubusercontent.com`, inspect failed step names and annotations via `gh api repos/RLinf/RPent/actions/jobs/<job_id>` and `gh api repos/RLinf/RPent/check-runs/<job_id>/annotations`.
2. **Offline probes**: run cheap offline probes (`./tests/tooling/run.sh layout`, `./tests/tooling/run.sh static`, `./rpent-install.sh check --all`, `python3 "$SKILLS/robots/driver.py" plan --base "$BASE"`, `python3 "$SKILLS/route.py" test <affected_test_paths> -v` to reuse a local or main-worktree test venv, and `python3 "$SKILLS/docs/check.py" --check-urls` when media URLs changed). Unit tests and area scripts are not reproductions—put them in `Check summary`.
3. **Workflow reproduction (fresh agent)**: when a PR adds or changes a user-facing workflow (a new robot, action model, planner, tool, or feature with docs) or claims metrics and the host has free GPUs/assets (`nvidia-smi` first, plus `driver.py check-resources`), launch a **fresh agent (never a fork)** in its own worktree at `$PR_HEAD` giving it only the PR URL, head SHA, user doc pages to follow, allowed hardware, and local install rules. It must follow only user docs, never open `rpent/`, `robots/`, or `tests/` to fill gaps, fix nothing, and report minimal setup, first failure, every intervention, and bounded functional completion (`finish` + daemon cleanup) separately from native environment/benchmark success (`terminated`). Never reproduce the PR yourself after reading the implementation; if blocked, state what hardware, assets, checkpoints, or credentials are missing.

**Subagent budget and multi-round re-reviews:**
- Default to **0 subagents** and complete steps 2–6 in one context window. Spawn a fresh read-only subagent (**at most 1–2 total, never a fork, capped at ~12 turns with batched reads**) only for:
  - the independent workflow reproduction above when a user-facing workflow changed and host hardware/assets are available;
  - an independent correctness pass on large Round-1 PRs (`blind_pass_required=True`; pass only `preflight.py`, `$BASE...$PR_HEAD`, and [reference.md](reference.md)); or
  - a fresh-reader docs usability/readability pass on new or heavily rewritten EN/ZH user docs (pass only the changed doc pages, closest `main` sibling, and `docs/SKILL.md` + `docs/rules/`, with no `rpent/`/`robots/`/`components/` source context).
- On **Round 2+ re-reviews**, if a new bug appears inside a previous round's fix or one module accumulates repeated edge-case patches across rounds, step back and read the whole module to check whether the design or ownership boundary should be simplified instead of adding another patch.

## 4. Check five areas beyond the diff

Do not review only changed lines. Check these five areas across code, manifests, tests, workflows, and docs using [reference.md](reference.md):

1. **Callers and consumers across the repo**: audit `preflight.py`'s `untouched_consumers` and `git grep` the whole repo (`rpent/`, `robots/`, `components/`, `tests/`, `.github/`, `.agents/`, `docs/`) at `$PR_HEAD` for every renamed or removed symbol, `RobotSpec` hook, RPC route, `ToolSpec`/tool name, CLI flag, env var, or component name.
2. **Parallel paths and default behavior**: compare sibling robots, planners (`rpent/planner/`), CLI vs. Dashboard, Code as Policy vs. standard tool calls, EN/ZH docs, and `main` siblings (`git show "$BASE:<path>"`, marking `main`-derived findings clearly). Confirm opt-in features do not alter default startup order, timeouts, or teardown behavior.
3. **Real-world environments and failure paths**: check implicit host assumptions (core-only wheel without `robots/` or `planner`, `infra-minimal`, CWD outside checkout, `HTTP_PROXY` on localhost RPC, `MUJOCO_GL`/headless EGL, missing checkpoints/endpoints, subprocess crash during startup, `ToolCancelled` mid-action, borrowed external endpoints). Focus on realistic failures, not contrived misuse of private internals.
4. **Repo-wide claims**: when a PR makes a universal claim ("all robots updated", "all docs migrated", "behavior unchanged"), run a short script over every matching file or symbol instead of sampling.
5. **Automated check coverage**: when a PR changes manifest schema, CLI/install commands, workflow structure, or doc syntax parsed by `tests/tooling/`, `ci_targets.py`, or `.agents/skills/*/check.py`, verify those checkers still match and catch regressions rather than exiting 0 silently.

## 5. Verify findings, find root causes, and choose fixes

Treat every candidate finding as unproven until verified. Run local checks in the PR worktree (`enumerate_robots()`, `rpent --help`, `layout.py`, `rpent-install check --all`, focused unit tests, `git grep`) instead of relying solely on static guesses. Drop speculative candidates below **80% confidence**, lacking concrete evidence, or relying on contrived cases real callers cannot hit; keep plausible `unresolved` findings that cannot be settled without missing hardware, assets, or author intent, and state what settles them.

- **Group by root cause before writing fixes**: inspect all confirmed findings in a module together. If several bugs come from the same unclear ownership, duplicated state, or leaky boundary, merge them into one `design` finding instead of posting separate local patches.
- **Fix the design before suggesting a patch**: before writing `Suggested fix:`, ask whether the bug disappears by simplifying the design—moving ownership and invariants to the owning layer, choosing an explicit structure/hook, reordering lifecycle steps, or rejecting invalid input once at the API boundary. Never suggest extra flags, locks, fallback branches, retry loops, or defensive probes that paper over a design problem.
- **Status**: `confirmed` (proven by a run or complete line-cited trace on `$PR_HEAD`), `unresolved` (needs missing hardware, assets, or author intent—state what settles it), or `dismissed` (drop silently).
- **Severity**: strictly per [README.md § Findings](../README.md#findings); `critical` requires a concrete failure path (wrong result, crash, deadlock, data loss, broken backend/robot, failed docs build, or uncompletable workflow). Whole-page docs readability failures, developer internals leaking into user guides, or broken main-path commands are `major`.
- **Categories** (ordered within each severity): `correctness`, `design`, `reuse`, `tests`, `docs`, `docs-style`, `style`. Script-to-category mapping:
  - `correctness`: `code/shell-syntax`, `robots/e2e-syntax`
  - `design`: `robots/exports`, `robots/lazy-import`, `robots/layout`, `code/layout`, `code/defensive-attr-probe`
  - `tests`: `code/test-layout`, `robots/manifest`, `robots/packaging`, `robots/e2e-targets`
  - `docs`: `docs/build`, `docs/symbol`, `docs/rtd-link`, `docs/parity`, `docs/image-url`, `docs/legacy-install`, `docs/path-exists`, `docs/no-todo`, docs-to-code accuracy, command usability
  - `docs-style`: `docs/markup`, `docs/code-name`, `docs/structure`, `docs/tab-parity`, `docs/nested-tabset`, `docs/heading-consistency`, `docs/heading`, `docs/heading-length`, `docs/long-paragraph`, `docs/jargon`, `docs/en-style`, `docs/zh-style`, `docs/zh-hard-wrap`
  - `style`: `code/pre-commit`, `code/init`, `code/license`, `code/no-print`, PR lint

## 6. Report and post

Run `python3 "$SKILLS/review-pr/lint_review.py" template` for the main-comment skeleton (verdict, 2-bullet reproduction under ~300 chars each, Findings table, and `#### F<n>` sections **only** for `Posted = here` findings; carried-forward thread replies use `Posted = thread` with no `####` section or new `comments[]` entry). Print `inline` findings once under `### Inline comments` (each with `path:line`, `**F<n> · <severity> · <category>: <title>**`, 1–3 sentence problem, `Suggested fix:`, and one-line `Evidence:`), followed by a two-bullet `## Check summary (not posted)` (`Checks:` and `Context:`). Omit dismissed lists, restated PR summaries, and passing-file tables. If nothing survives, write `No findings.` and one line on what was checked.

Stop here unless the user asks to post, update, or reply on GitHub (always skip posting for local-diff reviews). When asked to post, read [posting.md](posting.md) and run `lint_review.py lint` before posting. Approve only when explicitly asked. When editing this skill, validate [golden_bugs.json](golden_bugs.json) with [eval_review.py](eval_review.py) (`eval_review.py validate`); it serves as a reference catalog of historical failure classes, not an automated scoring gate.
