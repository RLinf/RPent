---
name: address-review
description: Address review comments, CI failures, and main-branch drift on an open RPent pull request — fetches unresolved inline threads, top-level comments, and failed CI diagnostics, verifies each item against the code before editing, fixes root causes with non-vacuous tests, runs route.py check --ci and pytest, and (only when asked) pushes with sign-off, updates the PR body, replies, and resolves threads. Use when asked to inspect, triage, or fix review comments or CI failures on an open PR, rebase onto main after upstream changes, or reply and resolve threads.
---

# Address PR Review & CI Feedback

Close the author-side loop on an open RPent pull request without blindly applying flawed suggestions or mutating GitHub before the user approves. Never push, edit the PR description, post replies, or resolve threads unless the user explicitly asks.

## 1. Gather all feedback and CI diagnostics

Run the read-only feedback collector so unresolved inline threads, top-level issue comments, main-comment `Posted = here` findings, and failed CI step/annotation diagnostics are all inspected together:

```bash
N=<PR number>
python3 .agents/skills/address-review/fetch_feedback.py "$N"
```

When a failed CI job needs full logs beyond step names and annotations:

```bash
gh api --allow-escape-sequences "repos/RLinf/RPent/actions/jobs/<job_id>/logs"
```

## 2. Check upstream `main` drift

Before editing, check whether `RLinf/RPent:main` advanced with changes that affect this PR (for example new `tests/tooling/ci_targets.py` entries, installer paths, or renamed contracts):

```bash
REMOTE=$(git remote -v | awk '/github\.com[:\/]RLinf\/RPent(\.git)? \(fetch\)/ {print $1; exit}')
if [ -n "$REMOTE" ]; then
  git fetch "$REMOTE" main
  BASE="$REMOTE/main"
else
  git fetch git@github.com:RLinf/RPent.git main:refs/remotes/upstream/main
  BASE="upstream/main"
fi
git log --oneline "HEAD..$BASE" -- tests/tooling/ pyproject.toml rpent/ robots/ components/
```

Tell the user if a rebase onto latest `main` is needed (especially when CI failures stem from upstream drift). Use `git rebase --signoff` when rebasing so every commit keeps its DCO trailer.

## 3. Triage every comment before editing code

Verify each review comment and CI failure directly against the current code and callers:

- **Valid / Must fix**: confirmed bug, contract breach, missing test, CI failure, or doc drift.
- **Partial**: real problem, but the suggested patch only treats a symptom — fix the root cause at the owning layer ([code/patterns.md](../code/patterns.md)).
- **Disagree / Not needed**: factually mistaken, out of scope, or already satisfied — prepare a concise, line-cited explanation rather than making harmful churn.

If the user asked only to inspect whether comments are reasonable, stop here and present the triage table.

## 4. Fix root causes and add non-vacuous tests

1. Follow the area skills for every file you touch ([code](../code/SKILL.md), [robots](../robots/SKILL.md), [docs](../docs/SKILL.md)) and go through [code/mistakes.md](../code/mistakes.md).
2. Fix the owning abstraction rather than stacking local band-aids. If a review flags newly added public APIs with zero production callers, either wire a real production caller, make helpers private (`_name`), or move them to the consumer PR.
3. For every behavioral fix, add or tighten offline CPU unit tests with **paired positive and negative/boundary assertions** (confirming the test fails if the fix is reverted).

## 5. Verify locally and check PR description drift

Run the full local gate and affected unit tests (reusing an existing local or main-worktree venv via `route.py test`):

```bash
python3 .agents/skills/route.py check --ci
python3 .agents/skills/route.py test <affected_test_paths> -v
```

(`route.py` resolves `RLinf/RPent` `main` automatically via `default_base()`; pass `--base "$BASE"` if you fetched into an explicit ref such as `upstream/main`.)

Report exact commands, pass/fail counts, and any skipped checks honestly. If the fixes removed or renamed user-visible APIs, flags, or scope (for example trimming unconsumed APIs), check whether the PR description still matches the diff and re-lint it with [create-pr](../create-pr/SKILL.md) before asking to update GitHub.

## 6. Commit (`-s`), push, reply, and resolve (only when asked)

1. Commit with DCO sign-off (`git commit -s`) and a Conventional Commit subject (`<= 72` chars after `: `). Prefer a normal fast-forward push; use `--force-with-lease` only after an authorized rebase.
2. When asked to reply on a review thread, cite the fixing commit SHA concisely (`reply_to` is printed by `fetch_feedback.py`):

```bash
gh api "repos/RLinf/RPent/pulls/$N/comments/<reply_to_id>/replies" \
  -f body="Fixed in <short_sha>: <one-line summary>."
```

3. When asked to resolve fixed threads (after fixes are pushed and verified), resolve by `thread_id` from `fetch_feedback.py`:

```bash
gh api graphql \
  -f query='mutation($id: ID!) { resolveReviewThread(input: {threadId: $id}) { thread { isResolved } } }' \
  -f id="<thread_id>"
```
