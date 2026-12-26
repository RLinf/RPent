# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import runpy
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = REPO_ROOT / ".agents/skills/create-pr/lint_pr.py"
lint_pr = runpy.run_path(str(SCRIPT))


@pytest.mark.parametrize(
    ("title", "expected_codes"),
    [
        ("fix(toolkit): retain the original handler error", []),
        ("feat: add support for custom MCP servers", []),
        (
            "docs(skills): align review-pr skill with structured GitHub review workflow",
            [],
        ),
        ("Added support for custom MCP servers", ["title-format"]),
        (
            "feat(toolkit): Added support for custom MCP servers",
            ["title-capital", "title-mood"],
        ),
        ("feat(toolkit): add support for custom MCP servers.", ["title-period"]),
        (
            "feat(toolkit): " + "a" * 73,
            ["title-desc-long"],
        ),
        ("feat(): add support", ["title-scope-empty"]),
        ("feat(NEW): add support", ["title-scope-format"]),
    ],
)
def test_check_title_enforces_conventional_commits(title, expected_codes):
    findings = lint_pr["check_title"](title)
    errors = [f.code for f in findings if f.level == "ERROR"]
    assert errors == expected_codes


def test_template_and_check_body(tmp_path, capsys):
    assert lint_pr["main"](["template"]) == 0
    skeleton = capsys.readouterr().out

    # Unticked checklist in template must fail until at least one box is ticked.
    findings = lint_pr["check_body"](skeleton)
    assert any(f.code == "checkbox-unticked" and f.level == "ERROR" for f in findings)

    filled = skeleton.replace("- [ ] My code follows", "- [x] My code follows", 1)
    body_path = tmp_path / "body.md"
    body_path.write_text(filled, encoding="utf-8")
    assert (
        lint_pr["main"](
            [
                "lint",
                "--title",
                "docs(skills): add create-pr and rst markup linters",
                "--body-file",
                str(body_path),
            ]
        )
        == 0
    )


def test_fix_body_deindents_uniform_paste_offset_and_preserves_code_comments():
    indented = (
        "    ## Description\n"
        "\n"
        "    Add a new helper.\n"
        "\n"
        "    ```html\n"
        "    <!-- keep comment inside code fence -->\n"
        "    <div>example</div>\n"
        "    ```\n"
        "\n"
        "    ## Testing\n"
        "\n"
        "    - `pytest tests/unit_tests -v`\n"
        "\n"
        "    ## Manual verification\n"
        "\n"
        "    Not needed\n"
        "\n"
        "    ## Checklist\n"
        "\n"
        "    - [x] My code follows the code style of this project.\n"
    )
    assert any(f.level == "ERROR" for f in lint_pr["check_indentation"](indented))
    fixed = lint_pr["fix_body"](indented)
    assert lint_pr["check_body"](fixed) == []
    assert "<!-- keep comment inside code fence -->" in fixed
    assert "\n```html\n<!-- keep comment inside code fence -->\n" in fixed


def test_section_order_and_subheadings_in_check_body():
    # ### subheadings stay inside ## Description, and swapped top-level
    # sections trigger section-order.
    body_with_subheadings = (
        "## Description\n"
        "\n"
        "### Motivation\n"
        "\n"
        "Improve PR linting.\n"
        "\n"
        "### Testing notes\n"
        "\n"
        "Covered by unit tests.\n"
        "\n"
        "## Testing\n"
        "\n"
        "- `pytest tests/unit_tests/skills -v`\n"
        "\n"
        "## Manual verification\n"
        "\n"
        "Not needed\n"
        "\n"
        "## Checklist\n"
        "\n"
        "- [x] My code follows the code style of this project.\n"
    )
    assert lint_pr["check_body"](body_with_subheadings) == []

    reordered = (
        "## Checklist\n"
        "\n"
        "- [x] My code follows the code style of this project.\n"
        "\n"
        "## Description\n"
        "\n"
        "Add a helper.\n"
        "\n"
        "## Testing\n"
        "\n"
        "- `pytest tests/unit_tests/skills -v`\n"
        "\n"
        "## Manual verification\n"
        "\n"
        "Not needed\n"
    )
    codes = [f.code for f in lint_pr["check_body"](reordered)]
    assert "section-order" in codes


def test_commonmark_fences_and_empty_cli_inputs(tmp_path):
    # Empty --title or empty --body-file must be linted and fail,
    # nested ``` inside ```` must pass, and unclosed ~~~ must fail.
    empty_body = tmp_path / "empty.md"
    empty_body.write_text("", encoding="utf-8")
    assert lint_pr["main"](["lint", "--body-file", str(empty_body)]) == 1
    assert lint_pr["main"](["lint", "--title", ""]) == 1

    nested_fence_body = (
        "## Description\n"
        "\n"
        "````markdown\n"
        "```python\n"
        "x = 1\n"
        "```\n"
        "````\n"
        "\n"
        "## Testing\n"
        "\n"
        "- `pytest`\n"
        "\n"
        "## Manual verification\n"
        "\n"
        "Not needed\n"
        "\n"
        "## Checklist\n"
        "\n"
        "- [x] My code follows the code style of this project.\n"
    )
    assert lint_pr["check_body"](nested_fence_body) == []

    unclosed_tilde = nested_fence_body.replace("````markdown", "~~~markdown").replace(
        "````", ""
    )
    assert any(f.code == "body-fence" for f in lint_pr["check_body"](unclosed_tilde))


def test_pr_title_workflow_uses_env_and_isolated_lint_pr():
    import subprocess
    import sys

    yaml = pytest.importorskip("yaml")

    wf_path = REPO_ROOT / ".github" / "workflows" / "pr-title.yml"
    wf = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
    pr_trigger = wf[True]["pull_request"] if True in wf else wf["on"]["pull_request"]
    assert {"opened", "edited", "reopened", "ready_for_review"} <= set(
        pr_trigger["types"]
    )

    job = wf["jobs"]["pr-title"]
    assert "draft == false" in job["if"]
    checkout = next(
        s
        for s in job["steps"]
        if str(s.get("uses", "")).startswith("actions/checkout@")
    )
    assert checkout["with"]["persist-credentials"] is False

    validate = next(s for s in job["steps"] if s.get("name") == "Validate PR title")
    assert validate["env"]["PR_TITLE"] == "${{ github.event.pull_request.title }}"
    assert "github.event.pull_request." not in validate["run"]
    assert (
        'python3 -I .agents/skills/create-pr/lint_pr.py lint --title="$PR_TITLE"'
        in validate["run"]
    )

    # Isolated-mode invocation matches CI execution on valid, invalid, and leading-dash titles.
    ok = subprocess.run(
        [
            sys.executable,
            "-I",
            str(SCRIPT),
            "lint",
            "--title=feat(skills): enforce PR title check in CI",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok.returncode == 0, ok.stdout + ok.stderr

    for invalid_title in ("Update stuff", "--help", "- fix foo"):
        bad = subprocess.run(
            [
                sys.executable,
                "-I",
                str(SCRIPT),
                "lint",
                f"--title={invalid_title}",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert bad.returncode == 1
        assert "title-format" in bad.stdout


def test_check_title_supports_multi_scope_and_rejects_malformed_or_duplicate_scopes():
    assert lint_pr["check_title"]("refactor(tools,utils): share image encoding") == []
    assert (
        lint_pr["check_title"]("fix(robodojo,robolab): expand curobo configs locally")
        == []
    )

    dup = lint_pr["check_title"]("fix(tools,tools): deduplicate helper")
    assert any(f.level == "ERROR" and f.code == "title-scope-format" for f in dup)

    for malformed in ("fix(tools,): trailing comma", "fix(,tools): leading comma"):
        errs = lint_pr["check_title"](malformed)
        assert any(f.level == "ERROR" and f.code == "title-scope-format" for f in errs)

    vague = lint_pr["check_title"]("fix(tools,misc): clean up helpers")
    assert any(f.level == "WARN" and f.code == "title-scope-vague" for f in vague)
    assert not any(f.level == "ERROR" for f in vague)


def test_builtin_template_matches_repo_pr_template():
    template_path = REPO_ROOT / ".github" / "PULL_REQUEST_TEMPLATE.md"
    raw = template_path.read_text(encoding="utf-8").replace("\r\n", "\n")
    parsed_sections = lint_pr["split_sections"](raw)
    assert [sec.name for sec in parsed_sections] == [
        name for name, _ in lint_pr["TEMPLATE_SECTIONS"]
    ]

    repo_checklist = [
        ln.strip()
        for ln in lint_pr["find_section"](parsed_sections, "Checklist").lines
        if lint_pr["UNCHECKED_RE"].match(ln)
    ]
    builtin_checklist = [
        ln.strip()
        for ln in lint_pr["TEMPLATE"].splitlines()
        if lint_pr["UNCHECKED_RE"].match(ln)
    ]
    assert builtin_checklist == repo_checklist


def test_load_repo_pr_template_reads_custom_sections(tmp_path):
    github_dir = tmp_path / ".github"
    github_dir.mkdir()
    (github_dir / "PULL_REQUEST_TEMPLATE.md").write_text(
        "## Description\n\n## Impact\n\n## Checklist\n\n- [ ] Custom check.\n",
        encoding="utf-8",
    )
    sections, checklist = lint_pr["_load_repo_pr_template"](tmp_path)
    assert sections == (
        ("Description", True),
        ("Impact", False),
        ("Checklist", True),
    )
    assert checklist == ("- [ ] Custom check.",)

    body = "## Description\n\nAdd feature.\n\n## Checklist\n\n- [x] Custom check.\n"
    findings = lint_pr["check_body"](body, repo_root=tmp_path)
    assert any(
        f.code == "section-missing" and "`## Impact`" in f.message for f in findings
    )

    # Falls back to built-in template outside a checkout.
    empty_dir = tmp_path / "no-template"
    empty_dir.mkdir()
    fb_sections, _ = lint_pr["_load_repo_pr_template"](empty_dir)
    assert fb_sections == lint_pr["TEMPLATE_SECTIONS"]


@pytest.mark.parametrize(
    ("title", "expect_bang_error"),
    [
        ("feat(cli)!: drop legacy flag", False),
        ("feat(cli): add a! option", False),
        ("feat(cli): !drop legacy flag", True),
        ("feat(cli): drop legacy flag!", True),
    ],
)
def test_title_bang_position_catches_misplaced_and_allows_inline(
    title, expect_bang_error
):
    errors = [f.code for f in lint_pr["check_title"](title) if f.level == "ERROR"]
    if expect_bang_error:
        assert "title-bang-position" in errors
    else:
        assert "title-bang-position" not in errors
        assert errors == []


def test_check_body_warns_on_partially_unchecked_checklist():
    partial = (
        "## Description\n\nAdd feature.\n\n"
        "## Testing\n\n- `pytest`\n\n"
        "## Manual verification\n\nNot needed\n\n"
        "## Checklist\n\n"
        "- [x] My code follows the code style of this project.\n"
        "- [ ] All new and existing tests passed.\n"
    )
    findings = lint_pr["check_body"](partial)
    assert any(f.level == "WARN" and f.code == "checkbox-unchecked" for f in findings)
    assert not any(f.level == "ERROR" for f in findings)

    complete = partial.replace("- [ ] All new", "- [x] All new")
    assert lint_pr["check_body"](complete) == []
