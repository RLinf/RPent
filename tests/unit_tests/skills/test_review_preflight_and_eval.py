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

import json
import runpy
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
preflight = runpy.run_path(str(REPO_ROOT / ".agents/skills/review-pr/preflight.py"))
eval_review = runpy.run_path(str(REPO_ROOT / ".agents/skills/review-pr/eval_review.py"))


def _init_repo(tmp_path: Path) -> None:
    subprocess.run(
        ["git", "init", "-b", "main"], cwd=tmp_path, check=True, capture_output=True
    )
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"], cwd=tmp_path, check=True
    )
    subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp_path, check=True)


def _commit_all(tmp_path: Path, message: str) -> str:
    subprocess.run(["git", "add", "-A"], cwd=tmp_path, check=True)
    subprocess.run(
        ["git", "commit", "-m", message], cwd=tmp_path, check=True, capture_output=True
    )
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=tmp_path, text=True
    ).strip()


def test_preflight_detects_consumers_attr_probes_design_signals_and_legacy_install(
    tmp_path,
):
    _init_repo(tmp_path)
    (tmp_path / "rpent" / "robots").mkdir(parents=True)
    (tmp_path / "rpent" / "cli").mkdir(parents=True)
    (tmp_path / "docs" / "source-en" / "rst_source" / "guides").mkdir(parents=True)

    (tmp_path / "rpent" / "robots" / "api.py").write_text(
        "def old_contract_fn():\n    return 1\n",
        encoding="utf-8",
    )
    (tmp_path / "rpent" / "cli" / "caller.py").write_text(
        "from rpent.robots.api import old_contract_fn\n",
        encoding="utf-8",
    )
    _commit_all(tmp_path, "base")

    subprocess.run(
        ["git", "checkout", "-b", "feat"], cwd=tmp_path, check=True, capture_output=True
    )
    (tmp_path / "rpent" / "robots" / "api.py").write_text(
        "CACHE_A = {}\n"
        "CACHE_B = []\n"
        "class Service:\n"
        "    def run(self, planner, robot, args):\n"
        "        _ = hasattr(self, 'ready')\n"
        "        _ = getattr(args, 'planner', None)\n"
        "        if robot == 'a':\n"
        "            return 1\n"
        "        elif robot == 'b':\n"
        "            return 2\n"
        "        elif planner == 'c':\n"
        "            return 3\n"
        "        elif planner == 'd':\n"
        "            return 4\n"
        "        return 0\n",
        encoding="utf-8",
    )
    (tmp_path / "docs" / "source-en" / "rst_source" / "guides" / "demo.rst").write_text(
        'Demo\n====\n\n.. code-block:: bash\n\n   uv pip install -e ".[libero]"\n',
        encoding="utf-8",
    )
    _commit_all(tmp_path, "feat change")

    brief = preflight["build_brief"](tmp_path, "main", "HEAD")
    assert brief["needs_blind_pass"] is True
    assert "shared_infra" in brief["partitions"]
    assert "docs" in brief["partitions"]

    # Untouched consumer still referencing removed old_contract_fn.
    tokens = {item["token"]: item for item in brief["untouched_consumers"]}
    assert "old_contract_fn" in tokens
    assert "rpent/cli/caller.py" in tokens["old_contract_fn"]["sample"]

    # Self-probe flagged; args namespace probe ignored.
    probes = brief["added_attr_probes"]
    assert len(probes) == 1
    assert probes[0]["self_probe"] is True

    # AST design signals flagged mutable globals, if-elif-dispatch, feature-switch.
    signals = {s["path"]: set(s["flags"]) for s in brief["design_signals"]}
    assert {"mutable-globals", "if-elif-dispatch", "feature-switch"}.issubset(
        signals["rpent/robots/api.py"]
    )

    # Legacy pyproject extra install caught in docs.
    legacy = brief["legacy_install_signals"]
    assert len(legacy) == 1
    assert legacy[0]["extra"] == "libero"

    rendered = preflight["_render_text"](brief)
    assert "Untouched-consumer sweep" in rendered
    assert "Added hasattr/getattr probes in rpent/" in rendered


def test_eval_review_validate_real_golden_bugs_and_score(tmp_path, capsys):
    assert eval_review["main"](["validate"]) == 0
    assert "golden cases" in capsys.readouterr().out

    review_json = tmp_path / "review.json"
    review_json.write_text(
        json.dumps(
            {
                "body": "Found Codex bug in components/models/molmo/grounding_agent.py",
                "comments": [
                    {
                        "path": "components/models/molmo/grounding_agent.py",
                        "body": "Drop unsupported view_image_tool Codex override.",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert (
        eval_review["main"](
            [
                "score",
                str(review_json),
                "--case",
                "pr470-unknown-codex-feature-override",
            ]
        )
        == 0
    )
    score_out = json.loads(capsys.readouterr().out)
    assert score_out["caught"] is True

    miss_json = tmp_path / "miss.json"
    miss_json.write_text(json.dumps({"body": "No findings.", "comments": []}))
    assert (
        eval_review["main"](
            ["score", str(miss_json), "--case", "pr470-unknown-codex-feature-override"]
        )
        == 1
    )
