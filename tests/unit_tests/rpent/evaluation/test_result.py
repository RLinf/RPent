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
import os
import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import pytest

from rpent import evaluation
from rpent.evaluation import write_json_atomic


def test_replay_helpers_are_internal():
    from rpent.evaluation import replay

    helpers = {"extract_env_config", "parse_case_int", "slice_prefix_actions"}
    assert helpers.isdisjoint(evaluation.__all__)
    for name in helpers:
        assert not hasattr(evaluation, name)
        assert not hasattr(replay, name)


def test_result_import_defers_tool_evaluation(pytestconfig):
    script = dedent("""
        import sys

        from rpent.evaluation import RunFinalizationContext, RunFinalizer, write_json_atomic

        deferred = {
            "rpent.evaluation.tool",
            "rpent.evaluation.replay",
            "rpent.evaluation.runner",
            "rpent.session.trajectory_reader",
        }
        assert deferred.isdisjoint(sys.modules), deferred.intersection(sys.modules)

        from rpent.evaluation import EvalCase
        from rpent.evaluation.tool import EvalCase as NativeEvalCase

        assert EvalCase is NativeEvalCase
        assert "rpent.evaluation.replay" not in sys.modules
        assert "rpent.evaluation.runner" not in sys.modules

        from rpent.evaluation import ReplayBundle, run_tool_eval
        from rpent.evaluation import replay, runner

        assert ReplayBundle is replay.ReplayBundle
        assert run_tool_eval is runner.run_tool_eval
    """)
    subprocess.run(
        [sys.executable, "-c", script], cwd=pytestconfig.rootpath, check=True
    )


def test_write_json_atomic_replaces_complete_record(tmp_path: Path) -> None:
    destination = tmp_path / "result.json"
    destination.write_text('{"status": "old"}\n', encoding="utf-8")

    result = write_json_atomic(destination, {"status": "complete", "success": True})

    assert result == destination
    assert json.loads(destination.read_text(encoding="utf-8")) == {
        "status": "complete",
        "success": True,
    }
    assert not (tmp_path / ".result.json.tmp").exists()


def test_write_json_atomic_cleans_temporary_file_on_replace_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    destination = tmp_path / "result.json"
    destination.write_text('{"status": "old"}\n', encoding="utf-8")

    def fail_replace(source: Path, target: Path) -> None:
        del source, target
        raise OSError("replace failed")

    monkeypatch.setattr(os, "replace", fail_replace)

    with pytest.raises(OSError, match="replace failed"):
        write_json_atomic(destination, {"status": "new"})

    assert json.loads(destination.read_text(encoding="utf-8")) == {"status": "old"}
    assert not (tmp_path / ".result.json.tmp").exists()
