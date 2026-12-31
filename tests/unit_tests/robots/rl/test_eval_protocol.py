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

"""Check evaluation coverage, benchmark inputs and rollout arguments on CPU."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from robots.rl.eval.scripts import run_tier1_eval


def test_eval_launcher_uses_training_workspace_from_a_new_shell(tmp_path):
    repo = tmp_path / "repos/RPent"
    scripts = repo / "robots/rl/eval/scripts"
    scripts.mkdir(parents=True)
    python = tmp_path / "envs/rl27/bin/python"
    python.parent.mkdir(parents=True)
    python.symlink_to(sys.executable)
    (scripts / "run_tier1_eval.py").write_text(
        "import json, os, sys\n"
        "print(json.dumps([sys.argv[1:], os.environ['RPENT_ROOT'], "
        "os.environ['RPENT_EVAL_STAGE'], os.environ['RPENT_EVAL_TOKENIZER'], "
        "os.environ['RPENT_EVAL_OUTPUT_ROOT'], os.environ['RPENT_SERVE_PYTHON']]))"
    )
    args = [
        "--model-tag",
        "trial",
        "--model-path",
        "weights",
        "--envs",
        "libero",
        "--limit",
        "2",
    ]
    result = subprocess.run(
        ["bash", str(run_tier1_eval.EVAL_ROOT / "run_eval.sh"), *args],
        cwd=tmp_path,
        env={"RPENT_ROOT": str(tmp_path), "PATH": os.environ["PATH"]},
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(result.stdout) == [
        args,
        str(repo.resolve()),
        str(tmp_path),
        str(tmp_path / "models/Qwen3.8-27B"),
        str(tmp_path / "runs/eval"),
        str(tmp_path / "envs/libero/bin/python"),
    ]


def test_live_summary_uses_the_paper_episode_ids(tmp_path):
    root = run_tier1_eval.EVAL_ROOT
    tag = "synthetic"
    excluded = "robotwin-place_a2b_right-s100005"
    # Two benchmarks succeed and two fail, regardless of their different sizes.
    for name in ("libero", "liberopro", "robolab", "robotwin"):
        benchmark = (
            run_tier1_eval.BENCH_DIR / run_tier1_eval.ENV_SPECS[name]["benchmark"]
        )
        with benchmark.open() as stream:
            for row in map(json.loads, stream):
                qid = row["query_id"]
                episode = tmp_path / name / "episodes" / f"{qid}__r0"
                episode.mkdir(parents=True)
                success = name in {"libero", "robotwin"} and qid != excluded
                payload = {"query_id": qid, "outcome": {"success": success}}
                (episode / "trajectory.json").write_text(json.dumps(payload))

    def summarize():
        subprocess.run(
            [
                sys.executable,
                str(root / "scripts/summarize_eval.py"),
                "--runs",
                f"{tag}={tmp_path}",
                "--out-json",
                str(tmp_path / "report.json"),
                "--out-md",
                str(tmp_path / "report.md"),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        return json.loads((tmp_path / "report.json").read_text())[tag]

    robotwin = tmp_path / "robotwin"
    # The excluded failure counts only in the raw RoboTwin rate.
    extra = robotwin / "episodes" / f"{excluded}__r0"
    assert run_tier1_eval.count_completed(robotwin) == 249
    report = summarize()
    overall = report["robotwin"]["overall"]
    assert overall["completed"] == 250
    assert overall["sr_pct"] == 99.6
    assert overall["paper_sr_pct"] == 100.0
    assert report["four_benchmark_mean_pct"] == 50.0
    report_md = (tmp_path / "report.md").read_text()
    assert "Quick Start | Four-benchmark mean | 50.0%" in report_md

    # More files than expected cannot make a duplicate valid ID count twice.
    duplicate = robotwin / "episodes/duplicate"
    duplicate.mkdir()
    valid = next(
        p
        for p in (robotwin / "episodes").glob("*/trajectory.json")
        if p.parent != extra
    )
    payload = valid.read_text()
    (duplicate / "trajectory.json").write_text(payload)
    report = summarize()
    assert "four_benchmark_mean_pct" not in report
    assert report["robotwin"]["overall"]["duplicate_query_ids"] == [
        json.loads(payload)["query_id"]
    ]
    duplicate.rename(tmp_path / "duplicate")

    # A different set of 249 completions must not pass the resume or scoring checks.
    missing = next(p for p in (robotwin / "episodes").iterdir() if p != extra)
    missing.rename(tmp_path / "missing")
    assert run_tier1_eval.count_completed(robotwin) == 248
    assert "four_benchmark_mean_pct" not in summarize()
    assert "Four-benchmark mean" not in (tmp_path / "report.md").read_text()


def test_failed_rollout_keeps_progress_and_does_not_report_completion(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(run_tier1_eval, "ensure_sglang", lambda **kw: None)
    monkeypatch.setattr(run_tier1_eval, "start_simpool", lambda *a, **kw: (None, 1))
    monkeypatch.setattr(run_tier1_eval, "teardown_simpool", lambda *a, **kw: None)
    monkeypatch.setattr(run_tier1_eval.time, "sleep", lambda seconds: None)
    run = subprocess.run

    def fail_rollout(cmd, **kwargs):
        if "robots.rl.eval.rollout" in cmd:
            return subprocess.CompletedProcess(cmd, 1)
        return run(cmd, **kwargs)

    monkeypatch.setattr(subprocess, "run", fail_rollout)
    command = [
        "run_tier1_eval.py",
        "--model-tag",
        "test",
        "--model-path",
        str(tmp_path / "model"),
        "--output-root",
        str(tmp_path),
        "--envs",
    ]
    monkeypatch.setattr(
        sys, "argv", [*command, "libero", "liberopro", "robolab", "robotwin"]
    )
    with pytest.raises(SystemExit, match="libero"):
        run_tier1_eval.main()
    assert "Sim Eval Complete" not in capsys.readouterr().out
    report = json.loads((tmp_path / "test/tier1_summary.json").read_text())["test"]
    assert "four_benchmark_mean_pct" not in report
    missing = report["libero"]["overall"]["missing_query_ids"]
    assert len(missing) == 200
    assert len(report["robotwin"]["overall"]["missing_query_ids"]) == 249

    # A limited run can resume a finished episode even when the task failed.
    monkeypatch.setattr(sys, "argv", [*command, "libero", "--limit", "1"])
    with pytest.raises(SystemExit, match="libero"):
        run_tier1_eval.main()
    episode = tmp_path / "test/libero/episodes" / f"{missing[0]}__r0"
    episode.mkdir(parents=True)
    (episode / "trajectory.json").write_text(
        json.dumps({"query_id": missing[0], "outcome": {"success": False}})
    )
    run_tier1_eval.main()
    assert "Sim Eval Complete" in capsys.readouterr().out


def test_frozen_benchmarks_and_libero_distribution():
    root = run_tier1_eval.BENCH_DIR
    manifest = json.loads((root / "manifest.json").read_text())
    benchmarks = manifest["benchmarks"]
    for spec in benchmarks.values():
        data = (root / spec["file"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == spec["sha256"]
        assert len(data.splitlines()) == spec["count"]
    assert manifest["zero_train_overlap_verified"] is False
    assert benchmarks["libero"]["distribution"] == "ID"
    assert benchmarks["libero"]["train_overlap_checks"] == {
        "data/libero/train.jsonl": 150,
        "data/libero/libero_10.jsonl": 50,
    }
    assert benchmarks["liberopro"]["distribution"] == "OOD"
    assert set(benchmarks["liberopro"]["train_overlap_checks"].values()) == {0}


@pytest.mark.parametrize(
    ("env_name", "options", "expected"),
    [
        ("robopaint", {}, 4),
        ("robopaint", {"robopaint_max_actions_per_call": 16}, 16),
        ("libero", {"robopaint_max_actions_per_call": 16}, 4),
    ],
)
def test_rollout_protocol(env_name, options, expected, tmp_path, monkeypatch):
    def run(cmd, **kwargs):
        for flag, value in {
            "--max-actions-per-call": expected,
            "--temperature": 0.6,
            "--top-p": 0.9,
            "--top-k": 20,
            "--max-turns": 100,
            "--max-tokens": 8192,
            "--context-window": 131072,
        }.items():
            assert cmd[cmd.index(flag) + 1] == str(value)
        assert "--seed" not in cmd
        episode = tmp_path / "episodes" / "one"
        episode.mkdir(parents=True)
        (episode / "trajectory.json").write_text("{}")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", run)
    done = run_tier1_eval.run_rollout_env(
        env_name=env_name,
        model_url="http://127.0.0.1:30000/v1",
        model_name="test",
        output_dir=tmp_path,
        tokenizer_dir=tmp_path,
        sglang_python=Path(sys.executable),
        limit=1,
        **options,
    )
    assert done == 1
