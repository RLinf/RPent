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

"""RoboLab registration, borrowed services and live verdict finalization."""

import argparse
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from robots.robolab import robot_spec
from rpent.dashboard.events import NullDashboardEventSink
from rpent.evaluation import RunFinalizationContext


def test_core_only_discovery_and_help():
    script = """
import sys
for name in ("scipy","torch","isaaclab","isaacsim","rlinf"):
    sys.modules[name]=None
from rpent.robots.base import enumerate_robots, get_robot_spec
assert "robolab" in enumerate_robots()
assert get_robot_spec("robolab").name=="robolab"
from rpent.cli.main import main
sys.argv=["rpent","--help"]
main()
"""
    result = subprocess.run(
        [sys.executable, "-c", script], check=True, capture_output=True, text=True
    )
    assert "--robot" in result.stdout


def options(tmp_path):
    parser = argparse.ArgumentParser()
    robot_spec.get_robot_spec().add_cli_args(parser, False)
    args = parser.parse_args(
        ["--task", "BananaInBowlTask", "--code-api", "lento", "--no-map"]
    )
    args.output_dir = tmp_path
    args.planner = "stateless"
    args.policy_mode = "code"
    args.grounder_url = "http://localhost:1234"
    return args


def test_lento_selects_external_perception_without_policy(tmp_path):
    spec = robot_spec.get_robot_spec()
    args = options(tmp_path)
    spec.validate_args(args)
    cfg = spec.parse_config(args)
    assert not cfg.use_memory and not cfg.enable_direct_action
    assert cfg.task_desc["code_api"] == "lento" and args.max_episode_steps == 6000
    assert [c["name"] for c in spec.resolve_dashboard(args)["runtime_components"]] == [
        "env",
        "molmo",
    ]
    args.map = True
    with pytest.raises(ValueError, match="FastPerception"):
        spec.validate_args(args)
    args.max_episode_steps = 0
    with pytest.raises(ValueError, match="max-episode"):
        spec.validate_args(args)


def test_env_stop_allows_actor_and_ray_cleanup(tmp_path, monkeypatch):
    deadlines = []
    monkeypatch.setattr(robot_spec.ProcessDaemon, "start", lambda self: None)
    monkeypatch.setattr(
        robot_spec.ProcessDaemon,
        "stop",
        lambda self, timeout=15: deadlines.append(timeout),
    )
    daemon, _ = robot_spec._spawn_env(options(tmp_path), tmp_path)
    daemon.stop()
    assert deadlines == [45.0]


def test_startup_interrupt_stops_owned_environment_only(tmp_path, monkeypatch):
    args = options(tmp_path)
    stopped = []
    daemon = SimpleNamespace(stop=lambda: stopped.append("env"))
    monkeypatch.setattr(robot_spec, "_spawn_env", lambda *_: (daemon, object()))
    monkeypatch.setattr(robot_spec, "try_wait_server", lambda *a, **kw: object())

    def interrupt(**kw):
        raise KeyboardInterrupt

    args.inference_context = SimpleNamespace(
        grounder=SimpleNamespace(wait_for_ready=interrupt)
    )
    with pytest.raises(KeyboardInterrupt):
        robot_spec.get_robot_spec().init_runtime(
            args, tmp_path, NullDashboardEventSink(), None
        )
    assert stopped == ["env"]


@pytest.mark.parametrize(
    ("native", "episode", "certain", "expected"),
    [
        (True, "ep", True, True),
        (False, "ep", True, False),
        (None, "ep", True, False),
        (True, "old", True, None),
        (True, "ep", False, None),
    ],
)
def test_finalization_requires_clean_matching_evidence(
    tmp_path, native, episode, certain, expected
):
    ctx = RunFinalizationContext(
        output_dir=tmp_path,
        robot_name="robolab",
        task_desc={"task": "GrabAFruitTask", "seed": 0, "code_api": "lento"},
        environment_success=True,
        agent_error=None,
        elapsed_s=2,
        planner="stateless",
        model="offline",
        reasoning_effort="none",
        max_turns=1,
        planner_timeout_s=None,
        finish_result={"status": "success"},
        stats={},
        environment_metrics={
            "episode_id": "ep",
            "sealed_verdict": {"episode_id": episode, "task_success": native},
        },
        stop_info={
            "reason": "cell_budget",
            "category": "budget",
            "execution_certain": certain,
            "result_delivery_complete": True,
            "cleanup_complete": True,
            "process_interrupted": False,
        },
    )
    record = json.loads(robot_spec.finalize_run(ctx).read_text())
    assert record["success"] is expected
    assert record["environment_result_available"] is (expected is not None)
    assert record["native_task_success"] is (native if expected is not None else None)


def test_observer_gets_native_task_instead_of_default_policy_instructions(tmp_path):
    spec = robot_spec.get_robot_spec()
    args = options(tmp_path)
    config = spec.parse_config(args)
    env = SimpleNamespace(get_task_language=lambda: "Pick up a banana.")
    variables = spec.prepare_prompt_vars(args, config, {"env": env})
    assert (
        spec.prompts.render("user", variables={**config.prompt_vars, **variables})
        == "Pick up a banana."
    )
