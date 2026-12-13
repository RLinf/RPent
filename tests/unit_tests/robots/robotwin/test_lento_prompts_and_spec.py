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

"""RoboTwin Lento student prompts and their CLI bindings."""

import argparse
import hashlib
import json
from types import SimpleNamespace

import pytest

from robots.robotwin import get_robot_spec, get_toolkit
from rpent.cli.policy import configure_policy, planner_policy
from rpent.cli.stateless import DEFAULT_MAX_CELLS
from rpent.dashboard.events import NullDashboardEventSink
from rpent.inference import GrounderClient
from rpent.prompt.stateless_code import (
    FULL_FEEDBACK_LAYOUT,
    adapt_stateless_system_prompt,
)
from rpent.utils.logging import init_output_dir
from tests.unit_tests.robots.robotwin.test_lento_surface import Grounder, Scene


def _args(tmp_path, *extra):
    parser = argparse.ArgumentParser()
    get_robot_spec().add_cli_args(parser, use_dashboard=False)
    parser.set_defaults(
        planner="stateless",
        policy_mode="code",
        code_explanation=None,
        code_max_calls=32,
        code_timeout_s=600.0,
        max_cells=DEFAULT_MAX_CELLS,
        no_images=False,
        stateless_backend="api",
        output_dir=tmp_path,
        memory_dir=None,
        ruainfer_url="http://127.0.0.1:18080",
    )
    command = "--task-name pick_dual_bottles --seed 0 --code-api lento"
    return parser.parse_args([*command.split(), *extra])


@pytest.mark.parametrize(
    "map_on,expected",
    [
        (False, "95e154d9ebd5caea73d132aaa190e0c3de3209d107ca40404566418c07ae0577"),
        (True, "c83ce792198985b493422d2f131c962f6ab45e234c2358eac861deba10167845"),
    ],
)
def test_student_prompt_and_composition(tmp_path, map_on, expected):
    init_output_dir(tmp_path)
    spec = get_robot_spec()
    args = _args(tmp_path, "--map" if map_on else "--no-map")
    spec.validate_args(args)
    assert (
        args.no_am and not args.code_explanation and args.max_cells == DEFAULT_MAX_CELLS
    )
    config = configure_policy(spec.parse_config(args), args)
    assert not config.use_memory and config.task_desc["policy_name"] is None
    runtime = {"env": Scene(), "molmo_client": Grounder(), "seed": 0}
    variables = {
        **config.prompt_vars,
        **spec.prepare_prompt_vars(args, config, runtime),
    }
    assert (
        spec.prompts.stateless_full_feedback_layout(variables) == FULL_FEEDBACK_LAYOUT
    )
    tk = get_toolkit(
        config=config, runtime_kwargs=runtime, dashboard_events=NullDashboardEventSink()
    )
    try:
        with planner_policy(tk, args, tmp_path, variables) as (policy, prompt_vars):
            assert {t.name for t in policy.robot_tools()} == {
                "move_delta",
                "move_pose",
                "set_gripper",
                "finish",
                "ground",
                "parallel",
            }
            text = adapt_stateless_system_prompt(
                spec.prompts.render("system", variables=prompt_vars),
                transport="api",
                model="student",
            )
            contract = json.loads(
                next(
                    line for line in text.splitlines() if line.startswith('{"methods":')
                )
            )
            assert "parallel" not in contract["methods"]
            actions = contract["composition"]["parallel"]["properties"]["actions"]
            assert len(actions["items"]["oneOf"]) == 3
            grip = contract["methods"]["set_gripper"]["properties"]
            assert grip["steps"]["default"] == 5
            assert "explanation" not in text
            assert "robo.parallel([" not in text
            assert hashlib.sha256(text.encode()).hexdigest() == expected
    finally:
        tk.close()


@pytest.mark.parametrize(
    "invalid,match",
    [
        ({"planner": "api"}, "stateless"),
        ({"policy_mode": "tools"}, "policy-mode"),
        ({"enable_direct_action": True}, "direct-action"),
        ({"code_explanation": True}, "explanation"),
        ({"explore": True}, "explore"),
        ({"ruainfer_url": None}, "grounder-url"),
        (
            {"ruainfer_url": None, "grounder_url": "http://localhost:9000"},
            "segmenter-url",
        ),
        ({"map": False, "segmenter_perceive_url": "http://localhost:9000"}, "no-map"),
    ],
)
def test_invalid_lento_options(tmp_path, invalid, match):
    args = _args(tmp_path)
    vars(args).update(invalid)
    with pytest.raises(ValueError, match=match):
        get_robot_spec().validate_args(args)


def test_lento_shared_components_do_not_launch_action_models(tmp_path):
    args = _args(tmp_path, "--no-map", "--default-arm", "left")
    args.max_cells = 7
    spec = get_robot_spec()
    spec.validate_args(args)
    assert args.max_cells == 7
    assert spec.parse_config(args).prompt_vars["default_arm"] == "left"
    assert [c["name"] for c in spec.resolve_dashboard(args)["runtime_components"]] == [
        "env",
        "molmo",
    ]

    class LocalGrounder(GrounderClient):
        def wait_for_ready(self, **kwargs):
            return {"ready": True}

        def describe(self):
            return {"role": "grounder", "capabilities": ["ground"]}

    endpoint = LocalGrounder("http://127.0.0.1:9")
    args.inference_context = SimpleNamespace(grounder=endpoint)
    daemons, kw = spec.init_runtime(args, tmp_path, NullDashboardEventSink(), {"molmo"})
    assert not daemons and set(kw) == {"molmo_client"}
    assert kw["molmo_client"].grounder is endpoint
    endpoint.close()
