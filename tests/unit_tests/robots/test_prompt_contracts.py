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

"""Cross-robot prompt rendering and contract tests."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

from rpent.robots import enumerate_robots, get_robot_spec

_PLACEHOLDER_RE = re.compile(r"\{\{[^{}]+\}\}")

_BASE_VARS: dict[str, object] = {
    "mode": "eval",
    "policy_mode": "tools",
    "policy_kind": "vla",
    "policy_backend": "lingbot",
    "vla_backend": "vpp2",
    "vla_enabled": False,
    "generic_tools": False,
    "geometry": False,
    "skills": True,
    "reset": False,
    "end_episode": False,
    "restricted_shell": False,
    "suite": "libero_object",
    "task": "0",
    "task_id": 0,
    "task_name": "CloseDrawer",
    "task_type": "close_drawer",
    "task_config": "demo_randomized",
    "task_instruction": "Close the top drawer.",
    "instruction": "Close the top drawer.",
    "setup": "Object placed on table.",
    "success_criteria": "Drawer fully closed.",
    "constraints": "Stay within table bounds.",
    "layout": "tabletop",
    "env_cfg_type": "default",
    "policy_control": "VPP2 action chunks",
    "task_summary": "Pick and place on tabletop.",
    "reference_tag": "demo_s0",
    "split": "target50",
    "seed": 0,
    "recipe_tag": "demo_s0",
    "max_episode_steps": 500,
    "output_dir": "/tmp/rpent-test-output",
    "workdir": "/tmp/rpent-test-workdir",
    "explore_attempts_per_session": 3,
    "session_number": 1,
    "session_max": 2,
    "code_policy_api": "### robo.view_env_state(**arguments)\nInspect state.\n{}",
}


def _make_memory_dir(tmp_path: Path) -> Path:
    memory_dir = tmp_path / "memory"
    (memory_dir / "global").mkdir(parents=True, exist_ok=True)
    (memory_dir / "global" / "GLOBAL_MEMORY.md").write_text(
        "# Global\n", encoding="utf-8"
    )
    return memory_dir


def _vars(tmp_path: Path | None = None, **overrides: object) -> dict[str, object]:
    merged = {**_BASE_VARS, **overrides}
    if merged["policy_mode"] == "code":
        return merged

    memory_dir = (
        _make_memory_dir(tmp_path)
        if tmp_path is not None
        else Path("/tmp/rpent-test-memory")
    )
    merged.setdefault("memory_dir", str(memory_dir))
    merged.setdefault(
        "memory_inbox", str(memory_dir / "_internal" / "inbox" / "demo_s0")
    )
    return merged


@pytest.mark.parametrize("robot_name", sorted(enumerate_robots()))
def test_all_robots_render_eval_explore_and_code_without_unresolved_placeholders(
    robot_name: str,
    tmp_path: Path,
) -> None:
    """Every registered robot renders cleanly across all supported modes."""
    spec = get_robot_spec(robot_name)
    assert spec.prompts.code_system is not None, (
        f"robot {robot_name!r} must define PromptBundle.code_system"
    )

    cases: list[dict[str, object]] = [
        _vars(tmp_path, mode="eval", policy_mode="tools"),
        _vars(tmp_path, mode="eval", policy_mode="code"),
    ]
    if spec.supports_exploration:
        cases.append(_vars(tmp_path, mode="explore", policy_mode="tools"))
    if not spec.supports_human_interactive_exploration:
        cases.append(
            _vars(policy_mode="code", context_strategy="reconstructed_history")
        )
    if spec.supports_no_am:
        cases.append(
            _vars(
                tmp_path,
                mode="eval",
                policy_mode="code",
                no_am=True,
                policy_kind=None,
                policy_backend=None,
                vla_backend=None,
                vla_enabled=False,
            )
        )

    for case in cases:
        for variant in ("system", "user"):
            rendered = spec.prompts.render(variant, variables=case)
            assert rendered.strip(), f"{robot_name}/{variant} rendered empty"
            if variant == "system" and case.get("context_strategy"):
                assert "Stateless turn model" in rendered
            unresolved = _PLACEHOLDER_RE.findall(rendered)
            assert not unresolved, (
                f"{robot_name}/{variant} left unresolved placeholders: {unresolved}"
            )


def test_code_policy_module_keeps_tool_import_lazy() -> None:
    """Importing PromptBundle or code_policy must not eagerly import pydantic."""
    code = (
        "import sys; "
        "import rpent.robots.prompt_bundle; "
        "assert 'rpent.tools.base' not in sys.modules; "
        "assert 'pydantic' not in sys.modules"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_robocasa_prompts_reference_top_level_success_not_state_success(
    tmp_path: Path,
) -> None:
    """RoboCasa prompts match view_env_state's top-level success/terminated keys."""
    spec = get_robot_spec("robocasa")
    for mode in ("eval", "explore"):
        for variant in ("system", "user"):
            rendered = spec.prompts.render(
                variant, variables=_vars(tmp_path, mode=mode)
            )
            assert "state.success" not in rendered
        system = spec.prompts.render("system", variables=_vars(tmp_path, mode=mode))
        assert "success == true" in system
        assert "robocasa_terminated" in system


def test_libero_code_policy_matches_generic_rgbd_and_geometry_schemas() -> None:
    """LIBERO code_policy switches back_project guidance when RGB-D/geometry is active."""
    spec = get_robot_spec("libero")

    standard = spec.prompts.render(
        "system",
        variables=_vars(policy_mode="code", generic_tools=False, geometry=False),
    )
    assert "row_range" in standard and "col_range" in standard
    assert "robo.back_project" in standard
    assert "robo.set_gripper(gripper=1, steps=8)" in standard

    generic = spec.prompts.render(
        "system",
        variables=_vars(policy_mode="code", generic_tools=True, geometry=False),
    )
    assert "row_range" not in generic
    assert "col_range" not in generic
    assert "points_rc" in generic
    assert "samples_xyz" in generic
    assert "surface_xyz" in generic
    assert "visible_bounds_xyz" in generic
    assert "robo.geometry" not in generic

    with_geometry = spec.prompts.render(
        "system",
        variables=_vars(policy_mode="code", generic_tools=True, geometry=True),
    )
    assert "row_range" not in with_geometry
    assert "points_rc" in with_geometry
    assert "robo.geometry" in with_geometry


def _robot_knowledge(prompt: str) -> str:
    body = prompt.split("\nRobot operating knowledge\n", 1)[1]
    knowledge, separator, _ = body.partition("\nAPI reference\n")
    assert separator
    return knowledge


@pytest.mark.parametrize(
    ("policy_mode", "finish"), [("tools", "finish"), ("code", "robo.finish")]
)
def test_dual_franka_eval_prompt_mentions_operator_gates(
    policy_mode: str, finish: str
) -> None:
    """Evaluation requires a fresh terminal verdict after the operator says continue."""
    prompts = get_robot_spec("dual_franka").prompts
    rendered = prompts.render("system", variables=_vars(policy_mode=policy_mode))
    assert "request_scene_reset" in rendered
    rules = _robot_knowledge(rendered) if policy_mode == "code" else rendered
    assert "`request_operator_verdict`" in rules
    assert "`continue`" in rules and "request another verdict" in rules
    assert f"`{finish}` only for `success` or `failure`" in rules


def test_code_policy_prompts_use_robo_namespace_and_respect_vla_flags() -> None:
    """Code-mode prompts use robo.* syntax and reflect action-model availability."""
    robolab_user = get_robot_spec("robolab").prompts.render(
        "user", variables=_vars(policy_mode="code")
    )
    assert "robo.view_env_state(step=0)" in robolab_user

    metaworld = get_robot_spec("metaworld").prompts
    mw_sys = metaworld.render("system", variables=_vars(policy_mode="code"))
    mw_user = metaworld.render("user", variables=_vars(policy_mode="code"))
    assert "robo.view_env_state()" in mw_user
    assert "robo.view_env_state(step=-1)" not in mw_sys
    mw_rules = _robot_knowledge(mw_sys)
    assert "robo.back_project" in mw_rules
    assert "robo.move_to" in mw_rules
    assert "robo.finish" in mw_rules
    assert "step=-1" not in mw_user
    # Non-code mode renders tool names without the robo. prefix.
    mw_tools_sys = metaworld.render("system", variables=_vars(policy_mode="tools"))
    assert "robo." not in mw_tools_sys and "back_project" in mw_tools_sys

    franka_sys = get_robot_spec("franka").prompts.render(
        "system", variables=_vars(policy_mode="code")
    )
    franka_rules = _robot_knowledge(franka_sys)
    assert "robo.view_env_state" in franka_rules
    assert "robo.move_delta" in franka_rules

    efe_sys = get_robot_spec("efe").prompts.render(
        "system",
        variables=_vars(policy_mode="code", end_episode=True),
    )
    efe_rules = _robot_knowledge(efe_sys)
    assert "robo.efe_observe" in efe_rules
    assert "robo.efe_recover" in efe_rules
    assert "robo.efe_end_episode" in efe_rules
    assert "robo.finish" in efe_rules

    yam = get_robot_spec("yam").prompts
    yam_vla = yam.render(
        "system", variables=_vars(policy_mode="code", task_id=1, vla_enabled=True)
    )
    yam_no_am = yam.render(
        "system", variables=_vars(policy_mode="code", vla_enabled=False)
    )
    assert "robo.pi05_act is available" in yam_vla
    assert "pi05_act is not available" in yam_no_am
    for prompt in (yam_vla, yam_no_am):
        assert "robo.set_gripper(arm=" in _robot_knowledge(prompt)
        assert "robo.release(arm=" in _robot_knowledge(prompt)
    yam_tools = yam.render("system", variables=_vars())
    assert "robo." not in yam_tools and "set_gripper(arm=" in yam_tools

    robotwin_wam = get_robot_spec("robotwin").prompts.render(
        "system", variables=_vars(policy_mode="code", policy_kind="wam")
    )
    wam_rules = _robot_knowledge(robotwin_wam)
    assert "robo.view_env_state" in wam_rules
    assert "robo.wam_act" in wam_rules
    assert "robo.finish" in wam_rules
