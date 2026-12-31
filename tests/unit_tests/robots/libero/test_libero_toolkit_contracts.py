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

"""Offline contracts for the LIBERO toolkit."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from components.models.sam3.client import Sam3Result
from robots.libero import robot_spec, toolkit, tools
from robots.libero.observations import LiberoGeometryObservations
from robots.libero.tools import LiberoPrimitives
from rpent.dashboard.events import NullDashboardEventSink
from rpent.memory import MemoryManager
from rpent.robots import RunConfig
from rpent.robots.runtime import select_runtime_components
from rpent.session import EnvState
from rpent.tools import Toolkit, ToolResult
from rpent.tools.common import CommonTools
from rpent.utils import templates
from rpent.utils.config import get_repo_root

COMMON_TOOLS = {"read_text_file", "write_text_file", "list_dir", "finish"}

EVALUATION_TOOLS = COMMON_TOOLS | {
    "view_env_state",
    "move_to",
    "pi0_pick",
    "pi0_doubled",
    "release",
    "set_gripper",
    "rotate_wrist",
    "rotate_pitch",
    "move_pose",
    "move_delta",
    "view_camera_meta",
    "segment",
    "back_project",
}


def test_dashboard_accepts_numeric_and_hold_gripper_commands():
    dashboard = robot_spec.get_robot_spec().resolve_dashboard(argparse.Namespace())
    tools = (
        LiberoPrimitives.move_to,
        LiberoPrimitives.move_pose,
        LiberoPrimitives.move_delta,
    )
    schemas = {tool.name: tool.input_schema for tool in tools}
    assert schemas.keys() <= set(dashboard["primitives"])
    if not shutil.which("node") and not os.environ.get("CI"):
        pytest.skip("Node.js not found on PATH")

    controls = get_repo_root() / "rpent/dashboard/static/primitive_controls.js"
    subprocess.run(
        ["node", "--input-type=module", "-", json.dumps(schemas)],
        input=controls.read_text()
        + """
import assert from "node:assert/strict";
for (const [name, input_schema] of Object.entries(JSON.parse(process.argv[2]))) {
  const result = analyzePrimitiveSchema({input_schema});
  assert.ok(result.supported, name + ": " + result.reason);
  assert.equal(result.fields.find(f => f.name === "gripper").type, "number-or-string");
}
""",
        text=True,
        check=True,
    )


def _record(step_idx: int = 0) -> SimpleNamespace:
    return SimpleNamespace(step_idx=step_idx, terminated=False)


def _tool_names(robot_toolkit: Toolkit) -> set[str]:
    return {definition.name for definition in robot_toolkit.list_tools()}


def _readonly_names(robot_toolkit: Toolkit) -> set[str]:
    return {
        definition.name
        for definition in robot_toolkit.list_tools()
        if definition.readonly
    }


def _run_config(memory_dir: Path, *, recipe_tag: str = "cell-s0") -> RunConfig:
    return RunConfig(
        recipe_tag=recipe_tag,
        output_dir=memory_dir.parent / "run",
        prompt_vars={"memory_dir": str(memory_dir)},
        task_desc={},
    )


@pytest.mark.parametrize("backend", ["cosmos-policy", "fast-wam"])
def test_wam_configuration_and_toolkit_use_local_memory(tmp_path, monkeypatch, backend):
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir")
    parser.add_argument("--memory-profile")
    parser.add_argument("--memory-dir")
    parser.add_argument("--planner", default="api")
    parser.add_argument("--explore", action="store_true")
    spec = robot_spec.get_robot_spec()
    spec.add_cli_args(parser, False)
    args = parser.parse_args(
        [
            "--suite",
            "libero_spatial_task",
            "--task",
            "0",
            "--am-backend",
            backend,
            "--am-endpoint",
            "http://localhost:8116",
        ]
    )
    config = spec.parse_config(args)
    assert args.libero_type == "pro" and args.memory_profile == "local"
    assert Path(config.prompt_vars["memory_dir"]).name == backend
    assert "wam" in {
        item["name"] for item in spec.resolve_dashboard(args)["runtime_components"]
    }
    for name in ("system", "user"):
        prompt = spec.prompts.render(
            name, variables={**config.prompt_vars, "output_dir": str(tmp_path)}
        )
        assert "wam_act" in prompt and "pi0_pick" not in prompt
    monkeypatch.setattr(
        toolkit, "LiberoToolkit", lambda **kwargs: SimpleNamespace(**kwargs)
    )
    instance = robot_spec.get_toolkit(
        runtime_kwargs={},
        dashboard_events=NullDashboardEventSink(),
        config=config,
    )
    assert isinstance(instance.memory, MemoryManager)
    assert instance.memory.root == Path(config.prompt_vars["memory_dir"]).resolve()
    args.memory_dir = str(tmp_path / "custom-memory")
    assert spec.parse_config(args).prompt_vars["memory_dir"] == args.memory_dir
    args.memory_profile = "hf"
    with pytest.raises(ValueError, match="no compatible HF corpus"):
        spec.parse_config(args)


@pytest.mark.parametrize("backend", ["pi05", "cosmos-policy"])
def test_no_am_runtime_starts_only_environment_and_sam3(tmp_path, monkeypatch, backend):
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir")
    parser.add_argument("--memory-profile")
    parser.add_argument("--memory-dir")
    parser.add_argument("--policy-mode", default="code")
    parser.add_argument("--no-am", action="store_true")
    spec = robot_spec.get_robot_spec()
    spec.add_cli_args(parser, False)
    args = parser.parse_args(
        ["--suite", "libero_object", "--task", "0", "--no-am", "--am-backend", backend]
    )
    config = spec.parse_config(args)
    assert config.task_desc["policy_kind"] is None
    assert config.task_desc["policy_backend"] is None
    components = {
        component["name"]
        for component in select_runtime_components(
            args, spec.resolve_dashboard(args)["runtime_components"]
        )
    }
    assert {"env", "sam3"} <= components
    assert components.isdisjoint({"wam", "vla"})

    started = []

    def spawn(daemons, events, component, starter):
        started.append(component)
        return None, object()

    monkeypatch.setattr(robot_spec, "try_spawn_server", spawn)
    monkeypatch.setattr(robot_spec, "try_wait_server", lambda *a, **kw: {})
    spec.init_runtime(args, tmp_path, NullDashboardEventSink(), None)
    assert started == ["env", "sam3"]


def test_toolkit_factory_configures_memory_access_by_mode(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    captured: list[dict[str, Any]] = []

    def fake_toolkit(**kwargs: Any) -> SimpleNamespace:
        captured.append(kwargs)
        return SimpleNamespace(**kwargs)

    monkeypatch.setattr(toolkit, "LiberoToolkit", fake_toolkit)
    memory_dir = tmp_path / "libero-memory"
    config = _run_config(memory_dir)

    evaluation = robot_spec.get_toolkit(
        runtime_kwargs={"env": "evaluation"},
        dashboard_events=NullDashboardEventSink(),
        config=config,
    )
    exploration = robot_spec.get_toolkit(
        runtime_kwargs={"env": "exploration"},
        dashboard_events=NullDashboardEventSink(),
        config=config,
        mode="exploration",
        attempts_per_session=2,
        state_output_dir=tmp_path / "state",
    )

    assert evaluation.memory.root == memory_dir.resolve()
    assert exploration.memory.root == memory_dir.resolve()
    evaluation_write = CommonTools(memory=evaluation.memory).write_text_file
    exploration_write = CommonTools(memory=exploration.memory).write_text_file
    own_draft = memory_dir / "_internal" / "inbox" / config.recipe_tag / "draft.md"
    with pytest.raises(PermissionError, match="writing to memory is denied"):
        evaluation_write(str(own_draft), "draft")
    assert exploration_write(str(own_draft), "draft").data["bytes_written"] == 5
    assert captured[0]["mode"] == "evaluation"
    assert captured[1]["mode"] == "exploration"
    assert captured[1]["attempts_per_session"] == 2


@pytest.mark.parametrize("enabled", [False, True])
def test_generic_localization_is_registered_with_libero_observations(
    tmp_path, monkeypatch, fake_single_arm_primitives, enabled
):
    fake = fake_single_arm_primitives.for_robot(toolkit.libero_tools.LiberoPrimitives)
    monkeypatch.setattr(toolkit.libero_tools, "LiberoPrimitives", fake)
    monkeypatch.setattr(toolkit.libero_tools, "dump_state", lambda *a, **kw: _record())
    monkeypatch.setattr(
        templates, "default_variables", lambda: {"output_dir": str(tmp_path)}
    )
    mask = np.ones((4, 4), dtype=bool)
    sam = SimpleNamespace(
        segment=lambda *a, **kw: Sam3Result(found=True, mask=mask, score=0.9)
    )
    tk = toolkit.LiberoToolkit(
        runtime_kwargs={"env": object(), "sam3_client": sam},
        generic_tools=True,
        geometry_grounder=object() if enabled else None,
        dashboard_events=NullDashboardEventSink(),
        memory=MemoryManager(tmp_path / "memory"),
        state_output_dir=tmp_path / "state",
    )
    assert _tool_names(tk) == EVALUATION_TOOLS | ({"geometry"} if enabled else set())
    assert {"back_project", "segment"} <= _readonly_names(tk)
    if enabled:
        assert "geometry" in _readonly_names(tk)
        schema = tk._tools["geometry"].input_schema["properties"]
        assert set(schema) == {
            "query",
            "camera",
            "step",
            "measurement",
            "required_geometry",
        }

    with tk.state.record_step(state={}) as step:
        tk.state.save("agentview_policy.png", np.ones((4, 4, 3), np.uint8), step=step)
        tk.state.save("agentview_high.png", np.zeros((4, 4, 3), np.uint8), step=step)
        tk.state.save("wrist_high.png", np.zeros((600, 800, 3), np.uint8), step=step)
        depth = np.full((4, 4), 0.5, np.float32)
        depth[3, 1] = 0.75
        tk.state.save("agentview_depth_high.npy", depth, step=step)
        tk.state.save(
            "agentview_metadata.json",
            {
                "height": 4,
                "width": 4,
                "intrinsic_K": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                "extrinsic_cam2world": np.eye(4).tolist(),
            },
            step=step,
        )
    expected_view = toolkit.libero_tools.view_env_state(step, state=tk.state)
    assert tk.execute_tool("view_env_state", {"step": step}) == expected_view
    policy, calibrated, rgb_only = expected_view.image_metadata
    assert policy.role == "policy" and policy.world_artifact is None
    assert policy.pixel_order is None
    assert calibrated.role == "calibration_frame"
    assert calibrated.world_artifact is None
    assert calibrated.pixel_order == "row_col"
    assert rgb_only.role == "rgb_only" and rgb_only.world_artifact is None
    assert rgb_only.pixel_order is None
    after_action = tk.get_env_state(
        command={"action": "release"}, result={}, elapsed_s=0.5
    )
    assert after_action == ToolResult(
        data={**expected_view.data, "agent_elapsed_s": 0.5},
        images=expected_view.images,
        image_metadata=expected_view.image_metadata,
    )

    selected = tk.execute_tool(
        "back_project",
        {
            "camera": "agentview",
            "step": step,
            "selection": {"image_shape": [2, 2], "points_rc": [[1, 0]]},
        },
    )
    assert selected.data["samples_xyz"] == [[0.75, 2.25, 0.75]]
    segmented = tk.execute_tool(
        "segment", {"camera": "agentview", "step": step, "prompt": "cup"}
    )
    assert (
        segmented.data["found"]
        and segmented.data["evidence_status"] == "identity_unchecked"
    )
    assert tk.state.latest_step == step


def test_pinned_wrist_sample_uses_its_own_calibration(tmp_path):
    state = EnvState(tmp_path)
    for x in (0.0, 0.1):
        pose = np.eye(4)
        pose[0, 3] = x
        with state.record_step(state={}) as step:
            state.save("wrist_high.png", np.zeros((8, 8, 3), dtype=np.uint8), step=step)
            state.save("wrist_depth_high.npy", np.ones((8, 8), np.float32), step=step)
            state.save(
                "wrist_metadata.json",
                {
                    "width": 4,
                    "height": 4,
                    "intrinsic_K": [[4, 0, 2], [0, 4, 2], [0, 0, 1]],
                    "extrinsic_cam2world": pose.tolist(),
                },
                step=step,
            )
    obs = LiberoGeometryObservations(state)
    historical = obs.get_observation(camera="wrist", step=0)
    latest = obs.get_observation(camera="wrist", step=-1)
    assert historical.camera_to_world[0, 3] == 0.0
    assert latest.camera_to_world[0, 3] == 0.1
    assert historical.world_frame_id == latest.world_frame_id
    np.testing.assert_array_equal(latest.intrinsics, [[8, 0, 4], [0, 8, 4], [0, 0, 1]])
    with pytest.raises(ValueError, match="calibrated RGB-D pair"):
        obs.get_observation(camera="agentview", step=0)


def test_generic_tools_and_geometry_are_opt_in(
    tmp_path, monkeypatch, fake_single_arm_primitives
):
    parser = argparse.ArgumentParser()
    parser.add_argument("--planner", default="api")
    parser.add_argument("--memory-profile")
    parser.add_argument("--memory-dir")
    parser.add_argument("--output-dir")
    spec = robot_spec.get_robot_spec()
    spec.add_cli_args(parser, False)
    primitives = fake_single_arm_primitives.for_robot(
        toolkit.libero_tools.LiberoPrimitives
    )
    monkeypatch.setattr(toolkit.libero_tools, "LiberoPrimitives", primitives)
    monkeypatch.setattr(toolkit.libero_tools, "dump_state", lambda *a, **kw: _record())
    monkeypatch.setattr(robot_spec, "get_memory_dir", lambda _: tmp_path / "memory")
    monkeypatch.setattr(templates, "get_output_dir", lambda: tmp_path)
    arguments = [
        "--suite",
        "libero_spatial_task",
        "--task",
        "0",
        "--output-dir",
        str(tmp_path / "run"),
    ]
    for flags, generic, geometry in [
        ([], False, False),
        (["--no-rgbd-tools", "--no-geometry"], False, False),
        (["--rgbd-tools"], True, False),
        (["--geometry", "--molmo-endpoint", "http://localhost:8118"], True, True),
    ]:
        args = parser.parse_args(arguments + flags)
        config = spec.parse_config(args)
        assert config.prompt_vars["generic_tools"] is generic
        assert config.prompt_vars["geometry"] is geometry
        prompt = spec.prompts.render(
            "system", variables={**config.prompt_vars, "output_dir": str(tmp_path)}
        )
        assert ("points_rc" in prompt and "box_rc" in prompt) is generic
        assert ('back_project({"row":' in prompt) is not generic
        assert ("mutually exclusive" in prompt) is not generic
        assert ("accepted `geometry` measurements" in prompt) is geometry
        assert ("insufficient_evidence" in prompt) is geometry
        assert "pro_hybrid_guide.md" not in prompt
        assert "strict_hybrid_guide.md" not in prompt
        assert "env_calibration.md" not in prompt
        assert "{{" not in prompt

        tk = robot_spec.get_toolkit(
            config=config,
            runtime_kwargs={
                "env": object(),
                "sam3_client": object(),
                "geometry_grounder": object() if geometry else None,
            },
            dashboard_events=NullDashboardEventSink(),
            state_output_dir=tmp_path / "state",
        )
        schemas = {tool.name: tool.args_schema for tool in tk.list_tools()}
        examples = re.findall(
            r"\b(back_project|segment|geometry)\((\{.*?\})\)", prompt, re.S
        )
        expected = {"back_project", "segment"} | ({"geometry"} if geometry else set())
        assert {name for name, _ in examples} == expected
        for name, example in examples:
            payload = json.loads(re.sub(r"\b(?:ROW|COL|NN)\b", "0", example))
            schemas[name].model_validate(payload, strict=True)
            if generic and name == "segment" and "point" in payload:
                assert "image_shape" in payload


def test_no_external_markdown_guides_in_libero_or_robotwin():
    from robots.robotwin import robot_spec as robotwin_spec

    for spec_mod in (robot_spec, robotwin_spec):
        guides_dir = Path(spec_mod.__file__).with_name("guides")
        assert not list(guides_dir.glob("*.md")) if guides_dir.exists() else True


@pytest.mark.parametrize(
    "settings",
    [
        {"mode": "eval", "memory_profile": "hf"},
        {"mode": "eval", "memory_profile": "local"},
        {"mode": "explore"},
        {"policy_kind": "wam"},
    ],
)
def test_rgbd_menu_preserves_the_planners_task_and_memory_instructions(settings):
    prompts = robot_spec.get_robot_spec().prompts
    baseline = prompts.system(settings)
    original_user = prompts.user(settings)

    rgbd = {**settings, "generic_tools": True}
    assert prompts.user(rgbd) == original_user
    rgbd_system = prompts.system(rgbd)
    if settings.get("policy_kind") == "wam":
        assert len(baseline) == 2
        assert "PERCEPTION AND LOCALIZATION" in rgbd_system
        assert "points_rc" in rgbd_system["PERCEPTION AND LOCALIZATION"]
    for key in baseline:
        if key != "PERCEPTION AND LOCALIZATION":
            assert rgbd_system[key] == baseline[key]

    variables = {**rgbd, "geometry": True}
    actual = prompts.system(variables)
    user = prompts.user(variables)
    assert user["TASK"] == original_user["TASK"]
    assert "`geometry`" in user["BEGIN"]
    assert "`geometry`" in actual["PERCEPTION AND LOCALIZATION"]
    for key in baseline:
        if key != "PERCEPTION AND LOCALIZATION":
            assert actual[key] == baseline[key]

    if settings.get("policy_kind") == "wam":
        direct = prompts.system({**settings, "enable_direct_action": True})
        assert "execute_action" in direct["ACTION AND VERIFICATION"]


def test_toolkit_modes_construct_with_fake_primitives(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    fake_single_arm_primitives: type[Any],
) -> None:
    fake_single_arm_primitives = fake_single_arm_primitives.for_robot(
        toolkit.libero_tools.LiberoPrimitives
    )
    dumped: list[Any] = []
    monkeypatch.setattr(
        templates, "default_variables", lambda: {"output_dir": "/offline/output"}
    )
    monkeypatch.setattr(
        toolkit.libero_tools,
        "LiberoPrimitives",
        fake_single_arm_primitives,
    )
    monkeypatch.setattr(
        toolkit.libero_tools,
        "dump_state",
        lambda primitives, state, log: dumped.append(primitives) or _record(),
    )

    evaluation = toolkit.LiberoToolkit(
        runtime_kwargs={"env": object()},
        dashboard_events=NullDashboardEventSink(),
        memory=MemoryManager(tmp_path / "evaluation-memory"),
        mode="evaluation",
        state_output_dir=tmp_path / "evaluation",
    )
    exploration = toolkit.LiberoToolkit(
        runtime_kwargs={"env": object()},
        dashboard_events=NullDashboardEventSink(),
        memory=MemoryManager(
            tmp_path / "exploration-memory",
            memory_access="inbox_write",
            inbox_cell_tag="offline-cell",
        ),
        mode="exploration",
        attempts_per_session=3,
        state_output_dir=tmp_path / "exploration",
    )

    assert _tool_names(evaluation) == EVALUATION_TOOLS
    assert _tool_names(exploration) == EVALUATION_TOOLS | {"reset"}
    assert _readonly_names(evaluation) == (
        COMMON_TOOLS - {"write_text_file", "finish"}
    ) | {
        "view_env_state",
        "view_camera_meta",
        "back_project",
        "segment",
    }
    write_decl = evaluation.get_tool("write_text_file")
    assert write_decl is not None
    assert write_decl.readonly is False
    assert write_decl.lock_group == "workspace"
    assert write_decl.observation_mode == "none"
    assert _readonly_names(exploration) == _readonly_names(evaluation)
    assert len(dumped) == 2
    assert all(
        instance.reset_calls == 1 for instance in fake_single_arm_primitives.instances
    )
    assert all(
        instance.recording_started for instance in fake_single_arm_primitives.instances
    )
    assert all(
        callable(instance.kwargs["check_cancelled"])
        for instance in fake_single_arm_primitives.instances
    )

    refused = exploration.execute_tool(
        "finish", {"status": "failure", "summary": "first attempt"}
    )
    assert refused.data["error"] == "finish refused"
    assert refused.data.get("_finish", False) is False

    exploration.get_env_state = lambda *, command, result, elapsed_s: ToolResult(
        data=dict(result)
    )
    assert (
        exploration.execute_tool("reset", {"reason": "new approach"}).data["attempt"]
        == 2
    )
    assert (
        exploration.execute_tool("reset", {"reason": "third approach"}).data["attempt"]
        == 3
    )
    allowed = exploration.execute_tool(
        "finish", {"status": "failure", "summary": "budget spent"}
    )
    assert allowed.data.get("_finish", False) is True


def test_parallel_segments_preserve_artifacts_without_capturing_state(
    tmp_path, monkeypatch
):
    state = EnvState(tmp_path / "state")
    with state.record_step(state={}):
        state.save("agentview.png", np.zeros((4, 4, 3), dtype=np.uint8))
        state.save("agentview_depth.npy", np.ones((4, 4), np.float32))
        state.save(
            "agentview_metadata.json",
            {
                "width": 4,
                "height": 4,
                "intrinsic_K": np.eye(3).tolist(),
                "extrinsic_cam2world": np.eye(4).tolist(),
            },
        )
    calls = 4
    inference_barrier = threading.Barrier(calls, timeout=5)
    projection_barrier = threading.Barrier(calls, timeout=5)
    project = toolkit.libero_tools._mask_to_world

    def project_together(mask, depth_map, camera_meta):
        projection_barrier.wait()
        return project(mask, depth_map, camera_meta)

    monkeypatch.setattr(toolkit.libero_tools, "_mask_to_world", project_together)

    def segment(image, **kwargs):
        # Every inference must enter before any returns: segment stays readonly.
        inference_barrier.wait()
        return Sam3Result(found=True, mask=np.ones((4, 4), dtype=bool), score=1.0)

    primitives = toolkit.libero_tools.LiberoPrimitives(
        env=object(),
        model=object(),
        sam3_client=SimpleNamespace(segment=segment),
        check_cancelled=lambda: None,
    )
    robot_toolkit = Toolkit(
        dashboard_events=NullDashboardEventSink(),
        state=state,
        memory=MemoryManager(tmp_path / "memory"),
    )
    definition = primitives.segment
    robot_toolkit.add_tool(definition.with_handler(partial(definition, state=state)))
    captured = []

    def capture(**kwargs):
        captured.append(kwargs)
        return ToolResult(data={})

    robot_toolkit.get_env_state = capture
    prompts = [f"object {index}" for index in range(calls)]
    with ThreadPoolExecutor(max_workers=calls) as pool:
        results = list(
            pool.map(
                lambda prompt: robot_toolkit.execute_tool(
                    "segment", {"prompt": prompt}
                ),
                prompts,
            )
        )

    assert captured == []
    assert len(state.records()) == 1
    assert all(not result.is_error for result in results)
    assert {result.data["segment_artifact"] for result in results} == {
        f"segment_{index:02d}.json" for index in range(calls)
    }
    for prompt, result in zip(prompts, results):
        artifact = state.load(result.data["segment_artifact"], step=0)
        assert artifact["prompt"] == prompt
        assert artifact["source_step"] == 0
        assert result.images == [
            state.load_bytes(result.data["overlay_artifact"], step=0)
        ]

    # A failed JSON write must not release an index for another call to reuse.
    monkeypatch.setattr(toolkit.libero_tools, "_mask_to_world", project)
    primitives._sam3_client.segment = lambda *args, **kwargs: Sam3Result(
        found=True, mask=np.ones((4, 4), dtype=bool), score=1.0
    )
    save = state.save

    def fail_segment_save(name, value, **kwargs):
        if name == f"segment_{calls:02d}.json":
            return None
        return save(name, value, **kwargs)

    monkeypatch.setattr(state, "save", fail_segment_save)
    failed = robot_toolkit.execute_tool("segment", {"prompt": "failed"})
    assert failed.data["code"] == "segment_artifact_save_failed"
    result = robot_toolkit.execute_tool("segment", {"prompt": "next"})
    assert result.data["segment_artifact"] == f"segment_{calls + 1:02d}.json"
    assert state.load(result.data["segment_artifact"], step=0)["prompt"] == "next"


def test_back_project_uses_matching_recorded_resolution(tmp_path):
    from rpent.tools.perception import back_project

    state = EnvState(tmp_path)
    with state.record_step(state={}):
        for suffix, scale in (("", 1), ("_high", 2)):
            shape = (2 * scale, 3 * scale, 3)
            state.save(f"wrist{suffix}.png", np.zeros(shape, np.uint8))
            state.save(
                f"wrist_depth{suffix}.npy",
                np.full(shape[:2], float(scale), np.float32),
            )
        state.save(
            "wrist_metadata.json",
            {
                "width": 3,
                "height": 2,
                "intrinsic_K": np.eye(3).tolist(),
                "extrinsic_cam2world": np.eye(4).tolist(),
            },
        )
    provider = LiberoGeometryObservations(state)
    for scale in (1, 2):
        result = back_project(
            camera="wrist",
            step=0,
            observations=provider,
            selection={"image_shape": [2 * scale, 3 * scale], "points_rc": [[1, 2]]},
        )
        assert result.data["samples_xyz"] == [[2.0, 1.0, float(scale)]]


def test_world_projection_preserves_unmasked_depth_and_camera_axes():
    from rpent.spatial.projection import world_from_depth

    meta = {"intrinsic_K": np.eye(3), "extrinsic_cam2world": np.eye(4)}
    world = world_from_depth(
        np.array([[0, -1, 2]]),
        meta["intrinsic_K"],
        meta["extrinsic_cam2world"],
        camera_axes="opencv",
        mask_invalid=False,
    )
    assert world.dtype == np.float64
    np.testing.assert_array_equal(world, [[[0, 0, 0], [-1, 0, -1], [4, 0, 2]]])


def test_save_observation_artifacts_writes_float32_depth_npy_without_world_npz(
    tmp_path,
):
    class FakeEnv:
        terminated = False
        truncated = False

        def raw_obs(self):
            return {
                "agentview_image": np.arange(4 * 4 * 3, dtype=np.uint8).reshape(
                    4, 4, 3
                ),
                "agentview_depth": np.linspace(0.2, 0.8, 16, dtype=np.float32).reshape(
                    4, 4
                ),
                "robot0_eye_in_hand_image": np.zeros((4, 4, 3), dtype=np.uint8),
                "robot0_eye_in_hand_depth": np.full((4, 4), 0.5, dtype=np.float32),
                "robot0_eef_pos": [0.0, 0.0, 0.5],
                "robot0_eef_quat": [0.0, 0.0, 0.0, 1.0],
                "robot0_gripper_qpos": [0.02, -0.02],
            }

        def get_task_language(self):
            return "test"

        def get_camera_meta(self, camera_name, height, width):
            return {
                "camera_name": camera_name,
                "height": height,
                "width": width,
                "intrinsic_K": [
                    [float(width), 0.0, width / 2],
                    [0.0, float(height), height / 2],
                    [0.0, 0.0, 1.0],
                ],
                "extrinsic_cam2world": np.eye(4).tolist(),
            }

        def render_camera(self, camera_name, height, width, depth=True):
            rgb = np.zeros((height, width, 3), dtype=np.uint8)
            d = np.full((height, width), 0.75, dtype=np.float32)
            return rgb, d

    state = EnvState(tmp_path)
    primitives = toolkit.libero_tools.LiberoPrimitives(
        env=FakeEnv(),
        model=None,
        sam3_client=None,
        check_cancelled=lambda: None,
    )
    primitives.set_obs(
        {"main_images": np.zeros((4, 4, 3), np.uint8), "states": np.zeros(8)}
    )
    record = tools.dump_state(primitives, state)

    for expected in (
        "agentview_depth.npy",
        "wrist_depth.npy",
        "agentview_depth_high.npy",
        "wrist_depth_high.npy",
        "agentview_metadata.json",
        "wrist_metadata.json",
        "agentview_metadata_high.json",
        "wrist_metadata_high.json",
    ):
        assert expected in record.artifacts
    for forbidden in (
        "agentview_world.npz",
        "wrist_world.npz",
        "agentview_world_high.npz",
        "wrist_world_high.npz",
        "agentview_depth.npz",
        "wrist_depth.npz",
    ):
        assert forbidden not in record.artifacts

    raw_d = primitives.env.raw_obs()["agentview_depth"]
    saved_d = state.load("agentview_depth.npy", step=record.step_idx)
    assert saved_d.dtype == np.float32
    np.testing.assert_array_equal(saved_d, raw_d[::-1])

    for name in ("wrist_depth.npy", "agentview_depth_high.npy", "wrist_depth_high.npy"):
        assert state.load(name, step=record.step_idx).dtype == np.float32


def test_libero_back_project_and_segment_math_equivalence(tmp_path):
    state = EnvState(tmp_path)
    height, width = 8, 10
    rng = np.random.default_rng(7)
    depth = rng.uniform(0.3, 2.0, size=(height, width)).astype(np.float32)
    depth[0, 0] = 15.0  # beyond far clip (> 10m)
    k = np.array([[12.0, 0.0, 5.0], [0.0, 11.0, 4.0], [0.0, 0.0, 1.0]])
    pose = np.array(
        [
            [0.0, -1.0, 0.0, 0.2],
            [1.0, 0.0, 0.0, -0.1],
            [0.0, 0.0, 1.0, 0.8],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    meta = {
        "height": height,
        "width": width,
        "intrinsic_K": k.tolist(),
        "extrinsic_cam2world": pose.tolist(),
    }
    from rpent.spatial.projection import world_from_depth

    expected_world = world_from_depth(
        depth,
        meta["intrinsic_K"],
        meta["extrinsic_cam2world"],
        camera_axes="opencv",
        mask_invalid=False,
    )

    with state.record_step(state={}) as step:
        state.save(
            "agentview_high.png", np.zeros((height, width, 3), np.uint8), step=step
        )
        state.save("agentview_depth_high.npy", depth, step=step)
        state.save("agentview_metadata_high.json", meta, step=step)

    # Far-clip rejection (> 10m).
    clipped = tools.back_project(
        row=0, col=0, step=step, camera="agentview", resolution="high", state=state
    )
    assert "error" in clipped.data and "invalid" in clipped.data["error"]

    # Single pixel mathematical equivalence.
    single = tools.back_project(
        row=3, col=6, step=step, camera="agentview", resolution="high", state=state
    )
    assert single.data["source_artifact"] == "agentview_depth_high.npy"
    assert single.data["depth_m"] == round(float(depth[3, 6]), 4)
    np.testing.assert_allclose(
        single.data["world_xyz"],
        [round(float(v), 4) for v in expected_world[3, 6]],
        atol=1e-6,
    )

    # Region bbox mode.
    region = tools.back_project(
        row_range=[2, 6],
        col_range=[3, 8],
        step=step,
        camera="agentview",
        resolution="high",
        state=state,
    )
    assert region.data["mode"] == "region"
    pts_ref = expected_world[2:6, 3:8].reshape(-1, 3)
    np.testing.assert_allclose(
        region.data["median_xyz"],
        [round(float(v), 4) for v in np.median(pts_ref, axis=0)],
        atol=1e-6,
    )

    # Mask projection mathematical equivalence through the public segment tool.
    mask = np.zeros((height, width), dtype=bool)
    mask[1:5, 2:6] = True
    primitives = tools.LiberoPrimitives(
        env=None,
        model=None,
        sam3_client=SimpleNamespace(
            segment=lambda *a, **kw: Sam3Result(found=True, mask=mask, score=0.9)
        ),
        check_cancelled=lambda: None,
    )
    segment = primitives.segment(
        prompt="target", camera="agentview", step=step, state=state
    )
    mask_pts = expected_world[mask]
    np.testing.assert_allclose(
        segment.data["world_xyz"],
        [round(float(v), 4) for v in np.median(mask_pts, axis=0)],
        atol=1e-6,
    )

    # GeometryObservation lazy depth-backed equivalence (< 1e-6).
    obs = LiberoGeometryObservations(state).get_observation(
        camera="agentview", step=step
    )
    assert obs.depth_m is not None
    np.testing.assert_allclose(
        obs.world_xyz[1:5, 2:6], expected_world[1:5, 2:6], atol=1e-6
    )
    assert not bool(obs.valid_mask[0, 0])


@pytest.mark.parametrize(
    "bad_meta",
    [
        {"height": 4, "width": 4, "extrinsic_cam2world": np.eye(4).tolist()},
        {
            "height": 4,
            "width": 4,
            "intrinsic_K": [[0.0, 0.0, 2.0], [0.0, 4.0, 2.0], [0.0, 0.0, 1.0]],
            "extrinsic_cam2world": np.eye(4).tolist(),
        },
        {
            "height": 0,
            "width": 4,
            "intrinsic_K": [[4.0, 0.0, 2.0], [0.0, 4.0, 2.0], [0.0, 0.0, 1.0]],
            "extrinsic_cam2world": np.eye(4).tolist(),
        },
        {
            "height": 4,
            "width": -4,
            "intrinsic_K": [[4.0, 0.0, 2.0], [0.0, 4.0, 2.0], [0.0, 0.0, 1.0]],
            "extrinsic_cam2world": np.eye(4).tolist(),
        },
        {
            "height": True,
            "width": 4,
            "intrinsic_K": [[4.0, 0.0, 2.0], [0.0, 4.0, 2.0], [0.0, 0.0, 1.0]],
            "extrinsic_cam2world": np.eye(4).tolist(),
        },
        {
            "height": 4,
            "width": 4,
            "intrinsic_K": [[4.0, 0.0, 2.0], [0.0, 4.0, 2.0], [0.0, 0.0, 1.0]],
        },
    ],
)
def test_back_project_rejects_malformed_calibration(tmp_path, bad_meta):
    state = EnvState(tmp_path)
    with state.record_step(state={}) as step:
        state.save("agentview_high.png", np.zeros((4, 4, 3), np.uint8), step=step)
        state.save("agentview_depth_high.npy", np.ones((4, 4), np.float32), step=step)
        state.save("agentview_metadata_high.json", bad_meta, step=step)

    result = tools.back_project(
        row=1, col=1, step=step, camera="agentview", resolution="high", state=state
    )
    assert "error" in result.data
    assert "artifact not found" not in result.data["error"]


def test_mask_to_world_reports_invalid_calibration():
    mask = np.zeros((4, 4), dtype=bool)
    mask[1, 1] = True
    depth = np.ones((4, 4), dtype=np.float32)
    meta = {
        "height": 4,
        "width": 4,
        "intrinsic_K": [[0.0, 0.0, 2.0], [0.0, 4.0, 2.0], [0.0, 0.0, 1.0]],
        "extrinsic_cam2world": np.eye(4).tolist(),
    }
    result = tools._mask_to_world(mask, depth, meta)
    assert result["world_xyz"] is None
    assert result["world_error"].startswith("invalid camera calibration")


def test_back_project_reports_missing_metadata_artifact(tmp_path):
    state = EnvState(tmp_path)
    with state.record_step(state={}) as step:
        state.save("agentview_high.png", np.zeros((4, 4, 3), np.uint8), step=step)
        state.save("agentview_depth_high.npy", np.ones((4, 4), np.float32), step=step)
        state.save(
            "agentview_metadata_high.json",
            {
                "height": 4,
                "width": 4,
                "intrinsic_K": np.eye(3).tolist(),
                "extrinsic_cam2world": np.eye(4).tolist(),
            },
            step=step,
        )
        state.artifact_path("agentview_metadata_high.json", step=step).unlink()

    result = tools.back_project(
        row=1, col=1, step=step, camera="agentview", resolution="high", state=state
    )
    assert "camera metadata unavailable" in result.data["error"]


def test_geometry_observation_rejects_depth_rgb_shape_mismatch(tmp_path):
    state = EnvState(tmp_path)
    with state.record_step(state={}) as step:
        state.save("agentview.png", np.zeros((4, 4, 3), np.uint8), step=step)
        state.save("agentview_depth.npy", np.ones((2, 2), np.float32), step=step)
        state.save(
            "agentview_metadata.json",
            {
                "height": 2,
                "width": 2,
                "intrinsic_K": np.eye(3).tolist(),
                "extrinsic_cam2world": np.eye(4).tolist(),
            },
            step=step,
        )

    with pytest.raises(ValueError, match="does not match"):
        LiberoGeometryObservations(state).get_observation(camera="agentview", step=0)
