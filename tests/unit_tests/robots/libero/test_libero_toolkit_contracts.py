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
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from components.models.sam3.client import Sam3Result
from robots.libero import robot_spec, toolkit
from robots.libero.observations import LiberoGeometryObservations
from rpent.dashboard.events import NullDashboardEventSink
from rpent.memory import MemoryManager
from rpent.robots import RunConfig
from rpent.robots.runtime import select_runtime_components
from rpent.session import EnvState
from rpent.tools import Toolkit, ToolResult
from rpent.tools.common import CommonTools
from rpent.utils import templates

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
    "view_camera_meta",
    "segment",
    "back_project",
}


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
    assert _tool_names(tk) == (EVALUATION_TOOLS | ({"geometry"} if enabled else set()))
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
        points = np.ones((4, 4, 3))
        points[3, 1] = [0.25, 0.5, 0.75]
        tk.state.save("agentview_world_high.npz", points, step=step)
        tk.state.save(
            "agentview_metadata.json",
            {
                "height": 4,
                "width": 4,
                "intrinsic_K": np.eye(3).tolist(),
                "extrinsic_cam2world": np.eye(4).tolist(),
            },
            step=step,
        )
    expected_view = toolkit.libero_tools.view_env_state(step, state=tk.state)
    assert tk.execute_tool("view_env_state", {"step": step}) == expected_view
    after_action = tk.get_env_state(
        command={"action": "release"}, result={}, elapsed_s=0.5
    )
    assert after_action == ToolResult(
        data={**expected_view.data, "agent_elapsed_s": 0.5}, images=expected_view.images
    )

    selected = tk.execute_tool(
        "back_project",
        {
            "camera": "agentview",
            "step": step,
            "selection": {"image_shape": [2, 2], "points_rc": [[1, 0]]},
        },
    )
    assert selected.data["samples_xyz"] == [[0.25, 0.5, 0.75]]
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
            xyz = np.ones((8, 8, 3))
            state.save("wrist_world_high.npz", xyz, step=step)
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
        assert "read_text_ocr" not in prompt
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
        assert "read_text_ocr" not in schemas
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
    assert _readonly_names(evaluation) == COMMON_TOOLS | {
        "view_env_state",
        "view_camera_meta",
        "back_project",
        "segment",
    }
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
        state.save("agentview_world.npz", np.ones((4, 4, 3)))
    calls = 4
    inference_barrier = threading.Barrier(calls, timeout=5)
    projection_barrier = threading.Barrier(calls, timeout=5)
    project = toolkit.libero_tools._mask_to_world

    def project_together(mask, world_map):
        projection_barrier.wait()
        return project(mask, world_map)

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


@pytest.mark.parametrize("language", [None, "deu"])
def test_ocr_opt_in_without_rgbd_and_same_step_frames(
    tmp_path, monkeypatch, fake_single_arm_primitives, language
):
    from components.tools.ocr.read_text_ocr import OCRWord
    from components.tools.ocr.tesseract import TesseractOCR
    from robots.libero.ocr_observations import LiberoOCRFrames

    calls = []
    frame_lookups = []

    def discover(cls, selected_language):
        assert selected_language == (language or "eng")
        calls.append("probe")
        return cls("/mock/tesseract", selected_language)

    def recognize(self, png, layout):
        import io

        from PIL import Image

        with Image.open(io.BytesIO(png)) as image:
            calls.append((layout, image.size, image.getpixel((0, 0))))
        return iter([OCRWord("TEMP", 0.95, (1, 1, 4, 4), ("1",))])

    frame_loader = LiberoOCRFrames.get_frame

    def load_frame(self, camera, step):
        frame_lookups.append((camera, step))
        return frame_loader(self, camera, step)

    monkeypatch.setattr(TesseractOCR, "discover", classmethod(discover))
    monkeypatch.setattr(TesseractOCR, "recognize", recognize)
    monkeypatch.setattr(LiberoOCRFrames, "get_frame", load_frame)
    monkeypatch.setattr(
        toolkit.libero_tools,
        "LiberoPrimitives",
        fake_single_arm_primitives.for_robot(toolkit.libero_tools.LiberoPrimitives),
    )

    monkeypatch.setattr(toolkit.libero_tools, "dump_state", lambda *a, **kw: _record())

    monkeypatch.setattr(templates, "get_output_dir", lambda: tmp_path)

    parser = argparse.ArgumentParser()
    spec = robot_spec.get_robot_spec()
    parser.add_argument("--output-dir")
    parser.add_argument("--memory-profile")
    parser.add_argument("--memory-dir")
    spec.add_cli_args(parser, False)
    args = parser.parse_args(
        [
            "--suite",
            "libero_spatial_task",
            "--task",
            "0",
            "--ocr",
            *(["--ocr-language", language] if language is not None else []),
            "--output-dir",
            str(tmp_path / "run"),
        ]
    )
    assert args.ocr_language == language
    config = spec.parse_config(args)
    assert config.prompt_vars["ocr"] is True
    assert "ocr_executable" not in config.prompt_vars
    assert "ocr_language" not in config.prompt_vars
    assert not config.prompt_vars["generic_tools"]
    for settings in (
        {"mode": "eval"},
        {"memory_profile": "local"},
        {"mode": "explore"},
        {"policy_kind": "wam"},
    ):
        prompt = spec.prompts.render(
            "system",
            variables={**config.prompt_vars, "output_dir": str(tmp_path), **settings},
        )
        assert "read_text_ocr" in prompt
        assert "/mock/tesseract" not in prompt

    tk = robot_spec.get_toolkit(
        config=config,
        runtime_kwargs={"env": object()},
        dashboard_events=NullDashboardEventSink(),
        state_output_dir=tmp_path / "state",
    )
    assert "read_text_ocr" in _readonly_names(tk)
    assert calls == ["probe"]

    with tk.state.record_step(state={}) as step:
        tk.state.save("agentview_high.png", np.full((8, 8, 3), 4, np.uint8), step=step)
        tk.state.save("agentview.png", np.full((4, 4, 3), 7, np.uint8), step=step)
    with tk.state.record_step(state={}) as latest:
        tk.state.save(
            "agentview_policy.png", np.full((8, 8, 3), 9, np.uint8), step=latest
        )

    args = {
        "camera": "agentview",
        "step": step,
        "layout": "line",
        "upscale": 2,
        "min_confidence": 0.75,
        "region": {"image_shape": [4, 4], "box_rc": [1, 1, 3, 3]},
    }
    result = tk.execute_tool("read_text_ocr", args)
    assert result.data["image_shape"] == [8, 8]
    assert result.data["words"] == [
        {"text": "TEMP", "confidence": 0.95, "box_rc": [2, 2, 4, 4]}
    ]
    assert calls[-1] == ("line", (8, 8), (4, 4, 4))

    invalid = {**args, "region": {"image_shape": [4, 4], "box_rc": [1, 1, 5, 3]}}
    assert tk.execute_tool("read_text_ocr", invalid).is_error
    assert len(frame_lookups) == 1

    # The policy image is not the camera view, and latest must not read step 0.
    error = tk.execute_tool("read_text_ocr", {"camera": "agentview", "step": -1})
    assert error.is_error and "No recorded RGB frame" in error.data["error"]

    tk.state.artifact_path("agentview_high.png", step=step).unlink()
    fallback = tk.execute_tool("read_text_ocr", args)
    assert fallback.data["image_shape"] == [4, 4]
    assert calls[-1] == ("line", (4, 4), (7, 7, 7))


@pytest.mark.parametrize("bad_high", ["truncated", "grayscale"])
def test_ocr_frame_fallback_stays_on_requested_camera_and_step(tmp_path, bad_high):
    from robots.libero.ocr_observations import LiberoOCRFrames

    state = EnvState(tmp_path)
    with state.record_step(state={}) as step:
        state.save("agentview_high.png", np.zeros((16, 16, 3), np.uint8), step=step)
        state.save("agentview.png", np.full((8, 8, 3), 42, np.uint8), step=step)
        state.save("wrist.png", np.full((16, 16, 3), 99, np.uint8), step=step)
    with state.record_step(state={}) as later:
        state.save("agentview.png", np.full((16, 16, 3), 99, np.uint8), step=later)

    high_path = state.artifact_path("agentview_high.png", step=step)
    if bad_high == "truncated":
        high_path.write_bytes(high_path.read_bytes()[:45])
    else:
        state.save("agentview_high.png", np.zeros((16, 16), np.uint8), step=step)

    frames = LiberoOCRFrames(state)
    view = frames.get_frame("agentview", step)
    assert (view.camera, view.step, view.artifact) == (
        "agentview",
        step,
        "agentview.png",
    )
    assert view.rgb.shape == (8, 8, 3)
    assert np.all(view.rgb == 42)

    state.artifact_path("agentview.png", step=step).unlink()
    with pytest.raises(
        LookupError, match=r"agentview_high\.png.*agentview\.png: missing"
    ):
        frames.get_frame("agentview", step)


def test_cancelled_ocr_does_not_return_recognized_text(
    tmp_path, monkeypatch, fake_single_arm_primitives
):
    from components.tools.ocr.read_text_ocr import OCRWord
    from rpent.tools.toolkit import current_tool_operation

    started = threading.Event()

    def recognize(_png, _layout):
        operation = current_tool_operation()
        assert operation is not None
        started.set()
        assert operation.cancel_event.wait(timeout=5)
        yield OCRWord("STALE", 0.95, (1, 1, 4, 4), ("1",))

    monkeypatch.setattr(
        toolkit.libero_tools,
        "LiberoPrimitives",
        fake_single_arm_primitives.for_robot(toolkit.libero_tools.LiberoPrimitives),
    )
    monkeypatch.setattr(toolkit.libero_tools, "dump_state", lambda *a, **kw: _record())
    tk = toolkit.LiberoToolkit(
        runtime_kwargs={"env": object()},
        dashboard_events=NullDashboardEventSink(),
        memory=None,
        state_output_dir=tmp_path,
        ocr_recognize=recognize,
    )
    with tk.state.record_step(state={}) as step:
        tk.state.save("agentview.png", np.zeros((8, 8, 3), np.uint8), step=step)

    with ThreadPoolExecutor(max_workers=1) as pool:
        call = pool.submit(tk.execute_tool, "read_text_ocr", {"camera": "agentview"})
        assert started.wait(timeout=5)
        tk.cancel_active_and_wait()
        result = call.result(timeout=5)

    assert result.is_error
    assert result.data["code"] == "tool_cancelled"
    assert result.data["interrupted"] is True
    assert "text" not in result.data


def test_ocr_bound_crop_uses_exact_artifact_without_fallback(tmp_path):
    from components.tools.ocr.read_text_ocr import read_text_ocr
    from robots.libero.ocr_observations import LiberoOCRFrames

    state = EnvState(tmp_path)
    with state.record_step(state={}) as step:
        state.save("agentview_high.png", np.zeros((16, 16, 3), np.uint8), step=step)
        state.save("agentview.png", np.full((8, 8, 3), 42, np.uint8), step=step)
    frames = LiberoOCRFrames(state)
    region = {
        "image_shape": [8, 8],
        "box_rc": [2, 2, 6, 6],
        "source_crop": {
            "camera": "agentview",
            "step": step,
            "artifact": "agentview.png",
            "image_shape": [8, 8],
            "box_rc": [0, 0, 8, 8],
        },
    }
    result = read_text_ocr(
        "agentview",
        step=step,
        region=region,
        get_frame=frames.get_frame,
        get_source_frame=frames.get_frame,
        recognize=lambda *_: [],
    ).data
    assert result["status"] == "no_text"
    assert result["frame_artifact"] == "agentview.png"
    assert result["source_box_rc"] == [2, 2, 6, 6]

    state.artifact_path("agentview.png", step=step).unlink()
    result = read_text_ocr(
        "agentview",
        step=step,
        region=region,
        get_frame=frames.get_frame,
        get_source_frame=frames.get_frame,
        recognize=lambda *_: pytest.fail("must not process a different artifact"),
    ).data
    assert result["status"] == "error"
    assert "agentview.png: missing" in result["error"]
