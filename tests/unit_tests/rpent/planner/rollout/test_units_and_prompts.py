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

"""Unit tests for outer CentimetersToolkit, rollout prompts, and RolloutPlanner integration."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from rpent.planner.rollout import (
    CENTIMETERS,
    USER_PROMPT,
    Centimeters,
    CentimetersToolkit,
    PerceptionToolGuard,
    RolloutPlanner,
    reasoning_guidance,
    system_prompt,
    validate_relations,
)
from rpent.spatial.calibration import Coordinates
from rpent.spatial.orientation import rotvec_to_rotmat, rpy_to_rotmat
from rpent.tools.assembly import build_robot_toolkit
from rpent.tools.media import png_shape
from rpent.tools.robot import (
    ArmSpec,
    CalibratedFrame,
    RobotSnapshot,
)


@dataclass
class _SegResult:
    found: bool
    mask: np.ndarray | None = None
    score: float | None = 0.9
    reason: str | None = None
    box: list[float] | None = None


class _FakeSam3:
    def __init__(self) -> None:
        self.batch_calls: list[list[str]] = []

    def segment(
        self,
        image: bytes,
        *,
        text_prompt: str | None = None,
        point: list[int] | None = None,
        min_score: float = 0.2,
    ) -> _SegResult:
        del text_prompt, point, min_score
        h, w = png_shape(image) or (24, 32)
        mask = np.zeros((h, w), dtype=bool)
        mask[6:16, 8:22] = True
        return _SegResult(found=True, mask=mask, score=0.91)

    def segment_texts(
        self, image: bytes, prompts: list[str], *, min_score: float = 0.2
    ) -> list[_SegResult]:
        self.batch_calls.append(list(prompts))
        return [
            self.segment(image, text_prompt=p, min_score=min_score) for p in prompts
        ]


class _FakeAdapter:
    def __init__(self) -> None:
        self.spec = ArmSpec(
            arms=("default",),
            control_frame="base",
            dof_mode="6dof",
            max_steps_per_move=30,
            default_max_steps=20,
            position_tol_m=0.004,
            rotation_tol_rad=0.02,
        )
        self.cameras = ("overview", "wrist")
        self.pos = np.array([0.4, 0.0, 0.2], dtype=np.float64)
        self.rot = rpy_to_rotmat([np.pi, 0.0, 0.0])
        self.coordinates = Coordinates(
            origin=np.array([0.1, 0.0, 0.0]),
            rotation=np.eye(3),
            table_height_m=0.05,
        )
        self.success = False

    def _frame(self, camera: str, step: int) -> CalibratedFrame:
        rgb = np.full((24, 32, 3), 128, dtype=np.uint8)
        ys, xs = np.mgrid[0:24, 0:32]
        world = np.zeros((24, 32, 3), dtype=np.float64)
        world[..., 0] = 0.45 + xs * 0.003
        world[..., 1] = 0.02 + ys * 0.002
        world[..., 2] = 0.15 + (ys - 12) * 0.0005
        return CalibratedFrame(
            camera=camera,
            step=step,
            world_frame_id="sim_world",
            rgb=rgb,
            world_xyz=world,
        )

    def capture(self) -> RobotSnapshot:
        return RobotSnapshot(
            step=0,
            proprio={"task": "move to block"},
            frames={cam: self._frame(cam, 0) for cam in self.cameras},
            success=self.success,
            extras={"frame_version": self.coordinates.version},
        )

    def lazy_capture(self, camera: str, step: int) -> CalibratedFrame:
        return self._frame(camera, step)

    def get_eef_pose(
        self, arm: str = "default"
    ) -> tuple[np.ndarray, np.ndarray | None]:
        del arm
        return self.pos.copy(), self.rot.copy()

    def step_cartesian(
        self,
        delta_xyz: np.ndarray,
        *,
        arm: str = "default",
        gripper: float | None = None,
    ) -> None:
        self.step_pose(delta_xyz, np.zeros(3), arm=arm, gripper=gripper)

    def step_pose(
        self,
        delta_xyz: np.ndarray,
        delta_rotvec: np.ndarray,
        *,
        arm: str = "default",
        gripper: float | None = None,
    ) -> None:
        del arm, gripper
        self.pos = self.pos + np.clip(delta_xyz, -0.05, 0.05)
        self.rot = rotvec_to_rotmat(delta_rotvec) @ self.rot
        if self.pos[0] >= 0.44:
            self.success = True

    def set_gripper(
        self, value: float, *, arm: str = "default", steps: int = 10
    ) -> dict[str, Any]:
        del value, arm, steps
        return {"status": "reached", "opening_error": 0.0}

    def is_done(self) -> bool:
        return self.success

    def solved(self) -> bool:
        return self.success


def test_centimeters_payload_and_relations() -> None:
    units = Centimeters(extra_length_fields=("vx",))
    to_cm = units.payload(
        {
            "xyz": [0.3, -0.1, 0.25],
            "top_z_m": 0.12,
            "vx": 0.05,
            "units": {"position": "metres", "orientation": "radians"},
        },
        to_model=True,
    )
    assert to_cm["xyz"] == [30.0, -10.0, 25.0]
    assert to_cm["top_z_cm"] == 12.0
    assert to_cm["vx"] == 5.0
    assert to_cm["units"]["position"] == "centimetres"

    back_m = units.payload(to_cm, to_model=False)
    assert back_m["xyz"] == [0.3, -0.1, 0.25]
    assert back_m["top_z_m"] == 0.12
    assert back_m["vx"] == 0.05

    with pytest.raises(ValueError, match="row_min < row_max"):
        validate_relations({"box": [10, 0, 10, 5]})
    with pytest.raises(ValueError, match="low <= high"):
        validate_relations({"z_range_cm": [20.0, 10.0]})


def test_centimeters_toolkit_wraps_si_toolkit_and_tracks_frame_version() -> None:
    adapter = _FakeAdapter()
    sam3 = _FakeSam3()
    inner = build_robot_toolkit(
        source=adapter,
        arm=adapter,
        gripper=adapter,
        cameras=adapter.cameras,
        preset="compact_batch",
        in_memory=True,
        sam3_client=sam3,
        coordinates=lambda: adapter.coordinates,
        lazy_capture=adapter.lazy_capture,
        solved_fn=adapter.solved,
    )
    kit = CentimetersToolkit(
        inner,
        cameras=adapter.cameras,
        coordinates=lambda: adapter.coordinates,
    )
    try:
        # Published schemas contain zero metric keys or units text.
        schemas = {t.name: t.input_schema for t in kit.list_tools()}
        assert "z_range_cm" in schemas["back_project"]["properties"]
        assert "z_range_m" not in schemas["back_project"]["properties"]
        assert not re.search(r"\bmetres?\b", json.dumps(schemas), re.I)

        # Opening observation injects coordinates once with position_unit="cm".
        opening = kit.initial_observation()
        assert opening is not None
        assert opening.data["position_unit"] == "cm"
        assert opening.data["coordinates"]["table_height_above_base_cm"] == 5.0
        assert opening.data["coordinates"]["frame_version"] == 0

        # Subsequent call with unchanged frame_version omits coordinates.
        seg = kit.execute_tool("segment", {"prompt": "block"})
        assert "coordinates" not in seg.data
        assert "top_z_cm" in seg.data
        assert seg.data["world_xyz"][0] > 30.0  # Converted to centimetres.

        # Cross-field validation rejects inverted z_range_cm before touching inner toolkit.
        bad_z = kit.execute_tool(
            "back_project",
            {"mask_id": seg.data["mask_id"], "z_range_cm": [30.0, 10.0]},
        )
        assert "error" in bad_z.data

        # Advancing frame_version re-injects coordinates automatically.
        adapter.coordinates = Coordinates(
            origin=np.array([0.2, 0.0, 0.0]),
            rotation=np.eye(3),
            table_height_m=0.05,
        ).after(adapter.coordinates)
        bp = kit.execute_tool("back_project", {"mask_id": seg.data["mask_id"]})
        assert bp.data["position_unit"] == "cm"
        assert bp.data["coordinates"]["frame_version"] == 1
        assert bp.data["capture_frame_version"] == 0
        assert bp.data["frame_version"] == 1

        # Execute action in centimetres -> converted to metres for inner ArmDriver.
        # Move to x_base=22cm (world x=0.42 < 0.44): settles cleanly to "reached".
        move = kit.execute_tool(
            "execute_actions",
            {"actions": [{"action": "move_to", "xyz": [22.0, 0.0, 20.0]}]},
        )
        assert move.data["status"] == "completed"
        assert move.data["executed_count"] == 1
        assert move.data["results"][0]["status"] == "reached"
        assert kit.solved() is False

        # Move to x_base=25cm (world x=0.45 >= 0.44): triggers task completion.
        solve_move = kit.execute_tool(
            "execute_actions",
            {"actions": [{"action": "move_to", "xyz": [25.0, 0.0, 20.0]}]},
        )
        assert solve_move.data["executed_count"] == 1
        assert kit.solved() is True
    finally:
        kit.close()


def test_prompts_cm_and_si_modes() -> None:
    from rpent.prompt import rollout as prompt_rollout

    assert prompt_rollout.system_prompt is system_prompt
    cm_prompt = system_prompt(
        "Use a gentle grasp in metres.",
        {"max_parallel_read_calls": 3, "include_jaw_mm": True, "reasoning": False},
        units=CENTIMETERS,
    )
    assert "centimetres" in cm_prompt.lower()
    assert "size_xyz_cm" in cm_prompt
    assert "up to 3 calls" in cm_prompt
    assert reasoning_guidance(False) in cm_prompt

    si_prompt = system_prompt(
        "Use a gentle grasp in metres.",
        {"include_jaw_mm": True, "reasoning": True},
    )
    assert "metres" in si_prompt.lower()
    assert "size_xyz_m" in si_prompt
    assert si_prompt == system_prompt(
        "Use a gentle grasp in metres.",
        {"include_jaw_mm": True, "reasoning": True},
        units=None,
    )
    assert USER_PROMPT


def test_rollout_planner_drives_centimeters_toolkit_with_guard() -> None:
    adapter = _FakeAdapter()
    inner = build_robot_toolkit(
        source=adapter,
        arm=adapter,
        gripper=adapter,
        cameras=adapter.cameras,
        preset="compact_batch",
        in_memory=True,
        sam3_client=_FakeSam3(),
        coordinates=lambda: adapter.coordinates,
        lazy_capture=adapter.lazy_capture,
        solved_fn=adapter.solved,
    )
    kit = CentimetersToolkit(
        inner,
        cameras=adapter.cameras,
        coordinates=lambda: adapter.coordinates,
    )

    class _Delta:
        def __init__(self, tool_calls: list[Any] | None = None) -> None:
            self.content = None
            self.reasoning = None
            self.tool_calls = tool_calls

    class _TcFn:
        def __init__(self, name: str, arguments: str) -> None:
            self.name = name
            self.arguments = arguments

    class _Tc:
        def __init__(
            self, index: int, call_id: str, name: str, args: dict[str, Any]
        ) -> None:
            self.index = index
            self.id = call_id
            self.function = _TcFn(name, json.dumps(args))

    class _Choice:
        def __init__(self, delta: _Delta, finish_reason: str | None = None) -> None:
            self.delta = delta
            self.finish_reason = finish_reason

    class _Chunk:
        def __init__(self, choices: list[_Choice]) -> None:
            self.choices = choices
            self.usage = None

    turns = [
        # Turn 1: batched segment calls on opening frame (allowed by guard).
        [
            _Chunk(
                [
                    _Choice(
                        _Delta(
                            [
                                _Tc(
                                    0,
                                    "c1",
                                    "segment",
                                    {"prompt": "block", "camera": "overview"},
                                ),
                                _Tc(
                                    1,
                                    "c2",
                                    "segment",
                                    {"prompt": "table", "camera": "overview"},
                                ),
                            ]
                        )
                    )
                ]
            ),
            _Chunk([_Choice(_Delta(), finish_reason="tool_calls")]),
        ],
        # Turn 2: move in centimetres to solve the episode.
        [
            _Chunk(
                [
                    _Choice(
                        _Delta(
                            [
                                _Tc(
                                    0,
                                    "c3",
                                    "execute_actions",
                                    {
                                        "actions": [
                                            {
                                                "action": "move_to",
                                                "xyz": [35.0, 0.0, 20.0],
                                            }
                                        ]
                                    },
                                )
                            ]
                        )
                    )
                ]
            ),
            _Chunk([_Choice(_Delta(), finish_reason="tool_calls")]),
        ],
    ]
    idx = 0

    class _Stream:
        def __init__(self, chunks: list[_Chunk]) -> None:
            self._chunks = chunks

        async def __aenter__(self) -> _Stream:
            return self

        async def __aexit__(self, *args: object) -> bool:
            return False

        def __aiter__(self):
            return self._gen()

        async def _gen(self):
            for ch in self._chunks:
                yield ch

    class _Completions:
        async def create(self, **kwargs: Any) -> _Stream:
            nonlocal idx
            del kwargs
            stream = _Stream(turns[idx])
            idx += 1
            return stream

    class _Client:
        def __init__(self) -> None:
            self.chat = type("Chat", (), {"completions": _Completions()})()

        def with_options(self, **_kwargs: Any) -> _Client:
            return self

    planner = RolloutPlanner(
        model="fake-vlm",
        client=_Client(),
        max_parallel_read_calls=4,
        tool_guard_factory=PerceptionToolGuard,
    )
    try:
        result = planner.solve(
            toolkit=kit,  # type: ignore[arg-type]
            system_prompt=system_prompt(
                "Move to the block.",
                {"max_parallel_read_calls": 4},
                units=CENTIMETERS,
            ),
            user_message=USER_PROMPT,
            max_turns=5,
        )
        assert result.error is None
        assert result.stop_reason == "success"
        assert kit.solved() is True
        assert result.stats is not None
        assert result.stats["tool_calls"] == 3
        assert result.stats["parallel_read_turns"] == 1
        assert result.stats["parallel_read_calls_total"] == 2
    finally:
        kit.close()


def test_centimeters_toolkit_rejects_non_surface_presets_and_preserves_max_actions() -> (
    None
):
    adapter = _FakeAdapter()
    for bad_preset in ("primitive", "batch_primitive", "hybrid"):
        inner = build_robot_toolkit(
            source=adapter,
            arm=adapter,
            gripper=adapter,
            cameras=adapter.cameras,
            preset=bad_preset,  # type: ignore[arg-type]
            in_memory=True,
        )
        with pytest.raises(ValueError, match="compact_batch"):
            CentimetersToolkit(inner, cameras=adapter.cameras)
        inner.close()

    inner_k2 = build_robot_toolkit(
        source=adapter,
        arm=adapter,
        gripper=adapter,
        cameras=adapter.cameras,
        preset="compact_batch",
        in_memory=True,
        max_actions_per_call=2,
    )
    cm_default = CentimetersToolkit(inner_k2, cameras=adapter.cameras)
    exec_tool = cm_default.get_tool("execute_actions")
    assert exec_tool is not None
    assert exec_tool.input_schema["properties"]["actions"]["maxItems"] == 2
    assert "1..2" in exec_tool.description
    with pytest.raises(ValueError, match="exceeds wrapped execute_actions maxItems"):
        CentimetersToolkit(inner_k2, cameras=adapter.cameras, max_actions_per_call=4)
    cm_tight = CentimetersToolkit(
        inner_k2, cameras=adapter.cameras, max_actions_per_call=1
    )
    tight_tool = cm_tight.get_tool("execute_actions")
    assert tight_tool is not None
    assert tight_tool.input_schema["properties"]["actions"]["maxItems"] == 1
    assert "1..1" in tight_tool.description
    inner_k2.close()


def test_si_metre_rollout_emits_coordinates_at_opening_and_frame_change() -> None:
    adapter = _FakeAdapter()
    inner = build_robot_toolkit(
        source=adapter,
        arm=adapter,
        gripper=adapter,
        cameras=adapter.cameras,
        preset="compact_batch",
        in_memory=True,
        coordinates=lambda: adapter.coordinates,
    )
    opening = inner.initial_observation()
    assert opening is not None
    assert opening.data["position_unit"] == "m"
    assert opening.data["coordinates"]["frame_version"] == 0
    assert opening.data["coordinates"]["units"]["position"] == "metres"

    first_move = inner.execute_tool(
        "execute_actions",
        {"actions": [{"action": "move_to", "xyz": [0.42, 0.0, 0.2]}]},
    )
    assert "coordinates" not in first_move.data

    # Simulate a mobile-base move advancing frame_version to 1.
    adapter.coordinates = Coordinates(
        origin=np.array([0.2, 0.0, 0.0]),
        rotation=np.eye(3),
        table_height_m=0.8,
        version=1,
    )
    second_move = inner.execute_tool(
        "execute_actions",
        {"actions": [{"action": "move_to", "xyz": [0.42, 0.0, 0.2]}]},
    )
    assert second_move.data["position_unit"] == "m"
    assert second_move.data["coordinates"]["frame_version"] == 1
    inner.close()

    # Standard primitive preset also emits updated coordinates on post-action capture().
    prim_adapter = _FakeAdapter()
    prim = build_robot_toolkit(
        source=prim_adapter,
        arm=prim_adapter,
        gripper=prim_adapter,
        cameras=prim_adapter.cameras,
        preset="primitive",
        in_memory=True,
        coordinates=lambda: prim_adapter.coordinates,
    )
    prim_open = prim.initial_observation()
    assert prim_open is not None
    assert prim_open.data["coordinates"]["frame_version"] == 0
    prim_move1 = prim.execute_tool("move_to", {"target_xyz": [0.32, 0.0, 0.2]})
    assert "coordinates" not in prim_move1.data
    prim_adapter.coordinates = Coordinates(
        origin=np.array([0.2, 0.0, 0.0]),
        rotation=np.eye(3),
        table_height_m=0.8,
        version=1,
    )
    prim_move2 = prim.execute_tool("move_to", {"target_xyz": [0.22, 0.0, 0.2]})
    assert prim_move2.data["position_unit"] == "m"
    assert prim_move2.data["coordinates"]["frame_version"] == 1
    prim.close()
