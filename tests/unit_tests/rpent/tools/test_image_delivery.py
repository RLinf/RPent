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

"""Contracts for Toolkit post-action image delivery policy and primary-view selection."""

from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image

from rpent.cli import main as cli_main
from rpent.code_policy.toolkit import CodePolicyTools
from rpent.dashboard.events import NullDashboardEventSink
from rpent.planner.stateless.observation import collect_observation
from rpent.planner.stateless.policy_tools import StatelessCodePolicyTools
from rpent.robots import RunConfig
from rpent.robots import base as robots_base
from rpent.session import EnvState
from rpent.tools import Toolkit, ToolResult, tool
from rpent.tools.observation import (
    CameraMetadata,
    deliver_images,
    reconcile_delivered_image_data,
    recorded_image,
    validate_image_delivery,
)


def _rgb_array(rgb: tuple[int, int, int], size: tuple[int, int] = (4, 6)) -> np.ndarray:
    arr = np.zeros((*size, 3), dtype=np.uint8)
    arr[...] = rgb
    return arr


def _png_bytes(rgb: tuple[int, int, int], size: tuple[int, int] = (4, 6)) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(_rgb_array(rgb, size)).save(buf, format="PNG")
    return buf.getvalue()


class _MultiCameraToolkit(Toolkit):
    def __init__(
        self,
        tmp_path: Path,
        *,
        image_delivery: Any = "all",
    ) -> None:
        super().__init__(
            dashboard_events=NullDashboardEventSink(),
            state=EnvState(tmp_path),
            memory=None,
            include_common_tools=False,
            image_delivery=image_delivery,
        )
        self.add_tools((self.move, self.move_with_overlay, self.view_env_state))
        self.closed = False
        self._record_step(command={"action": "init"}, result={})

    def _record_step(self, *, command: dict[str, Any], result: dict[str, Any]) -> None:
        with self._state.record_step(
            state={"ok": True}, command=command, result=result
        ):
            self._state.save("policy.png", _rgb_array((255, 0, 0)))
            self._state.save("agentview.png", _rgb_array((0, 255, 0)))
            self._state.save("wrist.png", _rgb_array((0, 0, 255)))

    def _view(self) -> ToolResult:
        record = self._state.latest_record()
        assert record is not None
        return ToolResult.from_images(
            data={
                "step": record.step_idx,
                "images": [
                    {"role": "policy", "camera": "agentview", "artifact": "policy.png"},
                    {
                        "role": "calibration_frame",
                        "camera": "agentview",
                        "artifact": "agentview.png",
                    },
                    {
                        "role": "calibration_frame",
                        "camera": "wrist",
                        "artifact": "wrist.png",
                    },
                ],
                "image_block_order": ["policy", "agentview", "wrist"],
                "artifact_images": ["policy", "agentview", "wrist"],
            },
            images=(
                recorded_image(
                    self._state.load_bytes("policy.png", step=record.step_idx),
                    record,
                    "agentview",
                    "policy.png",
                    role="policy",
                ),
                recorded_image(
                    self._state.load_bytes("agentview.png", step=record.step_idx),
                    record,
                    "agentview",
                    "agentview.png",
                    role="calibration_frame",
                    is_primary=True,
                ),
                recorded_image(
                    self._state.load_bytes("wrist.png", step=record.step_idx),
                    record,
                    "wrist",
                    "wrist.png",
                    role="calibration_frame",
                ),
            ),
            recorded_step=record.step_idx,
        )

    def get_env_state(
        self, *, command: dict[str, Any], result: dict[str, Any], elapsed_s: float
    ) -> ToolResult:
        del elapsed_s
        self._record_step(command=command, result=result)
        return self._view()

    @tool
    def move(self) -> ToolResult:
        """Advance state without returning tool-native images."""
        return ToolResult(data={"moved": True})

    @tool
    def move_with_overlay(self) -> ToolResult:
        """Advance state and attach a tool-native image."""
        raw = _png_bytes((10, 20, 30))
        return ToolResult.from_images(
            data={"moved": True},
            images=(
                (raw, CameraMetadata("overlay", None, (4, 6), role="tool_output")),
            ),
        )

    @tool(readonly=True)
    def view_env_state(self) -> ToolResult:
        """Read all recorded views explicitly."""
        return self._view()

    def close(self) -> None:
        self.closed = True
        super().close()


def test_deliver_images_policies_primary_selection_and_validation() -> None:
    p0 = (_png_bytes((1, 0, 0)), CameraMetadata("cam0", 0, (4, 6), artifact="a.png"))
    p1 = (
        _png_bytes((0, 1, 0)),
        CameraMetadata("cam1", 0, (4, 6), artifact="b.png", is_primary=True),
    )
    p2 = (_png_bytes((0, 0, 1)), CameraMetadata("cam2", 0, (4, 6), artifact="c.png"))

    assert deliver_images([p0, p1, p2], "all") == [p0, p1, p2]
    assert deliver_images([p0, p1, p2], "primary") == [p1]
    # Without an explicit is_primary marker, "primary" falls back to the first view.
    assert deliver_images([p0, p2], "primary") == [p0]
    assert deliver_images([], "primary") == []
    assert deliver_images([p0, p1, p2], "none") == []

    with pytest.raises(ValueError, match="image_delivery must be one of"):
        validate_image_delivery("invalid")
    with pytest.raises(ValueError, match="image_delivery must be one of"):
        deliver_images([p0], "invalid")  # type: ignore[arg-type]


def test_toolkit_image_delivery_filters_post_action_but_keeps_explicit_view(
    tmp_path: Path,
) -> None:
    kit = _MultiCameraToolkit(tmp_path)
    try:
        assert kit.image_delivery == "all"
        res_all = kit.execute_tool("move", {})
        assert [m.artifact for m in res_all.image_metadata] == [
            "policy.png",
            "agentview.png",
            "wrist.png",
        ]

        kit.set_image_delivery("primary")
        assert kit.image_delivery == "primary"
        res_primary = kit.execute_tool("move", {})
        assert [m.artifact for m in res_primary.image_metadata] == ["agentview.png"]
        assert [entry["artifact"] for entry in res_primary.data["images"]] == [
            "agentview.png"
        ]
        assert res_primary.data["image_block_order"] == ["agentview"]
        assert res_primary.data["artifact_images"] == ["policy", "agentview", "wrist"]
        assert res_primary.recorded_step == res_primary.data["step"]

        # Explicit readonly view_env_state always returns every camera view.
        explicit = kit.execute_tool("view_env_state", {})
        assert [m.artifact for m in explicit.image_metadata] == [
            "policy.png",
            "agentview.png",
            "wrist.png",
        ]
        assert explicit.data["image_block_order"] == ["policy", "agentview", "wrist"]

        kit.set_image_delivery("none")
        res_none = kit.execute_tool("move", {})
        assert res_none.images == []
        assert res_none.image_metadata == ()
        assert res_none.data["images"] == []
        assert res_none.data["image_block_order"] == []
        assert res_none.data["artifact_images"] == ["policy", "agentview", "wrist"]

        # Tool-native images are preserved even when post-action observation images are suppressed.
        res_tool_img = kit.execute_tool("move_with_overlay", {})
        assert [m.camera for m in res_tool_img.image_metadata] == ["overlay"]

        # Stateless read_observation honors the same policy and reconciles metadata.
        _, obs_none = kit.read_observation() or ("", ToolResult(data={}))
        assert obs_none.images == []
        assert obs_none.data["images"] == []
        assert obs_none.data["image_block_order"] == []

        kit.set_image_delivery("primary")
        _, obs_primary = kit.read_observation() or ("", ToolResult(data={}))
        assert [m.artifact for m in obs_primary.image_metadata] == ["agentview.png"]
        assert obs_primary.data["image_block_order"] == ["agentview"]

        with pytest.raises(ValueError, match="image_delivery"):
            kit.set_image_delivery("bogus")  # type: ignore[arg-type]
    finally:
        kit.close()


def test_get_toolkit_applies_run_config_image_delivery_and_closes_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    created: list[_MultiCameraToolkit] = []

    def fake_get_toolkit(**kwargs: Any) -> _MultiCameraToolkit:
        del kwargs
        tk = _MultiCameraToolkit(tmp_path)
        created.append(tk)
        return tk

    monkeypatch.setattr(
        robots_base,
        "_resolve_robot",
        lambda name: SimpleNamespace(get_toolkit=fake_get_toolkit),
    )
    cfg = RunConfig(
        recipe_tag="t",
        output_dir=tmp_path,
        prompt_vars={},
        task_desc={},
        image_delivery="primary",
    )
    tk = robots_base.get_toolkit("demo", config=cfg)
    try:
        assert tk.image_delivery == "primary"
    finally:
        tk.close()

    bad_cfg = RunConfig(
        recipe_tag="t",
        output_dir=tmp_path,
        prompt_vars={},
        task_desc={},
        image_delivery="bad",  # type: ignore[arg-type]
    )
    with pytest.raises(ValueError, match="image_delivery"):
        robots_base.get_toolkit("demo", config=bad_cfg)
    assert created[-1].closed is True


def test_cli_with_image_delivery_helper_and_robot_primary_views(tmp_path: Path) -> None:
    from robots.libero.tools import view_env_state as libero_view
    from robots.robocasa.tools import view_env_state as robocasa_view

    base_cfg = RunConfig(
        recipe_tag="t", output_dir=tmp_path, prompt_vars={}, task_desc={}
    )
    assert cli_main._with_image_delivery(base_cfg, None) is base_cfg
    updated = cli_main._with_image_delivery(base_cfg, "none")
    assert updated.image_delivery == "none"

    libero_state = EnvState(tmp_path / "libero")
    with libero_state.record_step(state={"eef": [0, 0, 0]}):
        libero_state.save("agentview_policy.png", _rgb_array((255, 0, 0)))
        libero_state.save("agentview_high.png", _rgb_array((0, 255, 0)))
        libero_state.save("wrist_high.png", _rgb_array((0, 0, 255)))
    libero_res = libero_view(state=libero_state)
    assert [m.is_primary for m in libero_res.image_metadata] == [False, True, False]
    libero_primary = deliver_images(libero_res.iter_images(), "primary")
    assert [m.artifact for _, m in libero_primary] == ["agentview_high.png"]

    robocasa_state = EnvState(tmp_path / "robocasa")
    with robocasa_state.record_step(state={"eef": [0, 0, 0]}):
        robocasa_state.save("navview.png", _rgb_array((255, 0, 0)))
        robocasa_state.save("agentview_high.png", _rgb_array((0, 255, 0)))
        robocasa_state.save("wrist_high.png", _rgb_array((0, 0, 255)))
    robocasa_res = robocasa_view(state=robocasa_state)
    assert [m.is_primary for m in robocasa_res.image_metadata] == [True, False, False]
    robocasa_primary = deliver_images(robocasa_res.iter_images(), "primary")
    assert [m.artifact for _, m in robocasa_primary] == ["agentview_high.png"]
    reconciled_robocasa = reconcile_delivered_image_data(
        robocasa_res.data, list(robocasa_res.iter_images()), robocasa_primary
    )
    assert [entry["artifact"] for entry in reconciled_robocasa["images"]] == [
        "agentview_high.png"
    ]


def test_code_policy_and_stateless_collect_observation_delegate_image_delivery(
    tmp_path: Path,
) -> None:
    kit = _MultiCameraToolkit(tmp_path, image_delivery="primary")
    code_tools = CodePolicyTools(kit, output_dir=tmp_path / "code")
    stateless_tools = StatelessCodePolicyTools(kit, output_dir=tmp_path / "stateless")
    try:
        assert code_tools.image_delivery == "primary"
        assert stateless_tools.image_delivery == "primary"

        snap_primary = collect_observation(stateless_tools)
        assert [img.label for img in snap_primary.images] == [
            "Current camera: agentview agentview.png calibration_frame step=0 image_shape=[4, 6]"
        ]

        # Updating through the wrapper updates the underlying toolkit and vice versa.
        stateless_tools.set_image_delivery("none")
        assert kit.image_delivery == "none"
        assert code_tools.image_delivery == "none"
        assert collect_observation(stateless_tools).images == ()

        kit.set_image_delivery("all")
        assert stateless_tools.image_delivery == "all"
        snap_all = collect_observation(stateless_tools)
        assert len(snap_all.images) == 3

        # --no-images takes precedence over image_delivery="all".
        assert collect_observation(stateless_tools, no_images=True).images == ()
    finally:
        stateless_tools.close()
        code_tools.close()
        kit.close()
