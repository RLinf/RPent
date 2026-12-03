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

"""RGB-only capture boundaries, uncertainty, and saved-frame tool contracts."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from robots.robodojo.rgb_geometry import estimate_rgb_xyz
from robots.robodojo.toolkit import RoboDojoToolkit
from robots.robodojo.tools import dump_state
from rpent.dashboard.events import NullDashboardEventSink
from rpent.memory import MemoryManager
from rpent.session import EnvState


def observation():
    t = np.diag([1.0, -1.0, -1.0, 1.0])
    t[2, 3] = 1.2
    return {
        "instruction": "Observe blocks",
        "state": {},
        "vision": {
            "cam_" + v: {
                "color": np.zeros((64, 64, 3), np.uint8),
                "intrinsic_matrix": [[100, 0, 32], [0, 100, 32], [0, 0, 1]],
                "extrinsic_matrix": t.tolist(),
            }
            for v in ("head", "left_wrist", "right_wrist")
        },
    }


def environment(obs):
    return SimpleNamespace(
        get_obs=lambda: deepcopy(obs),
        get_status=lambda: {"step": 0, "step_limit": 400},
        accept_observation_step=lambda a, b: None,
        pause_execution=lambda: None,
        resume_execution=lambda: None,
        get_task_language=lambda: obs["instruction"],
    )


def test_rgb_only_capture_and_tool_registration(tmp_path, monkeypatch):
    from rpent.utils import logging

    monkeypatch.setattr(logging, "_output_dir", tmp_path)
    kit = RoboDojoToolkit(
        primitives_kwargs={"env": environment(observation())},
        dashboard_events=NullDashboardEventSink(),
        memory=MemoryManager(tmp_path / "memory"),
        state_output_dir=tmp_path / "states",
        rgb_only=True,
    )
    try:
        assert "estimate_rgb_xyz" in kit._tools

        def fail(*args, **kwargs):
            raise TimeoutError("SAM3 unavailable")

        kit._primitives.sam3_client = SimpleNamespace(segment=fail)
        failed = kit.execute_tool("segment", {"text_prompt": "block"})
        assert "estimate_rgb_xyz" in failed.data["fallback"]
        assert "back_project" not in failed.data["fallback"]
        assert {"sample_world_xyz", "back_project"} <= kit._tools.keys()
        assert "query_world_map" not in kit._tools
        projected = kit.execute_tool("back_project", {"row": 32, "col": 32})
        assert projected.is_error and projected.data["world_xyz"] is None
        assert "depth_m" not in projected.data
        sampled = kit.execute_tool(
            "sample_world_xyz",
            {"view": "head", "pixels": [[32, 32]], "neighborhood": 0},
        )
        assert sampled.is_error and sampled.data["samples"][0]["xyz"] is None
        record = kit.state.get()
        assert "head_camera_meta.json" in record.artifacts
        assert not any("depth" in x or "world_xyz" in x for x in record.artifacts)
    finally:
        kit.close()


def test_depth_leak_rejected(tmp_path):
    obs = observation()
    obs["vision"]["cam_head"]["depth"] = np.ones((64, 64))
    with pytest.raises(ValueError, match="disable depth at the source"):
        dump_state(
            SimpleNamespace(env=environment(obs)), EnvState(tmp_path), rgb_only=True
        )


def test_uncertain_has_no_coordinates_and_query_reads_only_saved_rgb(
    tmp_path, monkeypatch
):
    from robots.robodojo._vendor import agp_zmatch

    state = EnvState(tmp_path)
    p = SimpleNamespace(env=environment(observation()))
    dump_state(p, state, rgb_only=True)
    dump_state(p, state, rgb_only=True)
    original = state.load
    reads = []

    def load(name, **kw):
        assert "depth" not in name and "world_xyz" not in name
        assert kw["step"] == 0
        reads.append(name)
        return original(name, **kw)

    monkeypatch.setattr(state, "load", load)
    monkeypatch.setattr(
        agp_zmatch, "match_height", lambda *a: {"status": "uncertain", "h": 0.04}
    )
    before = state.latest_step
    result = estimate_rgb_xyz(state, view="head", pixels=[[32, 32]], step=0)
    assert not result.is_error
    assert result.data["points"][0]["world_xyz"] is None
    assert result.data["points"][0]["status"] == "uncertain"
    assert result.data["step_idx"] == 0 and state.latest_step == before
    assert len(result.images) == 3 and len(reads) == 6


def test_no_single_view_fallback(tmp_path):
    obs = observation()
    obs["vision"] = {"cam_head": obs["vision"]["cam_head"]}
    state = EnvState(tmp_path)
    dump_state(SimpleNamespace(env=environment(obs)), state, rgb_only=True)
    r = estimate_rgb_xyz(state, view="head", pixels=[[32, 32]])
    assert r.data["points"][0]["world_xyz"] is None
    assert r.data["points"][0]["reason"] == "no_consistent_match"


def test_disagreeing_views_reject_candidate(tmp_path, monkeypatch):
    from robots.robodojo._vendor import agp_zmatch

    state = EnvState(tmp_path)
    dump_state(SimpleNamespace(env=environment(observation())), state, rgb_only=True)
    heights = iter([0.02, 0.06])
    monkeypatch.setattr(
        agp_zmatch, "match_height", lambda *a: {"status": "match", "h": next(heights)}
    )
    r = estimate_rgb_xyz(state, view="head", pixels=[[32, 32]])
    assert r.data["points"][0]["reason"] == "partner_views_disagree"
    assert r.data["points"][0]["world_xyz"] is None


def test_invalid_pixel_returns_useful_error(tmp_path):
    state = EnvState(tmp_path)
    dump_state(SimpleNamespace(env=environment(observation())), state, rgb_only=True)
    r = estimate_rgb_xyz(state, view="head", pixels=[[64, 0]])
    assert r.is_error and r.data["error"]["code"] == "invalid_pixels"


def test_explicit_correspondence_recovers_point_without_texture(tmp_path):
    obs = observation()
    obs["vision"]["cam_left_wrist"]["extrinsic_matrix"][0][3] = 0.1
    state = EnvState(tmp_path)
    dump_state(SimpleNamespace(env=environment(obs)), state, rgb_only=True)
    result = estimate_rgb_xyz(
        state,
        view="head",
        pixels=[[32, 32]],
        paired_view="left_wrist",
        paired_pixels=[[32.0, 7.0]],
    )
    point = result.data["points"][0]
    np.testing.assert_allclose(point["world_xyz"], [0.0, 0.0, 1.6], atol=1e-8)
    assert point["method"] == "explicit_correspondence"
    assert state.latest_step == 0


def test_explicit_bad_correspondence_returns_unknown(tmp_path):
    obs = observation()
    obs["vision"]["cam_left_wrist"]["extrinsic_matrix"][0][3] = 0.1
    state = EnvState(tmp_path)
    dump_state(SimpleNamespace(env=environment(obs)), state, rgb_only=True)
    result = estimate_rgb_xyz(
        state,
        view="head",
        pixels=[[32, 32]],
        paired_view="left_wrist",
        paired_pixels=[[50.0, 7.0]],
    )
    point = result.data["points"][0]
    assert point["world_xyz"] is None
    assert "3 mm" in point["attempts"][0]["reason"]


@pytest.mark.parametrize("paired_pixels", [[[1], [2, 3]], [["bad", 3]]])
def test_malformed_correspondence_is_a_tool_error(tmp_path, paired_pixels):
    state = EnvState(tmp_path)
    dump_state(SimpleNamespace(env=environment(observation())), state, rgb_only=True)
    result = estimate_rgb_xyz(
        state,
        view="head",
        pixels=[[32, 32]],
        paired_view="left_wrist",
        paired_pixels=paired_pixels,
    )
    assert result.is_error and result.data["error"]["code"] == "invalid_pair"


def test_rgb_prompt_keeps_control_and_memory_rules():
    from robots.robodojo.prompt_bundle import system_prompt

    normal = system_prompt({"mode": "dev"})
    rgb = system_prompt({"mode": "dev", "rgb_only": True})
    for name in normal.keys() - {"PERCEPTION", "ROLE AND RULES", "MEMORY"}:
        assert rgb[name] == normal[name]
    assert "estimate_rgb_xyz" in rgb["PERCEPTION"]
    assert "query_world_map is unavailable" in rgb["PERCEPTION"]
    assert "Invalid depth is not a point" not in rgb["PERCEPTION"]
    assert "current images and depth" not in rgb["MEMORY"]
    assert "Use images,\ndepth" not in rgb["ROLE AND RULES"]
    assert "successful task-specific evidence" in rgb["MEMORY"]


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("depth", True, "requires observation"),
        (
            "common",
            "distance_to_image_plane",
            "Disable distance_to_image_plane capture for cam_head",
        ),
        (
            "cam_right_wrist",
            "distance_to_image_plane",
            "Disable distance_to_image_plane capture for cam_right_wrist",
        ),
        ("approximate_depth", True, "requires observation"),
        ("intrinsic_matrix", False, "Enable observation"),
        ("extrinsic_matrix", False, "Enable observation"),
    ],
)
def test_rgb_startup_rejects_incompatible_observations(
    tmp_path, monkeypatch, field, value, message
):
    import yaml

    from robots.robodojo.xpolicylab import __main__ as cli

    config = tmp_path / "env_cfg/arx_x5.yml"
    config.parent.mkdir()
    vision = {
        "depth": False,
        "approximate_depth": False,
        "intrinsic_matrix": True,
        "extrinsic_matrix": True,
    }
    if field in vision:
        vision[field] = value
    else:
        camera_dir = config.parent / "camera"
        camera_dir.mkdir()
        annotators = {"common": {"enabled": True, "rgb_capture": {"type": "rgb"}}}
        annotators[field] = {
            **annotators["common"],
            "depth_capture": {"type": value, "device": "cpu"},
        }
        (camera_dir / "fixture.yml").write_text(
            yaml.safe_dump({"annotator": annotators})
        )
    config.write_text(
        yaml.safe_dump(
            {"config": {"camera": "fixture"}, "observation": {"vision": vision}}
        )
    )
    args = cli.build_parser().parse_args(
        [
            "--runtime-root",
            str(tmp_path),
            "--task",
            "push_T",
            "--episodes",
            "1",
            "--am-endpoint",
            "socket://localhost:9100",
            "--output-dir",
            str(tmp_path / "result"),
        ]
    )
    monkeypatch.setattr(cli.shutil, "which", lambda _: "/test/ffmpeg")
    monkeypatch.setattr(cli, "episode_count", lambda *a: 1)
    with pytest.raises(ValueError, match=message):
        cli.prepare(args)
    assert not args.output_dir.exists()
