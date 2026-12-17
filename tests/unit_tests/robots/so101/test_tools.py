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

"""Offline SO-101 primitive and state-capture tests."""

from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import pytest

from robots.so101 import tools as so101_tools
from robots.so101.tools import (
    STUCK_CHUNKS,
    SO101Primitives,
    dump_state,
    view_env_state,
)
from rpent.session import EnvState

REST = (0.0, -1.66, 1.59, 1.02, -0.01)
#: The start headings of the author's checkpoint, declared in its config.
TRAINED_PANS = (-0.9, -0.45, 0.0, 0.45, 0.9)


def _obs(value: float = 0.0) -> dict:
    return {
        "states": np.full(6, value, dtype=np.float32),
        "main_images": np.full((8, 8, 3), 7, dtype=np.uint8),
        "task_descriptions": "rest",
    }


class FakeEnv:
    def __init__(self) -> None:
        self.calls: list[tuple[str, object]] = []
        self.chunks: list[np.ndarray] = []
        self.observation_calls = 0

    def reset(self):
        return _obs()

    def move_joint_delta(self, value):
        self.calls.append(("move_joint_delta", np.asarray(value)))
        return {"ok": True, "observation": _obs(1.0)}

    def goto_joints(self, value):
        self.calls.append(("goto_joints", np.asarray(value)))
        return {"ok": True, "observation": _obs(2.0)}

    def set_gripper(self, value):
        self.calls.append(("set_gripper", value))
        return {"ok": True, "gripper_reached": True, "observation": _obs(3.0)}

    def go_to_rest(self):
        self.calls.append(("go_to_rest", None))
        return {"ok": True, "robot_state": {"joint_position": list(REST)}}

    def get_observation(self):
        self.observation_calls += 1
        return {**_obs(), "states": np.arange(6, dtype=np.float32)}

    def get_robot_state(self):
        # vla_grasp only starts from the rest configuration the policy trained on.
        return {"joint_position": list(REST), "gripper_position": 0.5}

    def get_raw_frames(self):
        return {"wrist_1": np.zeros((48, 64, 3), dtype=np.uint8)}

    def chunk_step(self, actions):
        self.chunks.append(np.asarray(actions))
        return {"observation": _obs(), "steps_executed": len(actions)}


class FakeModel:
    def __init__(self, actions=None) -> None:
        self.actions = (
            np.zeros((20, 6), dtype=np.float32) if actions is None else actions
        )
        self.instructions: list[str] = []

    def predict(self, observation, options=None):
        assert options == {"mode": "eval"}
        self.instructions.append(observation["task_descriptions"])
        return self.actions


def _primitives(
    env,
    *,
    model=None,
    instruction="trained instruction",
    cancel=None,
    rest_joints=None,
    policy_start_pans=None,
    table_height_m=0.0,
):
    return SO101Primitives(
        env=env,
        model=model,
        vla_instruction=instruction,
        check_cancelled=cancel or (lambda: None),
        rest_joints=rest_joints,
        policy_start_pans=policy_start_pans,
        table_height_m=table_height_m,
    )


def test_motion_primitives_forward_and_keep_images_out_of_tool_text():
    env = FakeEnv()
    primitives = _primitives(env)

    results = [
        primitives.move_joint_delta([0.05, 0.0, 0.0, 0.0, -0.05]),
        primitives.goto_joints([0.0] * 5),
        primitives.set_gripper(0.2),
        primitives.go_to_rest(),
    ]

    assert [name for name, _ in env.calls] == [
        "move_joint_delta",
        "goto_joints",
        "set_gripper",
        "go_to_rest",
    ]
    assert all("observation" not in result.data for result in results)
    assert results[2].data["gripper_reached"] is True


def test_a_blocked_gripper_counts_as_holding_and_refuses_rest():
    """The jaws stopped short of the command, so something is between them."""
    env = FakeEnv()
    env.set_gripper = lambda value: {
        "ok": True,
        "gripper_reached": False,
        "observation": _obs(3.0),
    }
    primitives = _primitives(env)

    result = primitives.set_gripper(0.2)

    assert result.data["gripper_reached"] is False
    with pytest.raises(ValueError, match="holding an object"):
        primitives.go_to_rest()


def test_a_joint_target_below_the_table_is_refused():
    """A legal in-limit pose can still put the fingertip through the table."""
    from robots.so101.kinematics import SO101Kinematics

    primitives = _primitives(FakeEnv())
    below = [-0.05, 1.73, -0.19, -0.11, -1.37]
    assert SO101Kinematics().forward(below)["position"][2] < 0.0

    with pytest.raises(ValueError, match="below the .* table margin"):
        primitives.goto_joints(below)


def test_a_joint_nudge_below_the_table_is_refused():
    from robots.so101.kinematics import SO101Kinematics

    env = PoseEnv([-1.682, -1.421, 1.566, 0.840, -0.857])
    assert SO101Kinematics().forward(env.joints)["position"][2] > 0.01

    with pytest.raises(ValueError, match="below the .* table margin"):
        _primitives(env).move_joint_delta([0.0, 0.1, 0.0, 0.0, 0.0])


def test_cancellation_is_checked_before_motion():
    env = FakeEnv()

    def cancel():
        raise RuntimeError("cancelled")

    with pytest.raises(RuntimeError, match="cancelled"):
        _primitives(env, cancel=cancel).goto_joints([0.0] * 5)
    assert env.calls == []


def test_vla_grasp_refuses_a_prediction_far_outside_the_joint_range():
    """A diverged chunk would walk the arm into its hard stop; refuse it."""
    actions = np.zeros((20, 6), dtype=np.float32)
    actions[:, 2] = -2.6  # elbow limit is about -1.69 rad
    env = FakeEnv()
    model = FakeModel(actions=actions)

    with pytest.raises(ValueError, match="outside the joint range"):
        _primitives(env, model=model).vla_grasp(max_chunks=1)

    assert [name for name, _ in env.calls] == []


def test_vla_grasp_hands_the_policy_every_camera():
    """A two-camera checkpoint needs the external view, not just the wrist."""
    seen = []
    extra = np.full((8, 8, 3), 3, dtype=np.uint8)

    def observation():
        return {**_obs(0.0), "extra_view_images": extra[None]}

    class Model(FakeModel):
        def predict(self, observation, options=None):
            seen.append(observation)
            return super().predict(observation, options)

    env = FakeEnv()
    env.get_observation = observation
    env.chunk_step = lambda actions: {
        "observation": observation(),
        "steps_executed": len(actions),
    }

    _primitives(env, model=Model()).vla_grasp(1)

    assert seen and "extra_view_images" in seen[0]
    np.testing.assert_array_equal(seen[0]["extra_view_images"], extra[None])


def test_a_one_chunk_grasp_that_stays_mid_width_is_reported_held():
    """The policy opened and closed inside the chunk; the trace is one value."""

    def scene(gripper):
        return {
            "states": np.array([0.0, 0.0, 0.0, 0.0, 0.0, gripper], dtype=np.float32),
            "main_images": np.full((8, 8, 3), 7, dtype=np.uint8),
            "task_descriptions": "rest",
        }

    class Env(FakeEnv):
        def get_observation(self):
            return scene(0.02)

        def chunk_step(self, actions):
            return {
                "observation": scene(0.26),
                "steps_executed": 20,
                "terminated": False,
                "truncated": False,
            }

    result = _primitives(Env(), model=FakeModel()).vla_grasp(max_chunks=1).data

    assert result["holding"] is True
    assert result["gripper_trace"][-1] == pytest.approx(0.26)

    env = FakeEnv()
    model = FakeModel()
    result = (
        _primitives(env, model=model)
        .vla_grasp(max_chunks=3, stop_on_empty_grasp=False)
        .data
    )

    assert result["chunks_executed"] == 3
    assert result["stop_reason"] == "max_chunks"
    assert result["actions_executed"] == 60
    assert model.instructions == ["trained instruction"] * 3
    # The observation is fetched once and then threaded from each chunk result.
    assert env.observation_calls == 1


def test_vla_grasp_gives_the_policy_the_masked_observation():
    seen = []

    class Model(FakeModel):
        def predict(self, observation, options=None):
            seen.append(observation["marker"])
            return super().predict(observation, options)

    class Masker:
        masked, unmasked = 2, 0
        ready = True

        def __call__(self, observation):
            return {**observation, "marker": "masked"}

    masker = Masker()
    primitives = SO101Primitives(
        env=FakeEnv(),
        model=Model(),
        vla_instruction="trained instruction",
        check_cancelled=lambda: None,
        policy_masker=masker,
        mask_policy_image=True,
    )
    result = primitives.vla_grasp(max_chunks=2, stop_on_empty_grasp=False).data

    assert seen == ["masked", "masked"]
    assert result["policy_mask"] == {"masked_chunks": 2, "unmasked_chunks": 0}


def test_vla_grasp_prompt_overrides_the_configured_instruction():
    model = FakeModel()
    _primitives(FakeEnv(), model=model).vla_grasp(max_chunks=1, prompt="grasp cube")
    assert model.instructions == ["grasp cube"]


def test_vla_grasp_stops_when_the_episode_ends():
    env = FakeEnv()
    env.chunk_step = lambda actions: {
        "observation": _obs(),
        "steps_executed": 5,
        "truncated": True,
    }
    result = _primitives(env, model=FakeModel()).vla_grasp(max_chunks=4).data
    assert result["chunks_executed"] == 1
    assert result["truncated"] is True
    assert result["terminated"] is False


def _gripper_env(start: float, after_chunks: list[float]) -> FakeEnv:
    """An env whose gripper reads ``start`` and then one value per chunk.

    The arm joints advance every chunk so the stuck detector stays quiet.
    """

    def obs(gripper: float, step: int) -> dict:
        return {
            **_obs(),
            "states": np.array(
                [0.05 * step, 0.0, 0.0, 0.0, 0.0, gripper], dtype=np.float32
            ),
        }

    readings = iter(after_chunks)
    steps = {"n": 0}

    def next_obs(gripper: float) -> dict:
        steps["n"] += 1
        return obs(gripper, steps["n"])

    env = FakeEnv()
    env.get_observation = lambda: obs(start, 0)
    env.chunk_step = lambda actions: {
        "observation": next_obs(next(readings)),
        "steps_executed": len(actions),
    }
    return env


@pytest.mark.parametrize(
    ("start", "after_chunks", "reason", "chunks"),
    [
        # Opened, then closed on nothing: stop so the planner can retry from rest.
        (0.02, [0.4, 0.3, 0.02, 0.02], "empty_grasp", 3),
        # Closed on an object, which keeps the fingers apart: keep going.
        (0.02, [0.4, 0.1, 0.1, 0.1], "max_chunks", 4),
        # The rest pose starts closed; that is not a grasp.
        (0.02, [0.02, 0.02, 0.02, 0.02], "max_chunks", 4),
    ],
)
def test_vla_grasp_stops_only_after_an_empty_grasp(start, after_chunks, reason, chunks):
    env = _gripper_env(start, after_chunks)
    result = _primitives(env, model=FakeModel()).vla_grasp(max_chunks=4).data
    assert result["stop_reason"] == reason
    assert result["chunks_executed"] == chunks


def test_aim_pan_turns_only_the_shoulder_from_rest():
    env = FakeEnv()
    _primitives(env).aim_pan(0.4)

    assert [name for name, _ in env.calls] == ["go_to_rest", "goto_joints"]
    assert env.calls[1][1].tolist() == pytest.approx([0.4, *REST[1:]])


def test_a_look_from_rest_skips_the_separate_return_to_rest():
    """aim_pan commands rest anyway, so a second trajectory is pure cost."""
    env = FakeEnv()
    env.go_to_rest = lambda: (
        env.calls.append(("go_to_rest", None))
        or {
            "ok": True,
            "gripper_reached": True,
            "robot_state": {
                "joint_position": list(REST),
                "gripper_position": 0.02,
            },
        }
    )
    env.get_robot_state = lambda: {
        "joint_position": list(REST),
        "gripper_position": 0.02,
    }
    primitives = _primitives(env)
    primitives.aim_pan(0.3)
    env.calls.clear()

    primitives.aim_pan(-0.2)

    assert [name for name, _ in env.calls] == ["goto_joints"]
    assert env.calls[0][1][0] == pytest.approx(-0.2)


def test_a_look_after_an_approach_returns_to_rest_first():
    """The other joints are far from rest there, so the full return runs."""
    env = FakeEnv()
    env.go_to_rest = lambda: (
        env.calls.append(("go_to_rest", None))
        or {
            "ok": True,
            "gripper_reached": True,
            "robot_state": {
                "joint_position": list(REST),
                "gripper_position": 0.02,
            },
        }
    )
    env.get_robot_state = lambda: {
        "joint_position": [0.0, 0.2, -0.6, 1.3, 0.0],
        "gripper_position": 0.02,
    }
    primitives = _primitives(env)

    primitives.aim_pan(0.3)

    assert [name for name, _ in env.calls] == ["go_to_rest", "goto_joints"]


def test_aim_pan_drops_the_elbow_to_frame_the_workspace():
    env = FakeEnv()
    _primitives(env).aim_pan(0.4, elbow_drop_rad=0.45)

    expected = [0.4, *REST[1:]]
    expected[2] -= 0.45
    assert env.calls[1][1].tolist() == pytest.approx(expected)


@pytest.mark.parametrize(
    ("side", "pans"),
    [
        ("negative", [-1.5, -0.75, 0.0]),
        ("positive", [0.0, 0.75, 1.5]),
        ("both", [-1.5, -0.75, 0.0, 0.75, 1.5]),
    ],
)
def test_scan_table_covers_the_pan_range_and_keeps_one_side(side, pans):
    """With no trained headings declared, a scan looks across the whole arm."""
    env = FakeEnv()
    result = _primitives(env).scan_table(side=side, elbow_drop_rad=0.3)

    assert [name for name, _ in env.calls] == [
        "go_to_rest",
        "goto_joints",  # the elbow drop, once
        *["goto_joints"] * len(pans),
    ]
    assert [float(call[1][0]) for call in env.calls[2:]] == pans
    for _, joints in env.calls[2:]:
        assert joints[2] == pytest.approx(REST[2] - 0.3)
    assert [pose["cell"] for pose in result.data["poses"]] == list(
        range(1, len(pans) + 1)
    )
    assert result.data["poses"][0]["elbow_drop_rad"] == pytest.approx(0.3)
    assert len(result.images) == 1
    assert result.images[0].startswith(b"\x89PNG")


def test_scan_table_visits_the_declared_policy_headings():
    """A checkpoint that declares its start headings gets exactly those cells."""
    env = FakeEnv()
    result = _primitives(env, policy_start_pans=TRAINED_PANS).scan_table()

    pans = [float(call[1][0]) for call in env.calls[1:]]
    assert pans == list(TRAINED_PANS)
    assert [pose["pan_rad"] for pose in result.data["poses"]] == list(TRAINED_PANS)


def test_vla_grasp_stops_when_the_arm_stops_following():
    env = FakeEnv()
    env.get_observation = lambda: _obs(0.2)
    env.chunk_step = lambda actions: {
        "observation": _obs(0.2),
        "steps_executed": len(actions),
    }

    result = _primitives(env, model=FakeModel()).vla_grasp(max_chunks=8).data

    assert result["stop_reason"] == "stuck"
    assert result["chunks_executed"] == STUCK_CHUNKS


def test_vla_grasp_requires_a_model_and_an_instruction():
    with pytest.raises(RuntimeError, match="--am-endpoint"):
        _primitives(FakeEnv()).vla_grasp()
    with pytest.raises(ValueError, match="vla.instruction"):
        _primitives(FakeEnv(), model=FakeModel(), instruction=None).vla_grasp()


def test_dump_state_takes_state_and_image_from_one_observation(tmp_path: Path):
    state = EnvState(tmp_path)
    state.reset()
    env = FakeEnv()
    record = dump_state(
        _primitives(env),
        state,
        command={"action": "move_joint_delta"},
        result={"ok": True},
        elapsed_s=0.1,
    )

    assert env.observation_calls == 1
    assert record.state["joint_position"] == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert record.state["gripper_position"] == 5.0
    assert state.exists("wrist.png", step=record.step_idx)
    view = view_env_state(record.step_idx, state=state)
    assert view.data["image_views"] == ["wrist", "vla"]
    assert view.images[0] == state.load_bytes("wrist_raw.png", step=record.step_idx)
    assert view.images[1] == state.load_bytes("wrist.png", step=record.step_idx)


def test_planner_gets_the_raw_wrist_frame_before_the_policy_crop(tmp_path: Path):
    """The 128x128 crop hides a white object on a white table from the planner."""
    raw_bgr = np.zeros((32, 48, 3), dtype=np.uint8)
    raw_bgr[..., 2] = 120

    class RawEnv(FakeEnv):
        def get_raw_frames(self):
            return {"wrist_1": raw_bgr}

    state = EnvState(tmp_path)
    state.reset()
    record = dump_state(
        _primitives(RawEnv()),
        state,
        command=None,
        result=None,
        elapsed_s=None,
    )

    view = view_env_state(record.step_idx, state=state)
    assert view.data["image_views"] == ["wrist", "vla"]
    assert len(view.images) == 2
    wrist = imageio.imread(state.artifact_path("wrist_raw.png", step=record.step_idx))
    vla = imageio.imread(state.artifact_path("wrist.png", step=record.step_idx))
    assert wrist.shape[:2] == (32, 48)
    # The policy's centred square is marked in magenta; the frame itself is kept.
    assert wrist[0, 8].tolist() == [255, 0, 255]
    assert wrist[16, 0].tolist() == [120, 0, 0]
    assert wrist[16, 24].tolist() == [120, 0, 0]
    assert vla.shape[:2] == FakeEnv().get_observation()["main_images"].shape[:2]


def test_external_views_reach_the_planner_as_rgb(tmp_path: Path):
    """Extra cameras are returned after the wrist view, BGR flipped to RGB."""
    blue_bgr = np.zeros((8, 8, 3), dtype=np.uint8)
    blue_bgr[..., 0] = 200
    red_bgr = np.zeros((8, 8, 3), dtype=np.uint8)
    red_bgr[..., 2] = 200

    class TwoCameraEnv(FakeEnv):
        def get_observation(self):
            return {
                **super().get_observation(),
                "main_images": blue_bgr,
                "extra_view_images": red_bgr[None],
            }

        def get_raw_frames(self):
            return {"wrist_1": blue_bgr, "wrist_2": red_bgr}

    state = EnvState(tmp_path)
    state.reset()
    record = dump_state(
        _primitives(TwoCameraEnv()),
        state,
        command=None,
        result=None,
        elapsed_s=None,
    )

    view = view_env_state(record.step_idx, state=state)
    assert view.data["image_views"] == ["wrist", "vla", "external_1"]
    assert len(view.images) == 3
    wrist = imageio.imread(state.artifact_path("wrist.png", step=record.step_idx))
    external = imageio.imread(state.artifact_path("view_1.png", step=record.step_idx))
    assert wrist[0, 0].tolist() == [0, 0, 200]
    assert external[0, 0].tolist() == [200, 0, 0]


def test_external_views_use_native_frames_when_the_server_has_them(tmp_path: Path):
    """The planner gets the uncropped external view; the wrist stays as the VLA sees it."""
    cropped = np.zeros((8, 8, 3), dtype=np.uint8)
    native_bgr = np.zeros((48, 64, 3), dtype=np.uint8)
    native_bgr[..., 2] = 200

    class RawFrameEnv(FakeEnv):
        def get_observation(self):
            return {**super().get_observation(), "extra_view_images": cropped[None]}

        def get_raw_frames(self):
            return {"wrist_1": np.zeros((48, 64, 3), np.uint8), "wrist_2": native_bgr}

    state = EnvState(tmp_path)
    state.reset()
    record = dump_state(
        _primitives(RawFrameEnv()), state, command=None, result=None, elapsed_s=None
    )

    wrist = imageio.imread(state.artifact_path("wrist.png", step=record.step_idx))
    external = imageio.imread(state.artifact_path("view_1.png", step=record.step_idx))
    assert wrist.shape == (8, 8, 3)
    assert external.shape == (48, 64, 3)
    assert external[0, 0].tolist() == [200, 0, 0]


#: The reset pose of the data-collection anchors: rest with the elbow lowered.
ANCHOR_REST = (0.0, -1.66329878, 1.38475896, 1.01927228, -0.01396263)


class ResetEnv(FakeEnv):
    """A fake arm whose reset pose is the anchor pose, as the server reports it."""

    def go_to_rest(self):
        self.calls.append(("go_to_rest", None))
        return {"ok": True, "robot_state": {"joint_position": list(ANCHOR_REST)}}


def test_scan_table_visits_the_trained_start_poses():
    env = ResetEnv()
    result = _primitives(env, policy_start_pans=TRAINED_PANS).scan_table()

    # A return to the reset pose first, then one move per heading.
    assert [name for name, _ in env.calls] == ["go_to_rest"] + ["goto_joints"] * 5
    # Only the shoulder pan changes, and it lands on the five trained pans, so
    # every cell is a pose the policy can start from as it is.
    pans = [np.asarray(value)[0] for _, value in env.calls[1:]]
    assert pans == pytest.approx([-0.9, -0.45, 0.0, 0.45, 0.9])
    for _, value in env.calls[1:]:
        np.testing.assert_allclose(np.asarray(value)[1:], ANCHOR_REST[1:], atol=1e-9)
    assert result.data["elbow_drop_rad"] == 0.0


def test_scan_table_cells_are_what_aim_pan_reaches():
    scan_env, aim_env = ResetEnv(), ResetEnv()
    _primitives(scan_env, policy_start_pans=TRAINED_PANS).scan_table()
    _primitives(aim_env).aim_pan(0.45)

    np.testing.assert_allclose(
        np.asarray(scan_env.calls[4][1]), np.asarray(aim_env.calls[1][1]), atol=1e-9
    )


def test_scan_table_accepts_a_larger_elbow_drop():
    env = ResetEnv()
    result = _primitives(env).scan_table(elbow_drop_rad=0.3)

    expected = np.asarray(ANCHOR_REST, dtype=float)
    expected[2] -= 0.3
    assert [name for name, _ in env.calls] == ["go_to_rest"] + ["goto_joints"] * 6
    np.testing.assert_allclose(np.asarray(env.calls[1][1]), expected, atol=1e-9)
    assert result.data["elbow_drop_rad"] == pytest.approx(0.3)


def test_scan_table_marks_the_policy_crop_in_every_cell():
    import imageio.v3 as iio

    raw = np.zeros((48, 64, 3), dtype=np.uint8)

    class RawEnv(FakeEnv):
        def get_raw_frames(self):
            return {"wrist_1": raw}

    result = _primitives(RawEnv()).scan_table()

    strip = np.asarray(iio.imread(result.images[0]))
    # Magenta only comes from the crop box: the raw frames are black.
    magenta = (strip[..., 0] > 200) & (strip[..., 1] < 60) & (strip[..., 2] > 200)
    assert magenta.sum() > 0


def test_start_pose_is_measured_from_the_configured_reset_pose():
    """Turning one joint off the configured reset is fine; two are not."""
    one_off = np.asarray(ANCHOR_REST, dtype=float)
    one_off[3] += 0.3
    configured = _primitives(
        PoseEnv(one_off),
        model=FakeModel(),
        rest_joints=ANCHOR_REST,
        policy_start_pans=TRAINED_PANS,
    )
    assert configured.vla_grasp(1).data["chunks_executed"] == 1

    # Against the original rest the same pose has the elbow and the wrist off.
    original = _primitives(
        PoseEnv(one_off), model=FakeModel(), policy_start_pans=TRAINED_PANS
    )
    with pytest.raises(ValueError, match="at most 1"):
        original.vla_grasp(1)


class PoseEnv(FakeEnv):
    """A fake arm sitting at a chosen pose."""

    def __init__(self, joints) -> None:
        super().__init__()
        self.joints = np.asarray(joints, dtype=np.float64)

    def get_robot_state(self):
        return {"joint_position": self.joints.tolist(), "gripper_position": 0.5}


def _start_pose_error(joints):
    env = PoseEnv(joints)
    primitives = _primitives(env, model=FakeModel(), policy_start_pans=TRAINED_PANS)
    with pytest.raises(ValueError) as caught:
        primitives.vla_grasp(1)
    return str(caught.value)


def test_vla_starts_with_only_the_elbow_moved():
    joints = np.asarray(REST, dtype=float)
    joints[2] -= 0.5
    env = PoseEnv(joints)
    primitives = _primitives(env, model=FakeModel())

    result = primitives.vla_grasp(1)

    assert result.data["chunks_executed"] == 1


def test_vla_refuses_two_arm_joints_off_rest():
    joints = np.asarray(REST, dtype=float)
    joints[0] = 0.4
    joints[2] -= 0.5
    joints[3] += 0.3
    message = _start_pose_error(joints)
    assert "elbow_flex, wrist_flex" in message
    assert "at most 1" in message


def test_vla_allows_pan_with_one_arm_joint_moved():
    joints = np.asarray(REST, dtype=float)
    joints[0] = 0.6
    joints[2] -= 0.5
    env = PoseEnv(joints)
    primitives = _primitives(env, model=FakeModel())

    result = primitives.vla_grasp(1)

    assert result.data["chunks_executed"] == 1


def test_a_measure_only_masker_does_not_block_a_grasp():
    """A task can measure containers without masking; the policy then runs raw."""

    class Masker:
        ready = False

        def __call__(self, observation):
            raise AssertionError("a measure-only task must not apply the masker")

    primitives = SO101Primitives(
        env=FakeEnv(),
        model=FakeModel(),
        vla_instruction="trained instruction",
        check_cancelled=lambda: None,
        policy_masker=Masker(),
        mask_policy_image=False,
    )

    result = primitives.vla_grasp(max_chunks=1)

    assert result.data["chunks_executed"] == 1


def test_vla_grasp_refuses_until_the_policy_target_is_named():
    class Masker:
        ready = False

    primitives = SO101Primitives(
        env=FakeEnv(),
        model=FakeModel(),
        vla_instruction="trained instruction",
        check_cancelled=lambda: None,
        policy_masker=Masker(),
        mask_policy_image=True,
    )
    with pytest.raises(ValueError, match="set_policy_target"):
        primitives.vla_grasp(max_chunks=1)


def test_request_operator_returns_to_rest_then_reports_the_confirmation(monkeypatch):
    env = FakeEnv()
    primitives = _primitives(env)
    seen = []
    monkeypatch.setattr(
        primitives,
        "_wait_for_operator",
        lambda reason, wait_s: seen.append((reason, wait_s)) or True,
    )

    result = primitives.request_operator("put the pen back", wait_s=30).data

    assert [name for name, _ in env.calls] == ["go_to_rest"]
    assert seen == [("put the pen back", 30.0)]
    assert result["operator_confirmed"] is True
    assert "re-read" in result["note"]


def test_request_operator_does_not_claim_a_restored_scene_on_timeout(monkeypatch):
    primitives = _primitives(FakeEnv())
    monkeypatch.setattr(primitives, "_wait_for_operator", lambda reason, wait_s: False)

    result = primitives.request_operator("put the pen back").data

    assert result["operator_confirmed"] is False
    assert result["ok"] is False
    assert "unchanged" in result["note"]


def test_a_loaded_joint_that_settles_short_is_not_reported_as_a_failed_move():
    """The servo verdict is 0.05 rad; gravity leaves a loaded joint just over it."""
    result = {
        "ok": False,
        "target_joint_position": [0.0, 0.0, 0.0, 0.0, 0.0, 0.02],
        "robot_state": {"joint_position": [0.0, 0.0, 0.07, 0.0, 0.0, 0.02]},
        "observation": {},
    }

    data = so101_tools._motion_summary(result)

    assert data["ok"] is True
    assert data["servo_ok"] is False
    assert data["joint_error_rad"] == 0.07
    assert "observation" not in data


@pytest.mark.parametrize(
    ("trace", "holding", "reason", "held_ever"),
    [
        # never opened: the jaws moved only a crack
        ([0.025, 0.021, 0.021, 0.071], False, "jaws barely moved", False),
        # opened, then ran to the bottom
        ([0.025, 0.345, 0.052, 0.043], False, "jaws closed on nothing", False),
        # a thin object holds the jaws at 0.26
        ([0.019, 0.348, 0.264, 0.273], True, "jaws stopped on something", True),
        # a wide box holds them at 0.275, only a little below the opening
        (
            [0.043, 0.29, 0.318, 0.275, 0.275, 0.275],
            True,
            "jaws stopped on something",
            True,
        ),
        # opened again at the end: released
        ([0.30, 0.15, 0.60], False, "released after holding", True),
    ],
)
def test_the_gripper_trace_says_whether_something_is_held(
    trace, holding, reason, held_ever
):
    state = so101_tools._grip_state(trace)
    assert state["holding"] is holding
    assert state["grip_reason"] == reason
    assert state["held_ever"] is held_ever


def test_a_single_mid_width_reading_from_a_grasp_is_held():
    """A grasp can open and close inside one chunk, leaving one reading."""
    state = so101_tools._grip_state([0.26], from_grasp=True)
    assert state["holding"] is True
    assert state["grip_reason"] == "jaws stopped on something"

    steady = so101_tools._grip_state([0.26, 0.26, 0.26], from_grasp=True)
    assert steady["holding"] is True


def test_a_steady_opening_outside_a_grasp_is_not_a_hold_verdict():
    """A command can leave the jaws mid-width with nothing between them."""
    for trace in ([0.2], [0.2, 0.2]):
        state = so101_tools._grip_state(trace)
        assert state["holding"] is None
        assert state["grip_reason"] == "no grasp cycle in the trace"


def test_a_grasp_that_never_closed_is_not_held():
    state = so101_tools._grip_state([0.9], from_grasp=True)
    assert state["holding"] is False
    assert state["grip_reason"] == "jaws open"


def test_a_wide_object_is_not_mistaken_for_a_jaw_that_barely_moved():
    """The run that carried a blue box to the wrong bin: it held, at 0.275."""
    state = so101_tools._grip_state([0.043, 0.29, 0.318, 0.275, 0.275])
    assert state["holding"] is True


def test_a_grasp_that_is_let_go_is_not_reported_as_a_miss():
    """The jaws stopped above fully closed, so an object was held."""
    state = so101_tools._grip_state([0.015, 0.150, 0.346, 0.161, 0.333])
    assert state["held_ever"] is True
    assert state["grip_reason"] == "released after holding"


def test_a_close_that_runs_to_the_bottom_is_a_miss():
    state = so101_tools._grip_state([0.02, 0.30, 0.02, 0.02])
    assert state["held_ever"] is False
    assert state["grip_reason"] == "jaws closed on nothing"


def test_a_release_is_not_mistaken_for_a_grasp():
    assert so101_tools._grip_state([0.30, 0.15, 0.60])["holding"] is False


def test_a_short_continuation_still_knows_the_object_is_held():
    """The run that was misread: grasp, carry, then a two-chunk release call."""

    def scene(gripper):
        return {
            "states": np.array([0.0, 0.0, 0.0, 0.0, 0.0, gripper], dtype=np.float32),
            "main_images": np.full((8, 8, 3), 7, dtype=np.uint8),
            "task_descriptions": "rest",
        }

    class SceneEnv(FakeEnv):
        """Gripper openings, in order, for every chunk the policy runs."""

        def __init__(self, openings):
            super().__init__()
            self.openings = list(openings)

        def get_observation(self):
            self.observation_calls += 1
            return scene(0.026)

        def chunk_step(self, actions):
            value = self.openings.pop(0) if self.openings else 0.264
            return {
                "observation": scene(value),
                "steps_executed": 20,
                "terminated": False,
                "truncated": False,
            }

    env = SceneEnv([0.34, 0.253, 0.264, 0.264, 0.29])
    primitives = _primitives(env, model=FakeModel())

    first = primitives.vla_grasp(max_chunks=3, stop_when_holding=True).data
    assert first["holding"] is True
    assert first["stop_reason"] == "max_chunks", first["stop_reason"]

    second = primitives.vla_grasp(max_chunks=2, from_staged_pose=True).data
    assert second["holding"] is True, second["gripper_trace"]
    assert second["grip_reason"] == "jaws stopped on something"


def test_a_lift_inside_the_first_holding_chunk_still_stops():
    """The policy can close and lift in one chunk; measure from the boundary."""

    class HeightKinematics:
        limits = np.array([[-3.0, 3.0]] * 5)

        def __init__(self):
            self.height = 0.10

        def forward(self, joints):
            return {
                "position": np.array([0.0, 0.0, self.height]),
                "pitch": 0.0,
                "yaw": 0.0,
                "roll": 0.0,
            }

    def scene(gripper):
        return {
            "states": np.array([0.0, 0.0, 0.0, 0.0, 0.0, gripper], dtype=np.float32),
            "main_images": np.full((8, 8, 3), 7, dtype=np.uint8),
            "task_descriptions": "rest",
        }

    class LiftingEnv(FakeEnv):
        def __init__(self, kinematics):
            super().__init__()
            self.kinematics = kinematics

        def get_observation(self):
            self.observation_calls += 1
            return scene(0.02)

        def chunk_step(self, actions):
            self.chunks.append(np.asarray(actions))
            self.kinematics.height = 0.20
            return {
                "observation": scene(0.26),
                "steps_executed": 20,
                "terminated": False,
                "truncated": False,
            }

    kinematics = HeightKinematics()
    primitives = _primitives(LiftingEnv(kinematics), model=FakeModel())
    primitives.kinematics = kinematics

    data = primitives.vla_grasp(max_chunks=3, stop_when_holding=True).data

    assert data["stop_reason"] == "lifted"
    assert data["chunks_executed"] == 1


def test_the_policy_gets_the_release_before_the_jaws_are_opened():
    """Task 5 refuses a blind drop; set_gripper is only the fallback."""

    def scene(gripper):
        return {
            "states": np.array([0.0, 0.0, 0.0, 0.0, 0.0, gripper], dtype=np.float32),
            "main_images": np.full((8, 8, 3), 7, dtype=np.uint8),
            "task_descriptions": "rest",
        }

    class Env(FakeEnv):
        def chunk_step(self, actions):
            return {
                "observation": scene(0.26),
                "steps_executed": 20,
                "terminated": False,
                "truncated": False,
            }

        def set_gripper(self, value):
            self.calls.append(("set_gripper", value))
            return {"ok": True, "observation": scene(value)}

    primitives = SO101Primitives(
        env=Env(),
        model=FakeModel(),
        vla_instruction="x",
        check_cancelled=lambda: None,
        require_policy_release=True,
    )
    # A grasp happened: opened to 0.35, stopped on the object at 0.26.
    primitives._gripper_history = [0.02, 0.35, 0.26]

    with pytest.raises(ValueError, match="vla_grasp"):
        primitives.set_gripper(0.6)

    primitives.vla_grasp(max_chunks=1, from_staged_pose=True)
    primitives.set_gripper(0.6)  # the fallback is allowed after the attempt


def test_an_empty_close_that_settles_just_above_the_old_threshold_is_a_miss():
    """The run that carried an empty hand: the jaws stopped at 0.043."""
    state = so101_tools._grip_state(
        [0.025, 0.025, 0.293, 0.252, 0.286, 0.345, 0.052, 0.043]
    )
    assert state["holding"] is False
    assert state["grip_reason"] == "jaws closed on nothing"
    assert state["held_ever"] is False


def test_the_thinnest_object_this_arm_picks_still_counts_as_held():
    assert so101_tools._grip_state([0.019, 0.348, 0.264, 0.273])["holding"] is True


def test_a_release_that_does_not_return_to_the_widest_opening_still_counts():
    """The run that stopped over a false disagreement: 0.267 -> 0.342."""
    state = so101_tools._grip_state(
        [0.03, 0.067, 0.305, 0.406, 0.37, 0.266, 0.267, 0.342]
    )
    assert state["holding"] is False
    assert state["grip_reason"] == "released after holding"
    assert state["held_ever"] is True


def test_a_thick_object_that_stays_open_is_held_not_released():
    """The 2026-12-05 run: jaws opened to 0.38 and settled at 0.35."""
    state = so101_tools._grip_state(
        [0.023, 0.032, 0.04, 0.335, 0.38, 0.367, 0.352], from_grasp=True
    )
    assert state["holding"] is True
    assert state["grip_reason"] == "jaws stopped on something"


def test_a_thick_object_release_still_counts():
    """A thick object reopens by less than a thin one but still lets go."""
    state = so101_tools._grip_state([0.03, 0.38, 0.32, 0.38], from_grasp=True)
    assert state["holding"] is False
    assert state["grip_reason"] == "released after holding"


def test_a_thin_object_release_uses_the_absolute_floor():
    state = so101_tools._grip_state([0.02, 0.16, 0.05, 0.1], from_grasp=True)
    assert state["holding"] is False
    assert state["grip_reason"] == "released after holding"


def test_gripper_openings_can_be_overridden():
    trace = [0.02, 0.30, 0.10]

    assert so101_tools._grip_state(trace, from_grasp=True)["held_ever"] is True
    assert (
        so101_tools._grip_state(trace, from_grasp=True, empty=0.12)["held_ever"]
        is False
    )
    assert "grip_uncertain" not in so101_tools._grip_state(trace, from_grasp=True)
    assert so101_tools._grip_state(trace, from_grasp=True, certain=0.2)[
        "grip_uncertain"
    ]


def test_a_normal_release_clears_the_stale_hold_verdict():
    class ReleasingEnv(FakeEnv):
        def set_gripper(self, value):
            self.calls.append(("set_gripper", value))
            return {"ok": True, "gripper_reached": True}

        def get_robot_state(self):
            return {"joint_position": list(REST), "gripper_position": 0.6}

    primitives = _primitives(ReleasingEnv())
    primitives._gripper_history = [0.02, 0.35, 0.26]
    primitives._holding_verdict = True

    primitives.set_gripper(0.6)

    assert primitives._holding_verdict is False
    primitives.go_to_rest()


def test_an_rpc_failure_is_not_softened_into_a_refusal():
    from robots.so101.toolkit import _soften
    from rpent.utils.rpc import RpcError

    class Definition:
        def __init__(self, handler):
            self.handler = handler

        def with_handler(self, handler):
            return Definition(handler)

    def boom():
        raise RpcError("env.goto_joints", "timeout")

    with pytest.raises(RpcError):
        _soften(Definition(boom)).handler()


def test_a_move_below_the_carry_floor_is_refused_before_moving():
    primitives = _primitives(FakeEnv())

    with pytest.raises(ValueError, match="carry floor"):
        primitives._move_tool(
            np.zeros(5),
            np.array([0.3, 0.0, 0.12]),
            0.0,
            {"position": np.zeros(3)},
            0.0,
            floor_m=0.15,
        )


def test_cartesian_heights_are_measured_from_the_table_plane():
    """A nonzero table plane is the reference the planner's heights use."""
    primitives = _primitives(FakeEnv(), table_height_m=-0.03)

    assert primitives._table_z == pytest.approx(-0.03)
    with pytest.raises(ValueError, match="above the table"):
        primitives._move_tool(
            np.zeros(5),
            np.array([0.3, 0.0, -0.025]),
            0.0,
            {"position": np.zeros(3)},
            0.0,
        )


def test_the_release_permission_is_only_reset_by_a_new_pick():
    """A later staging move must not re-arm the guard and trap the planner."""

    def scene(gripper):
        return {
            "states": np.array([0.0, 0.0, 0.0, 0.0, 0.0, gripper], dtype=np.float32),
            "main_images": np.full((8, 8, 3), 7, dtype=np.uint8),
            "task_descriptions": "rest",
        }

    class Env(FakeEnv):
        def __init__(self):
            super().__init__()
            self.joints = np.asarray(REST, dtype=np.float64)

        def get_robot_state(self):
            return {
                "joint_position": self.joints.tolist(),
                "gripper_position": 0.5,
            }

        def goto_joints(self, value):
            self.calls.append(("goto_joints", np.asarray(value)))
            self.joints = np.asarray(value, dtype=np.float64)
            return {
                "ok": True,
                "robot_state": {
                    "joint_position": self.joints.tolist(),
                    "gripper_position": 0.5,
                },
            }

        def chunk_step(self, actions):
            return {
                "observation": scene(0.26),
                "steps_executed": 20,
                "terminated": False,
                "truncated": False,
            }

        def set_gripper(self, value):
            self.calls.append(("set_gripper", value))
            return {"ok": True, "observation": scene(value)}

    primitives = SO101Primitives(
        env=Env(),
        model=FakeModel(),
        vla_instruction="x",
        check_cancelled=lambda: None,
        require_policy_release=True,
    )
    primitives.vla_grasp(max_chunks=1, stop_when_holding=False)
    primitives._gripper_history = [0.02, 0.35, 0.26]
    with pytest.raises(ValueError, match="vla_grasp"):
        primitives.set_gripper(0.6)

    primitives.vla_grasp(max_chunks=1, from_staged_pose=True)
    assert primitives._policy_release_tried is True

    # approach() runs between the release attempt and the fallback in practice;
    # it must not take the permission away again.
    primitives.approach(pan_rad=0.0, reach_m=0.3, height_m=0.12, pitch_deg=-80.0)
    assert primitives._policy_release_tried is True
    primitives.set_gripper(0.6)
    assert ("set_gripper", 0.6) in [(n, value) for n, value in primitives.env.calls]


def test_operator_help_is_refused_while_holding():
    """Rest would drag the held object; the planner must release it first."""
    primitives = _primitives(FakeEnv())
    primitives._holding_verdict = True

    with pytest.raises(ValueError, match="holding an object"):
        primitives.request_operator("lift the box", wait_s=10)


def test_scan_table_refuses_a_side_the_policy_never_uses():
    primitives = _primitives(FakeEnv(), policy_start_pans=(0.45, 0.9))

    with pytest.raises(ValueError, match="no declared scan heading"):
        primitives.scan_table(side="negative")
    assert primitives.env.calls == []


@pytest.mark.parametrize("call", ["go_to_rest", "aim_pan", "scan_table"])
def test_a_move_through_rest_is_refused_while_holding(call):
    """Each of these drives the arm to rest while it holds the object."""
    primitives = _primitives(FakeEnv())
    primitives._gripper_history = [0.02, 0.35, 0.26]  # holding

    arguments = {
        "go_to_rest": (),
        "aim_pan": (0.0,),
        "scan_table": (),
    }[call]

    with pytest.raises(ValueError, match="holding an object"):
        getattr(primitives, call)(*arguments)

    assert primitives.env.calls == []


def test_opening_the_jaws_clears_the_hold_that_refused_the_rest():
    """The run where rest was refused twice after the box was already dropped."""

    class Env(FakeEnv):
        def __init__(self) -> None:
            super().__init__()
            self.gripper = 0.026

        def set_gripper(self, value):
            self.calls.append(("set_gripper", value))
            self.gripper = float(value)
            return {"ok": True, "gripper_reached": True}

        def get_robot_state(self):
            return {"joint_position": list(REST), "gripper_position": self.gripper}

    primitives = _primitives(Env())
    primitives._gripper_history = [0.02, 0.35, 0.26]  # holding
    with pytest.raises(ValueError, match="holding an object"):
        primitives.go_to_rest()

    primitives.set_gripper(1.0)
    primitives.go_to_rest()

    assert primitives.env.calls[-1] == ("go_to_rest", None)


def test_a_grasp_that_never_lifts_says_why_and_what_to_change():
    """A box pressed from the side closes the jaws but never leaves the table."""
    from robots.so101.tools import _grasp_diagnosis, _grip_state

    grip = _grip_state([0.02, 0.28, 0.15])  # jaws stopped on something
    said = _grasp_diagnosis("max_chunks", grip, lifted_m=0.002)

    assert "never lifted" in said["what"]
    assert "different heading" in said["next"]


def test_a_grasp_that_held_and_released_is_not_called_an_empty_close():
    """The 2026-12-05 run: the jaws closed on the pouch, then opened again."""
    from robots.so101.tools import _grasp_diagnosis, _grip_state

    grip = _grip_state(
        [0.026, 0.217, 0.256, 0.272, 0.128, 0.255, 0.325, 0.244, 0.334, 0.363, 0.259]
    )

    assert grip["grip_reason"] == "released after holding"
    assert grip["held_ever"] is True
    said = _grasp_diagnosis("max_chunks", grip, lifted_m=-0.091)
    assert "released" in said["what"]
    assert "never entered" not in said["what"]


def test_a_lifted_grasp_is_not_diagnosed_as_never_lifting():
    from robots.so101.tools import _grasp_diagnosis, _grip_state

    grip = _grip_state([0.02, 0.35, 0.26], from_grasp=True)
    said = _grasp_diagnosis("max_chunks", grip, lifted_m=0.12)

    assert "held and lifted" in said["what"]


def test_a_grasp_that_closed_on_nothing_says_to_change_the_start_pose():
    from robots.so101.tools import _grasp_diagnosis, _grip_state

    grip = _grip_state([0.02, 0.28, 0.04])
    said = _grasp_diagnosis("empty_grasp", grip, lifted_m=0.0)

    assert "never entered the jaws" in said["what"]
    assert "0.15 rad" in said["next"]


def test_a_refusal_comes_back_as_a_result_the_planner_can_read():
    """A declined call must not cost the turn: the reason is the result."""
    from robots.so101.toolkit import _soften

    primitives = _primitives(FakeEnv())
    primitives._gripper_history = [0.02, 0.35, 0.26]  # holding

    data = _soften(primitives.go_to_rest)().data

    assert data["ok"] is False
    assert "holding an object" in data["refused"]


def test_a_grasp_between_the_trained_headings_says_so():
    """The policy saw five headings; a start between them is off-distribution."""

    class Aimed(FakeEnv):
        def get_robot_state(self):
            # Rest plus 0.3 rad of pan: 0.15 rad from the nearest trained heading.
            return {
                "joint_position": [0.30, *REST[1:4], REST[4]],
                "gripper_position": 0.5,
            }

    primitives = SO101Primitives(
        env=Aimed(),
        model=FakeModel(),
        vla_instruction="x",
        policy_start_pans=TRAINED_PANS,
        check_cancelled=lambda: None,
    )

    data = primitives.vla_grasp(max_chunks=1).data

    assert data["start_pan_off_trained_rad"] == pytest.approx(0.15, abs=0.01)
    assert "trained heading" in data["warning"]


def test_an_opening_only_trace_is_not_read_as_a_release():
    from robots.so101.tools import _grip_state

    state = _grip_state([0.02, 0.4, 0.6], from_grasp=True)

    assert state["holding"] is False
    assert state["held_ever"] is False
    assert state["grip_reason"] == "jaws open"


def test_a_blocked_close_blocks_opening_until_the_policy_release_is_tried():
    class Blocked(FakeEnv):
        def __init__(self):
            super().__init__()
            self.calls = []

        def set_gripper(self, value):
            self.calls.append(("set_gripper", value))
            return {"ok": True, "gripper_reached": False}

        def get_robot_state(self):
            return {"joint_position": list(REST), "gripper_position": 0.16}

    primitives = SO101Primitives(
        env=Blocked(),
        model=None,
        vla_instruction=None,
        check_cancelled=lambda: None,
        require_policy_release=True,
    )
    primitives.set_gripper(0.0)
    assert primitives._holding_verdict is True
    with pytest.raises(ValueError, match="vla_grasp"):
        primitives.set_gripper(0.6)
    assert primitives.env.calls == [("set_gripper", 0.0)]


def test_a_terminated_chunk_keeps_its_final_gripper_reading():
    def scene(gripper):
        return {
            "states": np.array([0.0, 0.0, 0.0, 0.0, 0.0, gripper], dtype=np.float32),
            "main_images": np.full((8, 8, 3), 7, dtype=np.uint8),
            "task_descriptions": "rest",
        }

    class Ending(FakeEnv):
        def get_observation(self):
            return scene(0.02)

        def chunk_step(self, actions):
            return {
                "observation": scene(0.26),
                "steps_executed": 20,
                "terminated": True,
                "truncated": False,
            }

    primitives = SO101Primitives(
        env=Ending(),
        model=FakeModel(),
        vla_instruction="x",
        check_cancelled=lambda: None,
    )
    data = primitives.vla_grasp(max_chunks=1, stop_when_holding=False).data

    assert data["stop_reason"] == "episode_end"
    assert data["gripper_end"] == pytest.approx(0.26)
    assert data["gripper_trace"][-1] == pytest.approx(0.26)
    assert data["holding"] is True


def test_a_later_chunk_failure_keeps_earlier_readings_and_engagement():
    def scene(gripper):
        return {
            "states": np.array([0.0, 0.0, 0.0, 0.0, 0.0, gripper], dtype=np.float32),
            "main_images": np.full((8, 8, 3), 7, dtype=np.uint8),
            "task_descriptions": "rest",
        }

    class Failing(FakeEnv):
        def __init__(self):
            super().__init__()
            self.chunks = 0

        def get_observation(self):
            return scene(0.02)

        def chunk_step(self, actions):
            self.chunks += 1
            if self.chunks == 1:
                return {
                    "observation": scene(0.26),
                    "steps_executed": 20,
                    "terminated": False,
                    "truncated": False,
                }
            raise ValueError("policy step failed")

    primitives = SO101Primitives(
        env=Failing(),
        model=FakeModel(),
        vla_instruction="x",
        check_cancelled=lambda: None,
    )
    with pytest.raises(ValueError, match="policy step failed"):
        primitives.vla_grasp(max_chunks=2)

    assert primitives._policy_engaged is True
    assert primitives._gripper_history[-1] == pytest.approx(0.26)


def test_a_failed_go_to_rest_is_refused_before_operator_or_motion():
    class RestFails(FakeEnv):
        def __init__(self):
            super().__init__()
            self.calls = []

        def go_to_rest(self):
            return {"ok": False, "refused": "SO-101 go_to_rest failed: servo"}

        def goto_joints(self, value):
            self.calls.append(("goto_joints", value))
            return {"ok": True}

    env = RestFails()
    primitives = _primitives(env)

    with pytest.raises(ValueError, match="could not return to rest"):
        primitives.request_operator("fix the scene", wait_s=10)
    with pytest.raises(ValueError, match="go_to_rest failed"):
        primitives.aim_pan(0.0)
    with pytest.raises(ValueError, match="go_to_rest failed"):
        primitives.scan_table()
    assert env.calls == []


def test_move_joint_delta_validates_the_commanded_target_not_the_measured_one():
    class Sagged(FakeEnv):
        def get_robot_state(self):
            return {
                "joint_position": list(REST),
                "commanded_joint_position": [-0.05, 1.73, -0.19, -0.11, -1.37],
                "gripper_position": 0.5,
            }

    primitives = _primitives(Sagged())
    with pytest.raises(ValueError, match="below the .* table margin"):
        primitives.move_joint_delta([0.0, 0.0, 0.0, 0.0, 0.0])
    assert primitives.env.calls == []
