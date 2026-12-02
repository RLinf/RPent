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

"""Capture public BEHAVIOR observations using RPent's step store."""

import json
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from robots.behavior.env_client import EEF_XYZ, BehaviorEnvClient
from rpent.session import EnvState, StepRecord
from rpent.tools import ToolResult, tool
from rpent.tools.mcp_tools import cap_result_text


class _SceneToolResult(ToolResult):
    """Keep scene measurements within the tool text budget with compact JSON."""

    def to_text(self) -> str:
        return cap_result_text(json.dumps(self.to_dict(), allow_nan=False, default=str))


def dump_state(
    env: BehaviorEnvClient,
    state: EnvState,
    *,
    command: dict[str, Any] | None = None,
    result: dict[str, Any] | None = None,
    elapsed_s: float | None = None,
) -> StepRecord:
    """Save one confirmed observation and return its step record."""
    obs = env.last_obs
    episode = env.last_info["episode"]
    summary = {
        "task": obs["task_descriptions"][0],
        "episode_length": int(episode["episode_length"][0]),
        "success": bool(episode["success_once"][0]),
        "terminated": env.terminated,
        "truncated": env.truncated,
    }
    if obs["states"].shape[-1] == 61:
        summary["eef_xyz_base_m"] = {
            arm: obs["states"][0, section].tolist() for arm, section in EEF_XYZ.items()
        }
    artifacts = (
        ("head.png", obs["main_images"][0]),
        ("left_wrist.png", obs["wrist_images"][0, 0]),
        ("right_wrist.png", obs["wrist_images"][0, 1]),
        ("robot_state.npy", obs["states"][0]),
    )
    with state.record_step(
        state=summary,
        terminated=env.terminated,
        truncated=env.truncated,
        command=command,
        result=result,
        elapsed_s=elapsed_s,
    ) as step:
        for name, value in artifacts:
            if state.save(name, value, step=step) is None:
                raise OSError(f"could not save observation artifact: {name}")

    return state.get(step)


def _object_progress(views: list[dict], name: str) -> dict:
    """Compare the same object across distinct scene steps, oldest first."""
    views = [view for view in views if name in view["objects"]]
    objects = [view["objects"][name] for view in views]
    xyz = np.array([obj["pose"][:3] for obj in objects])

    def offsets(poses):
        frames = np.asarray(poses)
        return Rotation.from_quat(frames[:, 3:]).inv().apply(xyz - frames[:, :3])

    # A fixed floor removes apparent motion from a translating or turning base.
    # Without a floor, vertical displacement still supplies evidence on a planar base.
    floor = next(
        (k for k, o in views[0]["objects"].items() if o["category"] == "floors"), None
    )
    location = xyz[:, 2:3]
    if floor and all(floor in v["objects"] for v in views):
        location = offsets([v["objects"][floor]["pose"] for v in views])
    moved = np.max(np.linalg.norm(location - location[0], axis=1)) > 0.02
    following = []
    distances = {}
    for arm in ("left", "right"):
        poses = [v["hands"][arm]["pose"] for v in views]
        if moved and len(views) >= 3:
            relative = offsets(poses)
            if np.max(np.linalg.norm(relative - relative[0], axis=1)) < 0.005:
                following.append(arm)
        for part in objects[-1].get("parts", {}):
            if all(part in o.get("parts", {}) for o in objects):
                points = np.array([o["parts"][part]["pose"][:3] for o in objects])
                gaps = np.linalg.norm(points - np.asarray(poses)[:, :3], axis=1)
                distances.setdefault(part, {})[arm] = gaps.round(3).tolist()
    return {
        "scene_steps": [v["scene_step"] for v in views],
        "moving_with_hand": following[0] if len(following) == 1 else "unknown",
        "hand_to_part_m": distances,
        "state_changed": [
            k for k in ("open", "toggled_on") if len({o.get(k) for o in objects}) > 1
        ],
    }


@tool(readonly=True, exclude=("env", "state"))
def view_env_state(
    category: str | None = None,
    *,
    step: int | None = None,
    state: EnvState | Path,
    env: BehaviorEnvClient | None = None,
) -> ToolResult:
    """Call without arguments for the latest recorded state and any new head and wrist images.

    At reset this shows all three cameras. Pass step explicitly to see an image again.
    A live category query returns measurements in robot-base metres. scene_step is the
    simulator clock; recorded_image_step identifies the latest saved view for replay.
    Each hand_to_part_m list gives 3D distances in scene_steps order, oldest first.
    Use the last distance for current clearance and pose[:3] for xyz.
    moving_with_hand can be unknown when the observation history is insufficient.

    Args:
        category: Query live object poses and recent progress as data only. Omit step.
        step: Replay head and wrist images at a recorded index (0 = reset, -1 = latest).
    """
    if category is None:
        replay = step is not None or env is None
        step = -1 if step is None else step
        steps = None
        try:
            if isinstance(state, Path):
                # A completed session keeps its manifest and artifacts on disk.
                if step < -1:
                    raise ValueError("step must be -1 or nonnegative")
                steps = json.loads((state / "states.json").read_text())["steps"]
                record = StepRecord(**steps[step])
                state = EnvState(state)
            else:
                record = state.get(step)
            image_step = (record.result or {}).get("observation_step", record.step_idx)
            artifacts = record.artifacts
            if image_step is not None and image_step != record.step_idx:
                artifacts = (
                    steps[image_step]["artifacts"]
                    if steps is not None
                    else state.get(image_step).artifacts
                )
        except (LookupError, ValueError, FileNotFoundError) as exc:
            return ToolResult(data={"error": f"state step not available: {exc}"})
        images = []
        with env.image_lock if env is not None else nullcontext():
            if image_step is not None and (replay or image_step > env.last_image_step):
                images = [
                    state.load_bytes(name, step=image_step)
                    for name in ("head.png", "left_wrist.png", "right_wrist.png")
                    if name in artifacts and state.exists(name, step=image_step)
                ]
                if images and env is not None:
                    env.last_image_step = max(env.last_image_step, image_step)
        return ToolResult(
            data={
                **(record.result or {}),
                **record.state,
                "step": record.step_idx,
                "state": record.state,
                "task_language": record.state.get("task"),
                "terminated": record.terminated,
                "truncated": record.truncated,
                "artifacts": sorted(record.artifacts),
                "log": {
                    "command": record.command,
                    "result": record.result,
                    "elapsed_s": record.elapsed_s,
                },
            },
            images=images,
        )
    if step is not None:
        return ToolResult(
            data={"error": "Use category for live observations. Omit step."}
        )
    if env is None:
        return ToolResult(
            data={"error": "A category query requires a live environment."}
        )
    obs, scene = env.get_scene_state()
    objects = scene["objects"]
    if category:
        matches = {k: v for k, v in objects.items() if v["category"] == category}
        scene = {**scene, "objects": matches}
        if not matches:
            scene["available_categories"] = sorted(
                {v["category"] for v in objects.values()}
            )
    proprio = obs["states"][0]
    data = {
        **scene,
        "task": obs["task_descriptions"][0],
        "last_action_status": {
            "terminated": env.terminated,
            "truncated": env.truncated,
        },
        "pose_format": "robot base: [x_m, y_m, z_m, qx, qy, qz, qw]",
    }
    if isinstance(state, EnvState) and (record := state.latest_record()) is not None:
        data["recorded_image_step"] = (record.result or {}).get(
            "observation_step", record.step_idx
        )
    if proprio.shape == (61,):
        data["hands"] = {
            arm: {
                "pose": proprio[start : start + 7].tolist(),
                "finger_positions_m": proprio[start + 7 : start + 9].tolist(),
            }
            for arm, start in (("left", 17), ("right", 42))
        }
        step = scene["scene_step"]
        views = env.scene_views
        views.setdefault(
            step, {"scene_step": step, "objects": objects, "hands": data["hands"]}
        )
        for old in sorted(views)[:-3]:
            views.pop(old, None)
        if category:
            recent = [views[s] for s in sorted(views)]
            data["progress"] = {
                name: _object_progress(recent, name) for name in matches
            }
    return _SceneToolResult(data=data)
