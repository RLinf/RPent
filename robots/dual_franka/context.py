# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Dual-Franka state frames, handoffs and hardware failures."""

from dataclasses import replace
from math import isfinite
from pathlib import Path

from rpent.planner.context.skim.adapter import BimanualAdapter, vector


def load_action_ranges(path: Path) -> dict[str, tuple[float, float]]:
    """Read local TCP XYZ bounds for scoring, never for robot control."""
    import yaml

    try:
        workspace = yaml.safe_load(path.read_text())["workspace"]
        lower = workspace["ee_pose_limit_min"]
        upper = workspace["ee_pose_limit_max"]
        if len(lower) != 2 or len(upper) != 2:
            raise ValueError("expected two arms")
        ranges = {}
        for index, arm in enumerate(("left", "right")):
            for axis in range(3):
                lo, hi = lower[index][axis], upper[index][axis]
                if (
                    not all(type(v) in (float, int) and isfinite(v) for v in (lo, hi))
                    or lo >= hi
                ):
                    raise ValueError("invalid XYZ bounds")
                ranges[f"state.{arm}_tcp_position.{axis}"] = (lo, hi)
        for axis in range(3):
            span = max(upper[index][axis] - lower[index][axis] for index in range(2))
            ranges[f"command.delta_xyz.{axis}"] = (-span, span)
        return ranges
    except (KeyError, TypeError, IndexError, ValueError, yaml.YAMLError) as error:
        raise ValueError(
            f"Invalid dual-Franka workspace ranges in {path}: {error}"
        ) from error


def _critical(state: dict) -> bool:
    health = state.get("joint_health") or {}
    return isinstance(health, dict) and any(
        isinstance(value, dict) and value.get("status") == "critical"
        for value in health.values()
    )


class DualFrankaAdapter(BimanualAdapter):
    required_state = {"left_arm", "right_arm"}

    def __init__(self):
        from robots.dual_franka.runtime_config import DEFAULT_CONFIG
        from robots.franka.runtime_config import get_robot_config_path

        self.action_ranges = load_action_ranges(get_robot_config_path(DEFAULT_CONFIG))

    def observation(self, payload):
        if "step_idx" in payload and "step" not in payload:
            extras = payload.get("extras") or {}
            if not isinstance(extras, dict):
                return None
            payload = {
                **payload,
                "step": payload["step_idx"],
                "task_language": extras.get("task_language", ""),
                "log": {
                    "command": payload.get("command"),
                    "result": payload.get("result"),
                },
            }
        obs = super().observation(payload)
        if not obs or not all(
            isinstance(obs.state[key], dict) for key in self.required_state
        ):
            return None
        if (
            _critical(obs.state)
            or obs.result.get("boundary_reached")
            or obs.result.get("success") is False
        ):
            return replace(obs, protected=True, fault=True)
        return obs

    @staticmethod
    def protect_transition(current, previous):
        return previous is not None and any(
            current.state[key].get("gripper_open")
            != previous.state[key].get("gripper_open")
            for key in ("left_arm", "right_arm")
        )

    @staticmethod
    def compact_state(state):
        """Keep both grasp frames and grippers, including the only available pose."""
        value = {
            key: state[key]
            for key in ("coordinate_frame", "object_names")
            if key in state
        }
        for key in ("left_arm", "right_arm"):
            arm = state[key]
            fields = (
                "tcp_pose",
                "tcp_pose_frame",
                "gripper_open",
                "gripper_position",
                "object_names",
            )
            if vector(arm.get("tcp_pose"), 7) is None:
                fields += ("raw_tcp_pose", "raw_tcp_pose_frame")
            value[key] = {field: arm[field] for field in fields if field in arm}
        health = state.get("joint_health")
        if isinstance(health, dict):
            value["joint_health"] = {
                arm: {"status": details["status"]}
                if isinstance(details, dict) and details.get("status") == "ok"
                else details
                for arm, details in health.items()
            }
        return value

    def omitted_action(self, observation, has_images):
        value = super().omitted_action(observation, has_images)
        value.update(
            {
                k: observation.payload[k]
                for k in ("terminated", "truncated")
                if k in observation.payload
            }
        )
        value["result"] = {
            k: observation.result[k]
            for k in ("name", "success", "ok", "error")
            if k in observation.result
        }
        return value

    def compact(self, observation, call, latest):
        value = super().compact(observation, call, latest)
        if observation.step == latest.step:
            # Non-inline views remain accessible via read_image.
            value.update(
                {
                    key: item
                    for key, item in observation.payload.items()
                    if key in {"available_camera_views", "artifact_images"}
                    or (key.startswith("image_") and key.endswith("_path"))
                }
            )
        result = value["log"]["result"]
        nested = result.get("robot_state")
        if isinstance(nested, dict) and all(
            isinstance(nested.get(k), dict) for k in self.required_state
        ):
            result["robot_state"] = self.compact_state(nested)
        for key, source in (
            ("requested_prompt", "prompt"),
            ("instruction", "prompt"),
            ("max_chunks", "max_chunks"),
        ):
            if (
                source in observation.command
                and result.get(key) == observation.command[source]
            ):
                result.pop(key, None)
        if result.get("raw_tcp_pose_frame") and result[
            "raw_tcp_pose_frame"
        ] == result.get("coordinate_frame"):
            for key in ("start", "final"):
                raw = key + "_raw_tcp_pose"
                if raw in result and result[raw] == result.get(key + "_tcp_pose"):
                    result.pop(raw)
        if "step_idx" in value:
            for key in ("command", "result"):
                if key in value:
                    value[key] = value["log"][key]
            value.pop("log")
            value.pop("step")
        return value

    @staticmethod
    def score_state(state: dict) -> dict:
        """Normalize only for scoring; rendered snapshots retain original frames.

        Raw poses use each arm's own base, matching YAML workspace bounds.
        Public TCP poses use right_base, with an XYZW quaternion after XYZ.
        Missing local-frame measurements are not replaced with world positions.
        """
        result = {}
        for arm in ("left", "right"):
            value = state.get(f"{arm}_arm") or {}
            raw = vector(value.get("raw_tcp_pose"), 7)
            if isinstance(raw, list) and len(raw) == 7:
                result[f"{arm}_tcp_position"] = raw[:3]
            pose = vector(value.get("tcp_pose"), 7)
            if isinstance(pose, list) and len(pose) == 7:
                result[f"{arm}_eef_quat"] = pose[3:]
            if isinstance(value.get("gripper_open"), bool):
                result[f"{arm}_gripper_open"] = value["gripper_open"]
        return result
