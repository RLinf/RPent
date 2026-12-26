# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""YAM camera order, operator receipts and left-base pose features."""

from dataclasses import replace

from rpent.planner.context.skim.adapter import BimanualAdapter, vector

from .context_scoring import command_features, command_ranges


class YamAdapter(BimanualAdapter):
    action_ranges = {
        f"state.{arm}_gripper_position": (0.0, 1.0) for arm in ("left", "right")
    }
    action_ranges.update({"command.val": (0.0, 1.0), "command.gripper": (0.0, 1.0)})

    def observation(self, payload):
        obs = super().observation(payload)
        if (
            not obs
            or not isinstance(obs.state.get("robot_state", obs.state), dict)
            or not isinstance(obs.state.get("episode_status", {}), dict)
        ):
            return None
        if not {
            "robot_state",
            "episode_status",
            "qpos",
            "left_eef_pose",
            "right_eef_pose",
        }.intersection(obs.state):
            return None
        outcome = obs.result
        status = obs.state.get("episode_status", {})
        if (
            outcome.get("success") is False
            or outcome.get("completed") is False
            or outcome.get("operator_input_required")
            or outcome.get("awaiting_operator")
            or outcome.get("stop_reason") not in (None, "settled", "completed")
            or status.get("stop_requested")
            or status.get("terminal_event")
            or status.get("ready_for_motion") is False
            or obs.command.get("action")
            in ("reset", "release", "set_gripper", "finish")
        ):
            return replace(obs, protected=True, fault=True)
        return obs

    @staticmethod
    def protect_transition(current, previous):
        if previous is None:
            return True
        now = current.state.get("episode_status", {})
        old = previous.state.get("episode_status", {})
        return any(
            now.get(key) != old.get(key)
            for key in (
                "episode_id",
                "eval_success",
                "operator_ready_receipt",
                "operator_success_receipt",
            )
        )

    @staticmethod
    def compact_state(state):
        """Keep robot measurements, operator receipts and unfamiliar state fields."""
        return {
            key: val
            for key, val in state.items()
            if key not in {"task_language", "artifacts", "log", "diagnostics"}
        }

    def compact(self, observation, call, latest):
        value = super().compact(observation, call, latest)
        outcome = value["log"]["result"]
        for key in ("waypoints", "control_diagnostics"):
            outcome.pop(key, None)
        if isinstance(outcome.get("servo"), dict):
            outcome["servo"] = {
                k: v for k, v in outcome["servo"].items() if k != "trace"
            }
        for key in ("robot_state", "episode_status"):
            if key in observation.state and outcome.get(key) == observation.state[key]:
                outcome.pop(key, None)
        return value

    def ranges(self, channel, command):
        bounds = (
            self.action_ranges
            if channel == "state"
            else command_ranges(command, self.action_ranges)
        )
        return {
            k.removeprefix(channel + "."): v
            for k, v in bounds.items()
            if k.startswith(channel + ".")
        }

    @staticmethod
    def score_command(command):
        return command_features({k: v for k, v in command.items() if k != "action"})

    @staticmethod
    def score_state(state: dict) -> dict:
        """Score both arms in the recorded left_base frame and WXYZ convention."""
        robot = state.get("robot_state") or state
        result = {}
        if robot.get("world_frame") == "left_base":
            for arm in ("left", "right"):
                pose = vector(robot.get(f"{arm}_eef_pose"), 7)
                if pose is not None:
                    result[f"{arm}_tcp_position"] = pose[:3]
                    result[f"{arm}_eef_quat"] = pose[3:]
        qpos = vector(robot.get("qpos"), 14)
        if qpos is not None:
            for arm, index in (("left", 6), ("right", 13)):
                if 0 <= qpos[index] <= 1:
                    result[f"{arm}_gripper_position"] = qpos[index]
        return result
