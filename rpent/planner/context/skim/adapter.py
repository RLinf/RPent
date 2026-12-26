# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Shared robot observation and action receipts for Skim."""

from __future__ import annotations

import json
from dataclasses import replace
from math import isfinite
from typing import Any

from rpent.planner.base import strip_mcp_prefix
from rpent.planner.context.skim.features import Features
from rpent.planner.context.skim.selection import physical_change
from rpent.planner.context.skim.strategy import Observation
from rpent.planner.context.skim.text import (
    mcp_payload,
    result_envelope,
    tool_failed,
)


class SnapshotAdapter:
    """Interpret a single tool snapshot using robot-specific state and camera keys."""

    required_state = {"robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"}
    state_suffixes = ("_eef_pos", "_eef_quat", "_gripper_qpos")
    action_ranges = {}
    fixed_thresholds_only = False
    preserve_tool_outputs = False
    extra_memory_read = None
    trim_runtime = False

    def camera_order(self, payload):
        order = payload.get("image_block_order", [])
        if isinstance(order, list) and all(
            isinstance(name, str) and name for name in order
        ):
            return tuple(order)
        return None

    @staticmethod
    def verdict(observation):
        return observation.result.get("success")

    @staticmethod
    def score_state(state):
        return state

    @staticmethod
    def score_command(command):
        return {k: v for k, v in command.items() if k != "action"}

    def ranges(self, channel, command):
        return {
            k.removeprefix(channel + "."): v
            for k, v in self.action_ranges.items()
            if k.startswith(channel + ".")
        }

    @staticmethod
    def protect_transition(current, previous):
        return False

    @staticmethod
    def _result_failed(command, result):
        return result.get("ok") is False

    def observation(self, payload: dict[str, Any]) -> Observation | None:
        """Ignore unknown tool results and malformed snapshots."""
        state, log = payload.get("state"), payload.get("log")
        if (
            type(payload.get("step")) is not int
            or not isinstance(state, dict)
            or not isinstance(log, dict)
            or not isinstance(payload.get("task_language"), str)
            or not self.required_state <= state.keys()
        ):
            return None
        command, result = log.get("command"), log.get("result")
        if command is not None and not isinstance(command, dict):
            return None
        if result is not None and not isinstance(result, dict):
            return None
        command, result = command or {}, result or {}
        cameras = self.camera_order(payload)
        if cameras is None:
            return None
        fault = bool(
            payload.get("error")
            or payload.get("interrupted")
            or result.get("interrupted")
            or result.get("error")
            or self._result_failed(command, result)
        )
        protected = (
            fault
            or payload.get("terminated") is True
            or payload.get("truncated") is True
        )
        return Observation(
            payload["step"],
            payload["task_language"],
            state,
            command,
            result,
            cameras,
            protected,
            payload,
            fault=fault,
        )

    @staticmethod
    def omitted_action(observation, has_images):
        return {}

    @staticmethod
    def compact_projection(
        call: dict[str, Any], block: dict[str, Any]
    ) -> dict[str, Any]:
        """Match native projection results while retaining camera and world coordinates."""
        native = (
            call.get("type") == "function_call"
            and strip_mcp_prefix(call.get("name", "")) == "back_project"
        )
        mixed = call.get("name") == "exec" and "mcp__rpent__back_project" in str(
            call.get("input", "")
        )
        if not (native or mixed) or block.keys() - {"type", "text"}:
            return block
        try:
            wrapper = json.loads(block["text"])
        except (KeyError, ValueError, TypeError):
            return block
        envelope = result_envelope(wrapper)
        value = mcp_payload(wrapper)
        if not isinstance(value, dict) or not (
            {"world_xyz", "center_xyz"} & value.keys()
        ):
            return block
        if mixed and not {"camera", "step"} <= value.keys():
            return block
        if tool_failed(value):
            return block
        value.pop("image_size", None)
        value.pop("source_artifact", None)
        if value is not envelope:
            envelope["content"][0]["text"] = json.dumps(
                value, ensure_ascii=False, separators=(",", ":")
            )
        return {
            **block,
            "text": json.dumps(wrapper, ensure_ascii=False, separators=(",", ":")),
        }

    def compact(
        self, observation: Observation, call: dict[str, Any], latest: Observation
    ) -> dict[str, Any]:
        """Render a selected step without duplicated commands or diagnostics."""
        snapshot = observation.payload
        value = {
            k: snapshot[k]
            for k in (
                "step",
                "terminated",
                "robocasa_terminated",
                "truncated",
                "task_progress",
                "success",
                "vla_desync",
                "next_action",
                "task_language",
            )
            if k in snapshot
        }
        value["state"] = {
            k: v
            for k, v in observation.state.items()
            if k.endswith(self.state_suffixes) or k == "object_names"
        }
        command = observation.command
        try:
            arguments = json.loads(call.get("arguments", ""))
        except (ValueError, TypeError):
            arguments = None
        duplicate = (
            isinstance(arguments, dict)
            and command.get("action") == strip_mcp_prefix(call.get("name", ""))
            and all(
                k == "action" or arguments.get(k, object()) == v
                for k, v in command.items()
            )
        )
        outcome = dict(observation.result)
        diagnostics = outcome.get("diagnostics")
        if isinstance(diagnostics, dict):
            outcome["diagnostics"] = {
                k: v
                for k, v in diagnostics.items()
                if not k.endswith(("_thresh", "_threshold"))
            }
            if not outcome["diagnostics"]:
                outcome.pop("diagnostics")
        outcome.pop("elapsed_s", None)
        if outcome.get("instruction") == command.get("prompt"):
            outcome.pop("instruction", None)
        if outcome.get("max_chunks") == command.get("max_chunks"):
            outcome.pop("max_chunks", None)
        value["log"] = {"result": outcome}
        if not duplicate:
            value["log"]["command"] = command
        if call.get("type") == "function_call":
            if observation.step < latest.step:
                if observation.task == latest.task:
                    value.pop("task_language", None)
                if value["state"].get("object_names") == latest.state.get(
                    "object_names"
                ):
                    value["state"].pop("object_names", None)
            for key in ("terminated", "truncated"):
                if key in value and outcome.get(key) == value[key]:
                    outcome.pop(key, None)
        return value

    def action_score(
        self, observation: Observation, previous: Observation | None, features: Features
    ) -> float:
        """Return the scalar importance used in fixed-threshold selection."""
        return self.action_metrics(observation, previous, features)[0]

    def action_metrics(
        self, observation: Observation, previous: Observation | None, features: Features
    ) -> tuple[float, int]:
        """Compute the score and its event signal in one pass."""
        changes = []
        if previous is not None:
            command, old_command = observation.command, previous.command
            if command and old_command:
                current_command = self.score_command(command)
                changes.append(
                    1.0
                    if command.get("action") != old_command.get("action")
                    else physical_change(
                        current_command,
                        self.score_command(old_command),
                        self.ranges("command", command),
                        features,
                        include_strings=True,
                        quaternion_fields=(
                            "quat",
                            "quaternion_xyzw",
                            *(
                                key
                                for key in current_command
                                if key.endswith("_eef_quat")
                            ),
                        ),
                    )
                )
            state = self.score_state(observation.state)
            changes.append(
                physical_change(
                    state,
                    self.score_state(previous.state),
                    self.ranges("state", command),
                    quaternion_fields=tuple(
                        key for key in state if key.endswith("_eef_quat")
                    ),
                )
            )
        values = [value for value in changes if value is not None]
        delta = sum(values) / len(values) if values else 0.0
        verdict = self.verdict(observation)
        event = observation.protected or verdict is False
        if previous is not None:
            old = self.verdict(previous)
            event |= (
                isinstance(verdict, bool) and isinstance(old, bool) and verdict != old
            )
            for key in ("gripper_closed", "holding"):
                a, b = observation.state.get(key), previous.state.get(key)
                event |= isinstance(a, bool) and isinstance(b, bool) and a != b
        return (delta + int(event)) / 2, int(event)


class BimanualAdapter(SnapshotAdapter):
    """Keep the native two-arm receipt, dropping only recognized diagnostics."""

    fixed_thresholds_only = True
    preserve_tool_outputs = True
    required_state = set()

    def observation(self, payload):
        obs = super().observation(
            {**payload, "task_language": payload.get("task_language") or ""}
        )
        return replace(obs, payload=payload) if obs else None

    @staticmethod
    def compact_state(state):
        return state

    def omitted_action(self, observation, has_images):
        value = {"step": observation.step, "context_omitted": True}
        if has_images:
            value["state"] = self.compact_state(observation.state)
        return value

    def compact(self, observation, call, latest):
        snapshot = observation.payload
        value = {
            k: v
            for k, v in snapshot.items()
            if k
            not in {
                "artifacts",
                "artifact_images",
                "images",
                "image_block_order",
                "image_cameras",
                "available_camera_views",
                "agent_observation",
                "elapsed_s",
                "agent_elapsed_s",
                "image_base_path",
                "image_left_wrist_path",
                "image_right_wrist_path",
            }
        }
        value["state"] = self.compact_state(observation.state)
        outcome = dict(observation.result)
        outcome.pop("elapsed_s", None)
        if outcome.get("robot_state") == observation.state:
            outcome.pop("robot_state", None)
        for key in ("terminated", "truncated"):
            if key in value and outcome.get(key) == value[key]:
                outcome.pop(key)
        value["log"] = {**snapshot["log"], "result": outcome}
        value["log"].pop("elapsed_s", None)
        return value


def vector(value, length):
    """Parse numeric arrays and legacy NumPy strings for scoring only."""
    if isinstance(value, str) and value.startswith("[") and value.endswith("]"):
        try:
            value = [float(v) for v in value[1:-1].replace(",", " ").split()]
        except ValueError:
            return None
    if (
        isinstance(value, list)
        and len(value) == length
        and all(type(v) in (float, int) and isfinite(v) for v in value)
    ):
        return value
    return None
