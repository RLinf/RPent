# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""LIBERO observations and compact action receipts for Skim."""

from __future__ import annotations

import json
from typing import Any

from robots.libero.observations import observation_images
from rpent.planner.base import strip_mcp_prefix
from rpent.planner.context.skim.features import Features
from rpent.planner.context.skim.selection import physical_change
from rpent.planner.context.skim.strategy import Observation
from rpent.planner.context.skim.text import mcp_payload, tool_failed


def _pick_verdict(observation: Observation):
    if observation.command.get("action") == "wam_act":
        return None
    return observation.result.get("success")


class LiberoSkimAdapter:
    """Interpret the snapshots emitted by LIBERO's existing observation tool."""

    def observation(self, payload: dict[str, Any]) -> Observation | None:
        """Recognize LIBERO snapshots without importing simulator dependencies."""
        state, log = payload.get("state"), payload.get("log")
        if (
            type(payload.get("step")) is not int
            or not isinstance(state, dict)
            or not isinstance(log, dict)
            or not isinstance(payload.get("task_language"), str)
            or not isinstance(payload.get("artifacts"), list)
            or not {"robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"}
            <= state.keys()
        ):
            return None
        command, result = log.get("command"), log.get("result")
        if command is not None and not isinstance(command, dict):
            return None
        if result is not None and not isinstance(result, dict):
            return None
        command, result = command or {}, result or {}
        artifacts = payload["artifacts"]
        if not all(isinstance(name, str) for name in artifacts):
            return None
        cameras = tuple(
            name.removesuffix(".png") for name in observation_images(artifacts)
        )
        fault = bool(
            payload.get("error")
            or payload.get("interrupted")
            or result.get("interrupted")
            or result.get("error")
            or result.get("ok") is False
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
        if value is not wrapper:
            wrapper["content"][0]["text"] = json.dumps(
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
            if k.endswith(("_eef_pos", "_eef_quat", "_gripper_qpos"))
            or k == "object_names"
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
        """Apply the fixed profile without assuming ranges for numeric fields."""
        changes = []
        if previous is not None:
            command, old_command = observation.command, previous.command
            if command and old_command:
                changes.append(
                    1.0
                    if command.get("action") != old_command.get("action")
                    else physical_change(
                        {
                            key: value
                            for key, value in command.items()
                            if key != "action"
                        },
                        {
                            key: value
                            for key, value in old_command.items()
                            if key != "action"
                        },
                        {},
                        features,
                        include_strings=True,
                        quaternion_fields=("quat", "quaternion_xyzw"),
                    )
                )
            changes.append(
                physical_change(
                    observation.state,
                    previous.state,
                    {},
                    quaternion_fields=("robot0_eef_quat",),
                )
            )
        values = [value for value in changes if value is not None]
        delta = sum(values) / len(values) if values else 0.0
        # v01 scores a false pi0 result as an event, including intermediate
        # contact. This is a ranking signal only. WAM reports task termination.
        verdict = _pick_verdict(observation)
        event = observation.protected or verdict is False
        if previous is not None:
            old = _pick_verdict(previous)
            event |= (
                isinstance(verdict, bool) and isinstance(old, bool) and verdict != old
            )
            for key in ("gripper_closed", "holding"):
                a, b = observation.state.get(key), previous.state.get(key)
                event |= isinstance(a, bool) and isinstance(b, bool) and a != b
        return (delta + int(event)) / 2
