# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""RoboCasa adds mobile-base state and explicit camera labels."""

import re
from dataclasses import replace

from rpent.planner.context.skim.adapter import SnapshotAdapter
from rpent.planner.context.skim.text import execution_status, tool_failed


class RoboCasaSkimAdapter(SnapshotAdapter):
    state_suffixes = (*SnapshotAdapter.state_suffixes, "_base_pos", "_base_quat")

    trim_runtime = True

    @staticmethod
    def extra_memory_read(path, data):
        """Keep published task files and the visible part of a clipped guide intact."""
        if "robocasa" not in path.parts:
            return False
        body, size = data["content"], data["size"]
        if path.parent.name == "task-specific":
            return (
                size == len(body)
                and "[TRUNCATED" not in body
                and bool(re.fullmatch(r".+_s\d+(?:\.json|_recipe\.jsonl)", path.name))
            )
        return (
            path.parent.name == "global"
            and path.name == "GLOBAL_MEMORY.md"
            and type(size) is int
            and size > len(body)
            and bool(
                re.search(
                    rf"\n\n\[TRUNCATED — file is {size} chars, showed first \d+\]\Z",
                    body,
                )
            )
        )

    def camera_order(self, payload):
        images = payload.get("images", [])
        if isinstance(images, list) and all(
            isinstance(row, dict)
            and isinstance(row.get("camera"), str)
            and row["camera"]
            for row in images
        ):
            return tuple(row["camera"] for row in images)
        return None

    @staticmethod
    def _result_failed(command, result):
        # For servo moves, ok mirrors reached. A missed target is still a valid observation.
        if (
            command.get("action") in ("move_to", "move_delta")
            and result.get("move_status") == "not_reached"
            and result.get("reached") is False
        ):
            result = {k: v for k, v in result.items() if k != "ok"}
        return (
            tool_failed(result)
            or any(execution_status(v) for v in result.values() if isinstance(v, str))
            or result.get("status") in {"error", "failed", "timeout", "cancelled"}
        )

    def observation(self, payload):
        obs = super().observation({"task_language": "", **payload})
        if obs and payload.get("robocasa_terminated"):
            return replace(obs, protected=True, fault=True)
        return obs
