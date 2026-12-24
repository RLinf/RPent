# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""RoboCasa adds mobile-base state and explicit camera labels."""

from dataclasses import replace

from rpent.planner.context.skim.adapter import SnapshotAdapter
from rpent.planner.context.skim.text import execution_status, tool_failed


class RoboCasaSkimAdapter(SnapshotAdapter):
    state_suffixes = (*SnapshotAdapter.state_suffixes, "_base_pos", "_base_quat")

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

    def observation(self, payload):
        obs = super().observation({"task_language": "", **payload})
        if obs and (
            payload.get("robocasa_terminated")
            or tool_failed(obs.result)
            or any(
                execution_status(v) for v in obs.result.values() if isinstance(v, str)
            )
            or obs.result.get("status") in {"error", "failed", "timeout", "cancelled"}
        ):
            return replace(obs, protected=True, fault=True)
        return obs
