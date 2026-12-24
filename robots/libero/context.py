# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""LIBERO camera order and action verdicts for Skim."""

from robots.libero.observations import observation_images
from rpent.planner.context.skim.adapter import SnapshotAdapter


class LiberoSkimAdapter(SnapshotAdapter):
    """Recognize simulator snapshots only when artifact names are available."""

    def camera_order(self, payload):
        artifacts = payload.get("artifacts")
        if not isinstance(artifacts, list) or not all(
            isinstance(name, str) for name in artifacts
        ):
            return None
        return tuple(
            name.removesuffix(".png") for name in observation_images(artifacts)
        )

    @staticmethod
    def verdict(observation):
        if observation.command.get("action") == "wam_act":
            return None
        return observation.result.get("success")
