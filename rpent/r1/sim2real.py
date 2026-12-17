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


"""Stage 3 depth perturbations for online simulation. RGB stays unchanged."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from typing import Any

import numpy as np

from rpent.utils.projection import camera_to_world, valid_depth


def _seed(key: str) -> int:
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "little")


def stage3_seed(
    environment: str, task: dict[str, Any], group: int | str | None
) -> int | None:
    """Choose a clean or perturbed episode consistently across group members."""
    # The training seed hashes all of these keys, including absent values.
    fields = {
        "env": environment,
        "task": task.get("task_name", task.get("task")),
        "case": task.get("case"),
        "suite": task.get("suite"),
        "libero_type": task.get("libero_type"),
        "layout": task.get("layout"),
        "seed": task.get("seed", task.get("init_state_id", 0)),
    }
    if group is not None:
        fields["group_seed"] = group
    seed = _seed(json.dumps(fields, sort_keys=True))
    return seed if np.random.default_rng(_seed(f"{seed}:gate")).random() < 0.5 else None


def _wrist(name: str) -> bool:
    return any(part in name.lower() for part in ("wrist", "hand_camera", "gripper"))


def perturb_geometry(
    seed: int,
    camera: str,
    cameras: Sequence[str],
    frame: np.ndarray,
    calibration: dict[str, Any],
) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply a fixed world-space offset per camera and a 12 cm wrist blind zone."""
    wrist = _wrist(camera)
    rng = np.random.default_rng(_seed(f"{seed}:bias:{camera}"))
    if wrist:
        low, high, height = 0.002, 0.008, 0.005
    else:
        scale = 1.0 if any(map(_wrist, cameras)) else 0.5
        low, high, height = 0.008 * scale, 0.020 * scale, 0.010 * scale
    radius = rng.uniform(low, high)
    angle = rng.uniform(0.0, 2.0 * np.pi)
    offset = np.array(
        [radius * np.cos(angle), radius * np.sin(angle), rng.uniform(-height, height)]
    )
    key = (
        "extrinsic_cam2world"
        if "extrinsic_cam2world" in calibration
        else "camera_to_world"
    )
    data = np.array(frame, dtype=np.float32, copy=True)
    if data.ndim == 2:
        # Compact depth maps are projected lazily using the translated camera.
        valid = valid_depth(data)
        if not valid.any():
            return data, calibration
        if wrist:
            valid &= data >= 0.12
        data[~valid] = np.nan
        if key in calibration:
            transform = np.array(calibration[key], dtype=np.float64, copy=True)
            transform[:3, 3] += offset
            calibration = {**calibration, key: transform.tolist()}
        return data, calibration

    valid = np.isfinite(data).all(axis=-1)
    if not wrist or key not in calibration:
        data[valid] += offset.astype(np.float32)
        return data, calibration

    # Dense world maps need optical depth for the wrist cutoff.
    pose = camera_to_world(calibration).copy()
    inverse = np.linalg.inv(pose).astype(np.float32)
    local = np.einsum("ij,...j->...i", inverse[:3, :3], data) + inverse[:3, 3]
    depth = local[..., 2]
    valid &= valid_depth(depth)
    pose[:3, 3] += offset
    pose = pose.astype(np.float32)
    points = np.einsum("ij,...j->...i", pose[:3, :3], local) + pose[:3, 3]
    points[~valid | (depth < 0.12)] = np.nan
    return points, calibration
