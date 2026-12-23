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

"""Tool geometry for the pinned DROID asset, independent of motion control."""

import hashlib
from pathlib import Path
from typing import Any

import numpy as np

POSE_CONTRACT = "robolab.droid.nominal_tcp.v1"
ASSET_SHA256 = "f555695465687548a1bd31b5e3f30385182d476a67c17080b7820ad0ef747e41"
# Midpoint of open/closed pad-center axial reach, not instantaneous finger tips.
BASE_FROM_TCP_XYZ = (0.136878, 0.0, 0.0)
# Public LIBERO hand convention: +Z approach, +/-Y jaw opening.
BASE_FROM_TCP_ROTATION = ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (-1.0, 0.0, 0.0))


class UncalibratedAssetError(ValueError):
    """The loaded robot does not match the nominal TCP calibration."""


def validate_asset(path: str | Path) -> None:
    """Require the DROID asset used for pad-center calibration."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != ASSET_SHA256:
        raise UncalibratedAssetError(
            "RoboLab robot asset does not match the calibrated TCP"
        )


def _pose(position, quaternion):
    from scipy.spatial.transform import Rotation

    position, quaternion = (
        np.asarray(position, dtype=float),
        np.asarray(quaternion, dtype=float),
    )
    if (
        position.shape != (3,)
        or quaternion.shape != (4,)
        or not np.isfinite(position).all()
        or not np.isfinite(quaternion).all()
        or not np.isclose(np.linalg.norm(quaternion), 1.0, atol=1e-3, rtol=0)
    ):
        raise ValueError("expected finite world position and unit xyzw quaternion")
    return position, Rotation.from_quat(quaternion)


def tcp_from_native(position: Any, quaternion: Any) -> tuple[np.ndarray, np.ndarray]:
    """Convert the measured base_link pose to the nominal TCP."""
    from scipy.spatial.transform import Rotation

    position, rotation = _pose(position, quaternion)
    return (
        position + rotation.apply(BASE_FROM_TCP_XYZ),
        (rotation * Rotation.from_matrix(BASE_FROM_TCP_ROTATION)).as_quat(),
    )


def native_from_tcp(position: Any, quaternion: Any) -> tuple[np.ndarray, np.ndarray]:
    """Convert a nominal TCP goal to the native base_link pose."""
    from scipy.spatial.transform import Rotation

    position, rotation = _pose(position, quaternion)
    rotation = rotation * Rotation.from_matrix(BASE_FROM_TCP_ROTATION).inv()
    return position - rotation.apply(BASE_FROM_TCP_XYZ), rotation.as_quat()
