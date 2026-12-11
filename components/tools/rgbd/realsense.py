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

"""Projection metadata from an active RLinf RealSense stream."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from rlinf.robotics.parts.cameras import RealSenseCamera


def realsense_color_intrinsics(camera: RealSenseCamera) -> dict[str, Any]:
    """Return the color-stream intrinsics of a connected RealSense camera."""
    from rlinf.robotics.parts.cameras import RealSenseCamera

    if not isinstance(camera, RealSenseCamera):
        raise TypeError(
            "camera projection metadata requires RLinf RealSenseCamera, "
            f"got {type(camera).__name__}"
        )

    import pyrealsense2 as rs

    intrinsics = (
        camera.profile.get_stream(rs.stream.color)
        .as_video_stream_profile()
        .get_intrinsics()
    )
    return {
        "width": int(intrinsics.width),
        "height": int(intrinsics.height),
        "fx": float(intrinsics.fx),
        "fy": float(intrinsics.fy),
        "ppx": float(intrinsics.ppx),
        "ppy": float(intrinsics.ppy),
        "distortion_model": str(intrinsics.model),
        "coeffs": [float(value) for value in intrinsics.coeffs],
    }
