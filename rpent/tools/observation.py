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

"""Camera identity and image selection shared by robot tools and planners."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from struct import unpack_from
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from rpent.session import StepRecord

MAX_IMAGES = 8
MAX_IMAGE_BYTES = 16 * 1024 * 1024


def infer_image_media_type(data: bytes, *, fallback_name: str | None = None) -> str:
    """Infer MIME media type from image header magic bytes or filename suffix."""
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "image/webp"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if fallback_name is not None:
        suffix = Path(fallback_name).suffix.lower()
        return {
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".gif": "image/gif",
            ".webp": "image/webp",
        }.get(suffix, "image/png")
    return "image/png"


def png_shape(data: bytes) -> tuple[int, int] | None:
    """Read [height, width] from the PNG header without decoding the raster."""
    if (
        len(data) >= 24
        and data.startswith(b"\x89PNG\r\n\x1a\n")
        and data[12:16] == b"IHDR"
    ):
        width, height = unpack_from(">II", data, 16)
        return height, width
    return None


@dataclass(frozen=True)
class CameraMetadata:
    """Describe one attached image. A world map must use this exact pixel grid."""

    camera: str | None
    step: int | None
    image_shape: tuple[int, int] | None
    media_type: str = "image/png"
    artifact: str | None = None
    world_artifact: str | None = None
    role: str | None = None
    pixel_order: Literal["row_col", "xy"] | None = None
    description: str = ""

    @property
    def has_label(self) -> bool:
        """Whether this image carries an explicit camera name or description."""
        return bool(self.camera or self.description)

    @property
    def label(self) -> str:
        """Describe the image next to its model input block."""
        fields: list[str] = []
        if self.description:
            fields.append(self.description)
        elif self.camera:
            fields.append(f"Current camera: {self.camera}")
        if self.artifact:
            fields.append(self.artifact)
        if self.role:
            fields.append(self.role)
        if self.step is not None:
            fields.append(f"step={self.step}")
        if self.image_shape:
            fields.append(f"image_shape={list(self.image_shape)}")
        if self.world_artifact:
            fields.append(f"world={self.world_artifact}")
        if self.pixel_order == "row_col":
            fields.append("pixels=[row,col]")
        elif self.pixel_order == "xy":
            fields.append("pixel_xy=[column,row]")
        return " ".join(fields)


def recorded_image(
    data: bytes,
    record: StepRecord,
    camera: str,
    artifact: str,
    *,
    world: str | None = None,
    role: str | None = None,
) -> tuple[bytes, CameraMetadata]:
    """Bind a loaded RGB image to its recorded step and optional aligned world map."""
    return data, CameraMetadata(
        camera=camera,
        step=record.step_idx,
        image_shape=png_shape(data),
        media_type=infer_image_media_type(data, fallback_name=artifact),
        artifact=artifact,
        world_artifact=world if world in record.artifacts else None,
        role=role,
        pixel_order="row_col" if world in record.artifacts else None,
    )


def legacy_images(
    data: Mapping[str, Any],
    images: list[bytes],
    step: int | None,
) -> Iterator[tuple[bytes, CameraMetadata]]:
    """Read only unambiguous ordered labels from older tool payloads."""
    entries = data.get("images")
    cameras = data.get("camera_images")
    if entries is None and isinstance(data.get("cameras"), list):
        entries = data["cameras"]
    if (not isinstance(entries, list) or not entries) and isinstance(cameras, Mapping):
        entries = list(cameras)
    if not isinstance(entries, list) or len(entries) != len(images):
        entries = [None] * len(images)
    for raw, entry in zip(images, entries, strict=True):
        meta = entry if isinstance(entry, Mapping) else {}
        camera = entry if isinstance(entry, str) else meta.get("camera")
        camera = camera.strip() if isinstance(camera, str) else ""
        camera = camera or None
        label = meta.get("label")
        robot_camera = meta.get("robot_camera")
        if isinstance(label, str) and label.strip():
            label = label.strip()
        else:
            label = ""
            if (
                camera
                and isinstance(robot_camera, str)
                and robot_camera
                and robot_camera != camera
            ):
                label = f"Current camera: {camera} ({robot_camera})"
        shape = png_shape(raw)
        if shape is None:
            height, width = meta.get("height"), meta.get("width")
            if type(height) is int and type(width) is int and min(height, width) > 0:
                shape = height, width
        raw_order = meta.get("pixel_order")
        pixel_order: Literal["row_col", "xy"] | None = (
            raw_order if raw_order in ("row_col", "xy") else None
        )
        yield (
            raw,
            CameraMetadata(
                camera,
                step,
                shape,
                infer_image_media_type(raw),
                artifact=meta.get("artifact")
                if isinstance(meta.get("artifact"), str)
                else None,
                role=meta.get("role") if isinstance(meta.get("role"), str) else None,
                description=label,
                pixel_order=pixel_order,
            ),
        )


def select_images(
    images: Iterable[tuple[bytes, CameraMetadata]],
    *,
    max_images: int = MAX_IMAGES,
    max_total_image_bytes: int = MAX_IMAGE_BYTES,
    prefix_only: bool = False,
) -> Iterator[tuple[bytes, CameraMetadata]]:
    """Keep pairs together. Python cells return a prefix, snapshots skip oversized images."""
    if max_images <= 0 or max_total_image_bytes <= 0:
        return
    for data, metadata in images:
        if not data:
            continue
        if len(data) > max_total_image_bytes:
            if prefix_only:
                break
            continue
        yield data, metadata
        max_total_image_bytes -= len(data)
        max_images -= 1
        if not max_images or not max_total_image_bytes:
            break
