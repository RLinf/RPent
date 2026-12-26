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

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from rpent.utils.image import infer_image_media_type, read_image_shape
from rpent.utils.image import png_shape as png_shape

if TYPE_CHECKING:
    from rpent.session import StepRecord

MAX_IMAGES = 8
MAX_IMAGE_BYTES = 16 * 1024 * 1024
ImageDeliveryPolicy = Literal["all", "primary", "none"]
IMAGE_DELIVERY_POLICIES: tuple[ImageDeliveryPolicy, ...] = (
    "all",
    "primary",
    "none",
)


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
    is_primary: bool = False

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
    is_primary: bool = False,
) -> tuple[bytes, CameraMetadata]:
    """Bind a loaded RGB image to its recorded step and optional aligned world map."""
    return data, CameraMetadata(
        camera=camera,
        step=record.step_idx,
        image_shape=read_image_shape(data),
        media_type=infer_image_media_type(data, fallback_name=artifact),
        artifact=artifact,
        world_artifact=world if world in record.artifacts else None,
        role=role,
        pixel_order="row_col" if world in record.artifacts else None,
        is_primary=is_primary,
    )


def validate_image_delivery(policy: str) -> ImageDeliveryPolicy:
    """Validate a toolkit post-action image delivery policy."""
    if policy not in IMAGE_DELIVERY_POLICIES:
        expected = ", ".join(IMAGE_DELIVERY_POLICIES)
        raise ValueError(f"image_delivery must be one of {expected}, got {policy!r}")
    return policy


def deliver_images(
    images: Iterable[tuple[bytes, CameraMetadata]],
    policy: ImageDeliveryPolicy,
) -> list[tuple[bytes, CameraMetadata]]:
    """Filter observation images according to ``policy``."""
    resolved = validate_image_delivery(policy)
    if resolved == "none":
        return []
    pairs = list(images)
    if resolved == "all" or not pairs:
        return pairs
    for pair in pairs:
        if pair[1].is_primary:
            return [pair]
    return pairs[:1]


def reconcile_delivered_image_data(
    data: Mapping[str, Any],
    original: Sequence[tuple[bytes, CameraMetadata]],
    delivered: Sequence[tuple[bytes, CameraMetadata]],
) -> dict[str, Any]:
    """Filter parallel ``images`` and ``image_block_order`` lists to match delivered blocks."""
    out = dict(data)
    total = len(original)
    if total == 0 or len(delivered) == total:
        return out
    kept_indices: list[int] = []
    search_from = 0
    for target in delivered:
        for idx in range(search_from, total):
            if original[idx] is target or original[idx] == target:
                kept_indices.append(idx)
                search_from = idx + 1
                break
    for key in ("images", "image_block_order"):
        value = out.get(key)
        if isinstance(value, list) and len(value) == total:
            out[key] = [value[i] for i in kept_indices]
    return out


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
        shape = read_image_shape(raw)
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
