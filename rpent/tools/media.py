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

"""Camera identity, image delivery policies, and image selection for tools."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from rpent.utils.image import (
    display_shape as display_shape,
)
from rpent.utils.image import (
    encode_display_png as encode_display_png,
)
from rpent.utils.image import infer_image_media_type, read_image_shape
from rpent.utils.image import png_shape as png_shape

if TYPE_CHECKING:
    from rpent.session import StepRecord
    from rpent.tools.robot.frame import CalibratedFrame

MAX_IMAGES = 8
MAX_IMAGE_BYTES = 16 * 1024 * 1024

ImageDeliveryPolicy = Literal["all", "primary_only", "tool_only", "none"]
ImageKind = Literal["observation_image", "tool_image"]
VALID_IMAGE_DELIVERY_POLICIES: tuple[ImageDeliveryPolicy, ...] = (
    "all",
    "primary_only",
    "tool_only",
    "none",
)

__all__ = [
    "MAX_IMAGES",
    "MAX_IMAGE_BYTES",
    "VALID_IMAGE_DELIVERY_POLICIES",
    "CameraMetadata",
    "ImageDeliveryPolicy",
    "ImageKind",
    "display_shape",
    "encode_display_png",
    "encode_frame_pair",
    "legacy_images",
    "png_shape",
    "reconcile_selected_image_data",
    "recorded_image",
    "select_images",
    "validate_image_delivery",
]


def validate_image_delivery(policy: str) -> ImageDeliveryPolicy:
    """Validate and return an :data:`ImageDeliveryPolicy` literal."""
    if not isinstance(policy, str) or policy not in VALID_IMAGE_DELIVERY_POLICIES:
        allowed = ", ".join(VALID_IMAGE_DELIVERY_POLICIES)
        raise ValueError(f"image_delivery must be one of ({allowed}), got {policy!r}")
    return policy  # type: ignore[return-value]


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
    kind: ImageKind = "observation_image"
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


def encode_frame_pair(
    camera_name: str,
    frame: CalibratedFrame,
    *,
    step: int,
    display_size: int | None = None,
) -> tuple[bytes, CameraMetadata]:
    """Encode one calibrated frame to PNG bytes paired with complete ``CameraMetadata``."""
    if display_size is None:
        raw = frame.png_bytes()
        shape = frame.image_shape
    else:
        raw = encode_display_png(frame.rgb, max_size=display_size)
        shape = display_shape(frame.image_shape, display_size)
    meta = CameraMetadata(
        camera=camera_name,
        step=step,
        image_shape=shape,
        media_type="image/png",
        artifact=frame.source_refs.get("rgb"),
        world_artifact=frame.source_refs.get("world_xyz"),
        role=frame.role,
        pixel_order="row_col" if frame.has_3d else None,
        is_primary=frame.is_primary,
        kind="observation_image",
    )
    return raw, meta


def recorded_image(
    data: bytes,
    record: StepRecord,
    camera: str,
    artifact: str,
    *,
    world: str | None = None,
    role: str | None = None,
    kind: ImageKind = "observation_image",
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
        kind=kind,
        is_primary=is_primary or role == "primary",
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
        shape = read_image_shape(raw)
        if shape is None:
            height, width = meta.get("height"), meta.get("width")
            if type(height) is int and type(width) is int and min(height, width) > 0:
                shape = height, width
        raw_order = meta.get("pixel_order")
        pixel_order: Literal["row_col", "xy"] | None = (
            raw_order if raw_order in ("row_col", "xy") else None
        )
        role = meta.get("role") if isinstance(meta.get("role"), str) else None
        raw_kind = meta.get("kind")
        kind: ImageKind = (
            raw_kind
            if raw_kind in ("observation_image", "tool_image")
            else "observation_image"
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
                role=role,
                description=label,
                pixel_order=pixel_order,
                kind=kind,
                is_primary=bool(meta.get("is_primary")) or role == "primary",
            ),
        )


def _delivered_indices(
    metadata: Sequence[CameraMetadata],
    policy: ImageDeliveryPolicy,
) -> list[int]:
    """Return the indices of images retained under ``policy``.

    - ``"all"``: keep all observation and tool images.
    - ``"primary_only"``: keep primary observation image(s) (falling back to
      the first observation image when none is marked primary) plus all tool images.
    - ``"tool_only"``: drop observation images while keeping tool images.
    - ``"none"``: drop all images (both observation and tool images).
    """
    if policy == "all":
        return list(range(len(metadata)))
    if policy == "none":
        return []

    obs_indices = [
        idx for idx, meta in enumerate(metadata) if meta.kind == "observation_image"
    ]
    if policy == "tool_only":
        kept_obs: set[int] = set()
    else:
        primary_obs = [
            idx
            for idx in obs_indices
            if metadata[idx].is_primary or metadata[idx].role == "primary"
        ]
        if primary_obs:
            kept_obs = set(primary_obs)
        elif obs_indices:
            kept_obs = {obs_indices[0]}
        else:
            kept_obs = set()

    return [
        idx
        for idx, meta in enumerate(metadata)
        if meta.kind == "tool_image" or idx in kept_obs
    ]


def reconcile_selected_image_data(
    data: Mapping[str, Any],
    metadata: Sequence[CameraMetadata],
    kept_indices: Sequence[int],
) -> dict[str, Any]:
    """Update ``data`` so listed image/camera entries match ``kept_indices``."""
    updated = dict(data)
    if len(kept_indices) == len(metadata) and list(kept_indices) == list(
        range(len(metadata))
    ):
        return updated
    kept_set = set(kept_indices)
    obs_indices = [
        idx for idx, meta in enumerate(metadata) if meta.kind == "observation_image"
    ]
    kept_obs_positions = [
        pos for pos, orig_idx in enumerate(obs_indices) if orig_idx in kept_set
    ]
    kept_obs_cameras = {
        metadata[idx].camera
        for idx in kept_indices
        if metadata[idx].camera is not None
        and metadata[idx].kind == "observation_image"
    }
    images_entry = updated.get("images")
    if isinstance(images_entry, list):
        if len(images_entry) == len(metadata):
            updated["images"] = [images_entry[idx] for idx in kept_indices]
        elif obs_indices and len(images_entry) == len(obs_indices):
            updated["images"] = [images_entry[pos] for pos in kept_obs_positions]
    camera_images = updated.get("camera_images")
    if isinstance(camera_images, Mapping):
        updated["camera_images"] = {
            cam: val for cam, val in camera_images.items() if cam in kept_obs_cameras
        }
    had_obs_images = bool(obs_indices)
    cameras_entry = updated.get("cameras")
    if (
        had_obs_images
        and isinstance(cameras_entry, list)
        and all(isinstance(cam, str) for cam in cameras_entry)
    ):
        updated["cameras"] = [cam for cam in cameras_entry if cam in kept_obs_cameras]
    block_order = updated.get("image_block_order")
    if isinstance(block_order, list):
        if len(block_order) == len(metadata):
            updated["image_block_order"] = [block_order[idx] for idx in kept_indices]
        elif obs_indices and len(block_order) == len(obs_indices):
            updated["image_block_order"] = [
                block_order[pos] for pos in kept_obs_positions
            ]
    obs_entry = updated.get("observation")
    if isinstance(obs_entry, Mapping):
        updated["observation"] = reconcile_selected_image_data(
            obs_entry, metadata, kept_indices
        )
    return updated


def _select_image_indices(
    images: Sequence[tuple[bytes, CameraMetadata]],
    *,
    max_images: int = MAX_IMAGES,
    max_total_image_bytes: int = MAX_IMAGE_BYTES,
    prefix_only: bool = False,
) -> list[int]:
    """Return indices of pairs kept under count and byte budgets."""
    if max_images <= 0 or max_total_image_bytes <= 0:
        return []
    kept: list[int] = []
    remaining_bytes = max_total_image_bytes
    remaining_count = max_images
    for idx, (data, _metadata) in enumerate(images):
        if not data:
            continue
        if len(data) > remaining_bytes:
            if prefix_only:
                break
            continue
        kept.append(idx)
        remaining_bytes -= len(data)
        remaining_count -= 1
        if not remaining_count or not remaining_bytes:
            break
    return kept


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
