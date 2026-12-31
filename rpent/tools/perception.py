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

"""Zero-heavy-dependency RGB-D perception tools (``back_project`` and ``segment``)."""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Annotated, Any, Protocol, runtime_checkable
from uuid import uuid4

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    ValidationError,
    model_validator,
)

from rpent.spatial.projection import map_box, map_pixel
from rpent.tools.base import Tool, ToolResult, ToolValidationError, tool
from rpent.tools.execution import ToolCancelled
from rpent.tools.media import (
    CameraMetadata,
    display_shape,
    png_shape,
)
from rpent.tools.protocol import BaseToolProvider
from rpent.tools.robot.capabilities import (
    MaskStore,
    ObservationProvider,
    SnapshotStore,
)
from rpent.tools.robot.frame import CalibratedFrame, _is_int
from rpent.utils.image import encode_png_bytes

if TYPE_CHECKING:
    from rpent.session import EnvState
    from rpent.spatial.calibration import Coordinates

__all__ = [
    "MIN_REGION_POINTS",
    "BatchSegmenter",
    "ImageSelection",
    "Index",
    "MultiViewObservationProvider",
    "PerceptionToolProvider",
    "SegmentResult",
    "SegmentTool",
    "Segmenter",
    "Size",
    "back_project",
    "measure_selection",
    "recorded_observation",
]

MIN_REGION_POINTS = 8


@runtime_checkable
class _MultiResolutionProvider(ObservationProvider, Protocol):
    def get_observation_at_shape(
        self, *, camera: str, step: int, image_shape: list[int]
    ) -> CalibratedFrame: ...


def _check_raster(
    image_shape: list[int],
    obs: CalibratedFrame,
    *,
    display_size: int | None = None,
) -> None:
    h, w = image_shape
    nh, nw = obs.image_shape
    if h * nw == w * nh:
        return
    if display_size is not None and (h, w) == display_shape((nh, nw), display_size):
        return
    raise ValueError(
        "Selection must use the full calibrated image at its original aspect ratio."
    )


def recorded_observation(
    provider: ObservationProvider,
    *,
    camera: str,
    step: int,
    image_shape: list[int] | None = None,
    display_size: int | None = None,
) -> CalibratedFrame:
    """Resolve one recorded view and check its identity before using any pixels."""
    if not _is_int(step) or step < -1:
        raise ValueError(f"Expected -1 or a recorded step, got {step!r}.")
    step = int(step)
    if image_shape is not None and isinstance(provider, _MultiResolutionProvider):
        obs = provider.get_observation_at_shape(
            camera=camera, step=step, image_shape=image_shape
        )
    else:
        obs = provider.get_observation(camera=camera, step=step)
    if (
        not isinstance(obs, CalibratedFrame)
        or obs.camera != camera
        or (step >= 0 and obs.step != step)
    ):
        raise ValueError("Provider returned a different camera or step.")
    if image_shape is not None:
        _check_raster(image_shape, obs, display_size=display_size)
    return obs


class MultiViewObservationProvider(ObservationProvider, Protocol):
    """Optionally enumerate additional calibrated snapshots; acquisition belongs to the caller."""

    def additional_observations(
        self, primary: CalibratedFrame
    ) -> Iterable[CalibratedFrame]:
        """Yield other actual cameras in the same metric frame and identify their recorded step."""
        ...


Index = Annotated[int, Field(strict=True, ge=0)]
Size = Annotated[int, Field(strict=True, gt=0)]


def _validate_pixel_box_and_height(
    *,
    image_shape: list[int] | None,
    points_rc: list[list[int]] | None,
    box_rc: list[int] | None,
    height_m: list[float | None] | None,
    require_image_shape: bool,
) -> None:
    if require_image_shape:
        if image_shape is None:
            raise ValueError("image_shape is required with points_rc or box_rc.")
        h, w = image_shape
        for i, (r, c) in enumerate(points_rc or ()):
            if r >= h or c >= w:
                raise ValueError(
                    f"Pixel [{r}, {c}] at index {i} exceeds image_shape [{h}, {w}]. "
                    f"Choose rows 0..{h - 1} and columns 0..{w - 1} on the same "
                    "image used to declare image_shape."
                )
        if box_rc:
            r0, c0, r1, c1 = box_rc
            if not (r0 < r1 <= h and c0 < c1 <= w):
                raise ValueError(
                    f"box_rc={box_rc} is invalid for image_shape [{h}, {w}]. "
                    f"Use 0 <= top < bottom <= {h} and 0 <= left < right <= {w}. "
                    "Select the visible box on the same image used to declare image_shape."
                )
    if height_m is not None:
        low, high = height_m
        if low is not None and high is not None and low > high:
            raise ValueError(
                "height_m is [low, high] in metres and requires low <= high."
            )


class _PixelOrBoxSelection(BaseModel):
    """Native or resized full-frame pixels or a half-open box."""

    model_config = ConfigDict(extra="forbid")
    image_shape: Annotated[
        list[Size],
        Field(
            min_length=2,
            max_length=2,
            description="Height and width of the image used to select points_rc or box_rc.",
        ),
    ]
    points_rc: (
        Annotated[
            list[Annotated[list[Index], Field(min_length=2, max_length=2)]],
            Field(min_length=1, max_length=16),
        ]
        | None
    ) = None
    box_rc: Annotated[list[Index], Field(min_length=4, max_length=4)] | None = None
    height_m: (
        Annotated[list[FiniteFloat | None], Field(min_length=2, max_length=2)] | None
    ) = None

    @model_validator(mode="after")
    def check_extent(self) -> _PixelOrBoxSelection:
        if (self.points_rc is None) == (self.box_rc is None):
            raise ValueError("Supply either points_rc or box_rc, not both.")
        _validate_pixel_box_and_height(
            image_shape=self.image_shape,
            points_rc=self.points_rc,
            box_rc=self.box_rc,
            height_m=self.height_m,
            require_image_shape=True,
        )
        return self


class ImageSelection(BaseModel):
    """Native or resized full-frame pixels, a half-open box, or a stored ``mask_id``."""

    model_config = ConfigDict(extra="forbid")
    image_shape: (
        Annotated[
            list[Size],
            Field(
                min_length=2,
                max_length=2,
                description="Height and width of the image used to select points_rc or box_rc.",
            ),
        ]
        | None
    ) = None
    points_rc: (
        Annotated[
            list[Annotated[list[Index], Field(min_length=2, max_length=2)]],
            Field(min_length=1, max_length=16),
        ]
        | None
    ) = None
    box_rc: Annotated[list[Index], Field(min_length=4, max_length=4)] | None = None
    mask_id: (
        Annotated[
            str,
            Field(
                min_length=1,
                max_length=256,
                description="Mask ID returned by segment for the same camera and step.",
            ),
        ]
        | None
    ) = None
    height_m: (
        Annotated[list[FiniteFloat | None], Field(min_length=2, max_length=2)] | None
    ) = None

    @model_validator(mode="after")
    def check_extent(self) -> ImageSelection:
        if self.mask_id is not None and not self.mask_id.strip():
            raise ValueError("mask_id must be a non-empty string.")
        selected_kinds = sum(
            item is not None for item in (self.points_rc, self.box_rc, self.mask_id)
        )
        if selected_kinds != 1:
            raise ValueError("Supply exactly one of points_rc, box_rc, or mask_id.")
        _validate_pixel_box_and_height(
            image_shape=self.image_shape,
            points_rc=self.points_rc,
            box_rc=self.box_rc,
            height_m=self.height_m,
            require_image_shape=self.mask_id is None,
        )
        return self

    def native(
        self,
        obs: CalibratedFrame,
        *,
        display_size: int | None = None,
    ) -> tuple[list[tuple[int, int]], tuple[int, int, int, int] | None]:
        """Map pixel centers and half-open boxes to the measured raster."""
        if self.mask_id is not None:
            raise ValueError(
                "native() applies to points_rc or box_rc selections, not mask_id."
            )
        assert self.image_shape is not None
        nh, nw = obs.image_shape
        _check_raster(self.image_shape, obs, display_size=display_size)
        if self.points_rc is not None:
            return [
                map_pixel(point, self.image_shape, (nh, nw)) for point in self.points_rc
            ], None
        assert self.box_rc is not None
        return [], map_box(self.box_rc, self.image_shape, (nh, nw))


def _region_summary(points: np.ndarray) -> dict[str, Any]:
    if len(points) < 8:
        return {
            "status": "need_observation",
            "reason": "insufficient_valid_surface_samples",
        }
    # Report a real observed point. A midpoint can land inside an empty cavity.
    center = np.median(points, axis=0)
    surface = points[np.argmin(np.sum((points - center) ** 2, axis=1))]
    return {
        "status": "sampled",
        "surface_xyz": surface.tolist(),
        "visible_bounds_xyz": [
            points.min(axis=0).tolist(),
            points.max(axis=0).tolist(),
        ],
        "n_valid": len(points),
    }


def _filter_heights(
    points: np.ndarray,
    obs: CalibratedFrame,
    height_m: list[float | None],
    *,
    coordinates: Coordinates | None = None,
) -> tuple[np.ndarray, int]:
    if coordinates is not None:
        up = (
            np.array([0.0, 0.0, 1.0], dtype=np.float64)
            if obs.up_direction is None
            else coordinates.rotation.T @ obs.up_direction
        )
    else:
        if obs.up_direction is None:
            raise ValueError("A height interval requires the provider's up direction.")
        up = obs.up_direction
    low, high = height_m
    heights = points @ up
    keep = (heights >= (-np.inf if low is None else low)) & (
        heights <= (np.inf if high is None else high)
    )
    return keep, int((~keep).sum())


def _summarize_filtered_region(
    samples: np.ndarray,
    obs: CalibratedFrame,
    height_m: list[float | None] | None,
    result: dict[str, Any],
    *,
    coordinates: Coordinates | None = None,
) -> None:
    """Apply optional ``height_m`` filtering and populate region summary fields."""
    if coordinates is not None and len(samples):
        samples = coordinates.points(samples)
    if height_m is not None:
        keep, n_filtered = _filter_heights(
            samples, obs, height_m, coordinates=coordinates
        )
        result.update(height_m=height_m, n_height_filtered=n_filtered)
        samples = samples[keep]
    summary = _region_summary(samples)
    if (
        summary["status"] == "need_observation"
        and result.get("n_height_filtered")
        and len(samples) == 0
    ):
        summary["reason"] = "no_selected_points_in_height_interval"
    result.update(summary)


def measure_selection(
    obs: CalibratedFrame,
    selection: ImageSelection,
    *,
    mask: np.ndarray | None = None,
    coordinates: Coordinates | None = None,
    display_size: int | None = None,
) -> dict[str, Any]:
    """Read depth samples at selected pixels, a box, or a resolved ``mask_id``."""
    if selection.mask_id is not None:
        if mask is None:
            raise ValueError(
                "Measuring a mask_id selection requires the resolved boolean mask."
            )
        if selection.image_shape is not None:
            _check_raster(selection.image_shape, obs, display_size=display_size)
        samples = obs.sample_mask(mask)
        result: dict[str, Any] = {
            "definition": "selected_surface_only",
            "evidence_status": "identity_unchecked",
            "image_shape": list(obs.image_shape),
            "selection_image_shape": (
                list(obs.image_shape)
                if selection.image_shape is None
                else selection.image_shape
            ),
            "world_frame_id": obs.world_frame_id,
            "step": obs.step,
            "camera": obs.camera,
            "units": "m",
            "mask_id": selection.mask_id,
            "n_mask_pixels": int(np.asarray(mask, dtype=bool).sum()),
        }
        if coordinates is not None:
            result["frame_version"] = coordinates.version
        _summarize_filtered_region(
            samples, obs, selection.height_m, result, coordinates=coordinates
        )
        return result

    if mask is not None:
        raise ValueError("Pass mask only when selection.mask_id is set.")
    points, box = selection.native(obs, display_size=display_size)
    result = {
        "definition": "selected_surface_only",
        "evidence_status": "identity_unchecked",
        "image_shape": list(obs.image_shape),
        "selection_image_shape": selection.image_shape,
        "world_frame_id": obs.world_frame_id,
        "step": obs.step,
        "camera": obs.camera,
        "units": "m",
    }
    if coordinates is not None:
        result["frame_version"] = coordinates.version
    if box is not None:
        samples = obs.sample_box(*box)
        _summarize_filtered_region(
            samples, obs, selection.height_m, result, coordinates=coordinates
        )
        result["box_rc"] = list(box)
        return result

    rows, cols = np.asarray(points).T
    samples, valid = obs.sample_pixels(rows, cols)
    if coordinates is not None and valid.any():
        samples = samples.copy()
        samples[valid] = coordinates.points(samples[valid])
    if selection.height_m is not None:
        keep, n_filtered = _filter_heights(
            samples[valid], obs, selection.height_m, coordinates=coordinates
        )
        result.update(height_m=selection.height_m, n_height_filtered=n_filtered)
        # Preserve the positions of invalid and filtered pixels in point batches.
        within_height = np.zeros_like(valid)
        within_height[valid] = keep
        valid = within_height
    result["points_rc"] = [list(p) for p in points]
    result["samples_xyz"] = [
        sample.tolist() if ok else None for sample, ok in zip(samples, valid)
    ]
    if valid.any():
        result["status"] = "sampled"
    else:
        result.update(
            status="need_observation",
            reason="no_selected_points_in_height_interval"
            if result.get("n_height_filtered")
            else "no_valid_3d_at_selected_pixels",
        )
    return result


@tool(
    readonly=True,
    parallel_batchable=True,
    exclude=("observations", "coordinates", "display_size"),
)
def back_project(
    camera: Annotated[str, Field(min_length=1, max_length=128)],
    selection: ImageSelection,
    step: Annotated[int, Field(ge=-1)] = -1,
    *,
    observations: ObservationProvider,
    coordinates: Callable[[], Coordinates | None] | None = None,
    display_size: int | None = None,
) -> ToolResult:
    """Read metric surface coordinates at known pixels, a box, or a stored mask without model inference.

    Supply exactly one of points_rc (up to 16 row,col pairs in order), a
    half-open box_rc [top,left,bottom,right], or mask_id (returned by segment).
    Set image_shape to the full-frame image's [height,width] for points_rc or
    box_rc; mask_id already uses native pixels and may omit image_shape.
    Coordinates lie inside the declared image. The exclusive bottom and right
    may equal its height and width. For any selection, height_m [low,high]
    filters the world coordinate along the unit up axis in metres from the
    frame origin. A filtered or invalid point keeps its slot as null.
    Returned pixel indices and image_shape refer to the native image.
    The result describes sampled surfaces. Confirm the intended object in the
    current images before using its coordinates.
    """
    try:
        selection = ImageSelection.model_validate(selection)
        resolved_mask: np.ndarray | None = None
        if selection.mask_id is not None:
            if not isinstance(observations, MaskStore):
                raise ValueError(
                    "mask_id selection is not supported by this observation provider."
                )
            if not _is_int(step) or step < -1:
                raise ValueError(f"Expected -1 or a recorded step, got {step!r}.")
            stored = observations.get_mask(selection.mask_id)
            if stored is None:
                raise LookupError(f"Unknown mask_id: {selection.mask_id!r}.")
            if stored.camera != camera:
                raise ValueError(
                    f"mask_id {selection.mask_id!r} belongs to camera "
                    f"{stored.camera!r}, not {camera!r}."
                )
            step_i = int(step)
            target_step: int | None
            if step_i >= 0:
                target_step = step_i
            elif isinstance(observations, SnapshotStore):
                target_step = observations.latest_step_index()
            else:
                target_step = None
            if target_step is not None and target_step != stored.step:
                raise ValueError(
                    f"mask_id {selection.mask_id!r} belongs to step {stored.step}, "
                    f"not step {target_step}."
                )
            mask_arr = np.asarray(stored.mask)
            fetch_shape = (
                list(mask_arr.shape)
                if isinstance(observations, _MultiResolutionProvider)
                and mask_arr.ndim == 2
                and min(mask_arr.shape) > 0
                else None
            )
            observation = recorded_observation(
                observations,
                camera=camera,
                step=stored.step if target_step == stored.step else step_i,
                image_shape=fetch_shape,
                display_size=display_size,
            )
            if observation.step != stored.step:
                raise ValueError(
                    f"mask_id {selection.mask_id!r} belongs to step {stored.step}, "
                    f"not step {observation.step}."
                )
            resolved_mask = stored.mask
        else:
            observation = recorded_observation(
                observations,
                camera=camera,
                step=step,
                image_shape=selection.image_shape,
                display_size=display_size,
            )
        coords = None if coordinates is None else coordinates()
        data = measure_selection(
            observation,
            selection,
            mask=resolved_mask,
            coordinates=coords,
            display_size=display_size,
        )
    except (ValueError, LookupError, OSError, RuntimeError) as exc:
        return ToolResult(data={"status": "error", "error": str(exc)})
    return ToolResult(data=data)


class SegmentResult(Protocol):
    """Typed mask result returned by :class:`Segmenter` and :class:`BatchSegmenter`."""

    found: bool
    mask: Any
    score: float | None
    reason: str | None
    box: list[float] | None


class Segmenter(Protocol):
    """Produce masks using text or a positive row/column point prompt."""

    def segment(
        self,
        image: bytes,
        *,
        text_prompt: str | None = None,
        point: list[int] | None = None,
        min_score: float = 0.2,
    ) -> SegmentResult:
        """Return a mask at the supplied RGB resolution, or no candidate."""
        ...


@runtime_checkable
class BatchSegmenter(Segmenter, Protocol):
    """Optional batch text segmentation interface implemented by ``Sam3Client``."""

    def segment_texts(
        self,
        image: bytes,
        prompts: list[str],
        *,
        min_score: float = 0.2,
    ) -> list[SegmentResult]:
        """Return one mask result per text prompt on a single frame."""
        ...


_BatchKey = tuple[str, int, float]
_REPRODUCIBLE_ERROR_TYPES = (ValueError, LookupError, OSError, RuntimeError)


@dataclass
class _TextBatchBucket:
    """Shared lazy execution state for coalesced text prompts on one view."""

    prompts: tuple[str, ...]
    lock: threading.Lock = field(default_factory=threading.Lock)
    image: bytes | None = None
    results: dict[str, Any] | None = None
    error_type: type[Exception] | None = None
    error_message: str | None = None

    def raise_cached_error(self) -> None:
        if self.error_type is None:
            return
        message = self.error_message or ""
        if self.error_type in _REPRODUCIBLE_ERROR_TYPES:
            raise self.error_type(message)
        raise RuntimeError(message)


def _encode_overlay_png(overlay: np.ndarray) -> bytes:
    return encode_png_bytes(overlay, compress_level=1)


def _render_mask_overlay(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Composite a translucent red mask highlight over ``rgb``."""
    overlay = rgb.copy()
    red = np.zeros_like(overlay)
    red[..., 0] = 255
    overlay[mask] = (0.55 * overlay[mask] + 0.45 * red[mask]).astype(np.uint8)
    return overlay


_SEGMENT_DESCRIPTION_WITHOUT_MASKS = (
    "Get a candidate mask overlay, detection score and optional world median "
    "from a recorded camera frame.\n\n"
    "Supply text, one positive point [row,col], or both. With both, the top "
    "text mask must cover the point. Give the shape of the image where the "
    "point was selected. Text alone can omit image_shape. Confirm the intended "
    "object before using a candidate's coordinates."
)


def _make_back_project_without_masks(
    observations: ObservationProvider,
    *,
    coordinates: Callable[[], Coordinates | None] | None = None,
    display_size: int | None = None,
) -> Tool:
    @tool(name="back_project", readonly=True, parallel_batchable=True)
    def _back_project(
        camera: Annotated[str, Field(min_length=1, max_length=128)],
        selection: _PixelOrBoxSelection,
        step: Annotated[int, Field(ge=-1)] = -1,
    ) -> ToolResult:
        """Read metric surface coordinates at known pixels without model inference.

        Set image_shape to the full-frame image's [height,width]. Supply either
        points_rc (up to 16 row,col pairs in order) or a half-open box_rc
        [top,left,bottom,right]. Coordinates lie inside the declared image. The
        exclusive bottom and right may equal its height and width. For any
        selection, height_m [low,high] filters the world coordinate along the
        unit up axis in metres from the frame origin. A filtered or invalid point
        keeps its slot as null. Returned pixel indices and image_shape refer to
        the native image. The result describes sampled surfaces. Confirm the
        intended object in the current images before using its coordinates.
        """
        return back_project(
            camera=camera,
            selection=selection.model_dump(exclude_none=True)
            if isinstance(selection, BaseModel)
            else selection,
            step=step,
            observations=observations,
            coordinates=coordinates,
            display_size=display_size,
        )

    return _back_project


class _SegmentBatchMixin:
    """Shared concurrent text-query coalescing for segmenter-backed providers."""

    _segmenter: Segmenter | None
    _lock: threading.Lock
    _batch_scopes: list[dict[_BatchKey, _TextBatchBucket]]

    @contextmanager
    def _activate_text_buckets(
        self, groups: Mapping[_BatchKey, Sequence[str]], *, max_batch: int | None = None
    ) -> Iterator[None]:
        can_batch = isinstance(self._segmenter, BatchSegmenter)
        buckets: dict[_BatchKey, _TextBatchBucket] = {}
        for key, prompts in groups.items():
            if len(prompts) < 2 or (max_batch is not None and len(prompts) > max_batch):
                continue
            unique = tuple(dict.fromkeys(prompts))
            if len(unique) == 1 or can_batch:
                buckets[key] = _TextBatchBucket(prompts=unique)
        if not buckets:
            yield
            return
        with self._lock:
            self._batch_scopes.append(buckets)
        try:
            yield
        finally:
            with self._lock:
                for idx in range(len(self._batch_scopes) - 1, -1, -1):
                    if self._batch_scopes[idx] is buckets:
                        del self._batch_scopes[idx]
                        break

    def _lookup_bucket(
        self, batch_key: _BatchKey, prompt: str
    ) -> _TextBatchBucket | None:
        with self._lock:
            for scope in reversed(self._batch_scopes):
                bucket = scope.get(batch_key)
                if bucket is not None and prompt in bucket.prompts:
                    return bucket
            return None

    def _run_segmenter(
        self,
        image: bytes,
        *,
        prompt: str | None,
        point: list[int] | None,
        min_score: float,
        batch_key: _BatchKey | None,
    ) -> Any:
        assert self._segmenter is not None
        if prompt is not None and batch_key is not None:
            bucket = self._lookup_bucket(batch_key, prompt)
            if bucket is not None:
                with bucket.lock:
                    if bucket.image is not None and bucket.image != image:
                        bucket = None
                    else:
                        if bucket.results is None and bucket.error_type is None:
                            bucket.image = image
                            try:
                                if len(bucket.prompts) == 1:
                                    single = self._segmenter.segment(
                                        image,
                                        text_prompt=bucket.prompts[0],
                                        point=None,
                                        min_score=min_score,
                                    )
                                    bucket.results = {bucket.prompts[0]: single}
                                else:
                                    assert isinstance(self._segmenter, BatchSegmenter)
                                    batch_results = self._segmenter.segment_texts(
                                        image, list(bucket.prompts), min_score=min_score
                                    )
                                    if len(batch_results) != len(bucket.prompts):
                                        raise RuntimeError(
                                            "Segmenter returned the wrong number of masks: "
                                            f"expected {len(bucket.prompts)}, got {len(batch_results)}"
                                        )
                                    bucket.results = dict(
                                        zip(bucket.prompts, batch_results, strict=True)
                                    )
                            except _REPRODUCIBLE_ERROR_TYPES as exc:
                                bucket.error_type = next(
                                    base
                                    for base in _REPRODUCIBLE_ERROR_TYPES
                                    if isinstance(exc, base)
                                )
                                bucket.error_message = str(exc)
                            except BaseException:
                                bucket.image = None
                                raise
                        bucket.raise_cached_error()
                        assert bucket.results is not None
                        return bucket.results[prompt]
        return self._segmenter.segment(
            image,
            text_prompt=prompt,
            point=None if prompt else point,
            min_score=min_score,
        )


class PerceptionToolProvider(_SegmentBatchMixin, BaseToolProvider):
    """Unified RGB-D perception provider exposing ``back_project`` and optional ``segment``.

    Uses zero heavy imaging dependencies (pure NumPy + :mod:`rpent.utils.image`)
    and supports batched text queries via :class:`BatchSegmenter`.
    """

    def __init__(
        self,
        observations: ObservationProvider,
        *,
        segmenter: Segmenter | None = None,
        state: EnvState | None = None,
        render_overlay: bool = True,
        coordinates: Callable[[], Coordinates | None] | None = None,
        display_size: int | None = None,
    ) -> None:
        super().__init__("perception")
        self._observations = observations
        self._state = state
        self._namespace = uuid4().hex[:12]
        self._segmenter = segmenter
        self._render_overlay = render_overlay
        self._coordinates = coordinates
        self._display_size = display_size
        self._lock = threading.Lock()
        self._index = 0
        self._batch_scopes: list[dict[_BatchKey, _TextBatchBucket]] = []
        self.service_errors: list[dict[str, Any]] = []

    def tools(self) -> Sequence[Tool]:
        """Return ``back_project``, plus ``segment`` when a segmenter is provided."""
        from functools import partial

        supports_masks = isinstance(self._observations, MaskStore)
        back_project_tool = (
            back_project.with_handler(
                partial(
                    back_project,
                    observations=self._observations,
                    coordinates=self._coordinates,
                    display_size=self._display_size,
                )
            )
            if supports_masks
            else _make_back_project_without_masks(
                self._observations,
                coordinates=self._coordinates,
                display_size=self._display_size,
            )
        )
        items: list[Tool] = [back_project_tool]
        if self._segmenter is not None:
            items.append(
                self.segment
                if supports_masks
                else self.segment.wrap(description=_SEGMENT_DESCRIPTION_WITHOUT_MASKS)
            )
        return tuple(items)

    def readonly_batch_scope(
        self, calls: Sequence[tuple[str, Mapping[str, Any]]]
    ) -> AbstractContextManager[None]:
        """Coalesce text ``segment`` calls when invoked inside ``Toolkit.execute_readonly_batch``."""
        return self.batch_text_queries(calls)

    @contextmanager
    def batch_text_queries(
        self,
        calls: Sequence[tuple[str, Mapping[str, Any]]],
        *,
        tool_name: str = "segment",
    ) -> Iterator[None]:
        """Coalesce valid text ``segment`` calls targeting the same view into one RPC.

        Applies across threads executing concurrently inside the context (such as
        a ``ThreadPoolExecutor``). Calls are grouped by exact ``(camera, step,
        min_score)`` tuple; two or more distinct prompts use ``segment_texts``
        when supported by the segmenter, and duplicate identical prompts share
        one call. Calls with invalid arguments are excluded before batching.
        """
        if self._segmenter is None:
            yield
            return
        groups: dict[_BatchKey, list[str]] = {}
        for name, args in calls:
            if name != tool_name or not isinstance(args, Mapping):
                continue
            try:
                validated = self.segment.validated_kwargs(args)
            except ToolValidationError:
                continue
            prompt = str(validated.get("prompt", "")).strip()
            if not prompt:
                continue
            point = validated.get("point")
            if point is not None:
                image_shape = validated.get("image_shape")
                if image_shape is None:
                    continue
                try:
                    ImageSelection(image_shape=image_shape, points_rc=[point])
                except ValidationError:
                    continue
            camera = str(validated["camera"])
            step = int(validated.get("step", -1))
            min_score = float(validated.get("min_score", 0.2))
            groups.setdefault((camera, step, min_score), []).append(prompt)

        with self._activate_text_buckets(groups):
            yield

    @tool(readonly=True, parallel_batchable=True)
    def segment(
        self,
        camera: Annotated[str, Field(min_length=1, max_length=128)],
        prompt: Annotated[str, Field(max_length=1024)] = "",
        step: Annotated[int, Field(ge=-1)] = -1,
        point: Annotated[list[Index], Field(min_length=2, max_length=2)] | None = None,
        image_shape: Annotated[list[Size], Field(min_length=2, max_length=2)]
        | None = None,
        min_score: Annotated[float, Field(ge=0, le=1)] = 0.2,
    ) -> ToolResult:
        """Get a candidate mask, mask_id, overlay, detection score and optional world median from a recorded camera frame.

        Supply text, one positive point [row,col], or both. With both, the
        top text mask must cover the point. Give the shape of the image where
        the point was selected. Text alone can omit image_shape. Pass the
        returned mask_id to back_project to sample surfaces or filter by
        height_m. Confirm the intended object before using a candidate's
        coordinates.
        """
        try:
            prompt = prompt.strip()
            if not prompt and point is None:
                raise ValueError(
                    "Supply a text prompt, a positive point [row,col], or both."
                )
            if point is not None and image_shape is None:
                raise ValueError(
                    "Give the image_shape of the image where the point was selected."
                )
            resolved_step = (
                self._state.get(step).step_idx if self._state is not None else step
            )
            observation = recorded_observation(
                self._observations,
                camera=camera,
                step=resolved_step,
                image_shape=image_shape,
                display_size=self._display_size,
            )
            return self._segment_observation(
                observation,
                observation.png_bytes(),
                tag=self._namespace,
                prompt=prompt or None,
                point=point,
                image_shape=image_shape,
                min_score=min_score,
                summarize=True,
                prefix="segment",
                batch_key=(camera, int(step), float(min_score)),
                register_in_store=True,
            )
        except (ValueError, LookupError, OSError, RuntimeError) as exc:
            return ToolResult(
                data={
                    "status": "error",
                    "error": exc.errors(include_input=False)[0]["msg"]
                    if isinstance(exc, ValidationError)
                    else str(exc),
                    "camera": camera,
                    "step": step,
                }
            )

    def segment_observation(
        self,
        observation: CalibratedFrame,
        image: bytes,
        *,
        tag: str,
        prompt: str | None = None,
        point: list[int] | None = None,
        image_shape: list[int] | None = None,
        min_score: float = 0.2,
        summarize: bool = False,
        prefix: str = "geometry_segment",
    ) -> ToolResult:
        """Segment a pinned snapshot and optionally save the mask with its source identity.

        ``prefix`` names the saved record, mask, and overlay, keeping the public
        tool's ``segment_*`` records separate from intermediate geometry masks.
        """
        return self._segment_observation(
            observation,
            image,
            tag=tag,
            prompt=prompt,
            point=point,
            image_shape=image_shape,
            min_score=min_score,
            summarize=summarize,
            prefix=prefix,
            batch_key=None,
        )

    def _segment_observation(
        self,
        observation: CalibratedFrame,
        image: bytes,
        *,
        tag: str,
        prompt: str | None = None,
        point: list[int] | None = None,
        image_shape: list[int] | None = None,
        min_score: float = 0.2,
        summarize: bool = False,
        prefix: str = "geometry_segment",
        batch_key: _BatchKey | None = None,
        register_in_store: bool = False,
    ) -> ToolResult:
        prompt = (prompt or "").strip() or None
        if prompt is None and point is None:
            raise ValueError(
                "Supply a text prompt, a positive point [row,col], or both."
            )
        if self._segmenter is None:
            raise ValueError("region geometry requires an injected segmenter")
        if point is not None:
            selection = ImageSelection(
                image_shape=list(observation.image_shape)
                if image_shape is None
                else image_shape,
                points_rc=[point],
            )
            pixels, _ = selection.native(observation, display_size=self._display_size)
            point = list(pixels[0])
        check_text_mask = prompt is not None and point is not None
        try:
            result = self._run_segmenter(
                image,
                prompt=prompt,
                point=point,
                min_score=min_score,
                batch_key=batch_key,
            )
        except Exception as exc:
            if not isinstance(exc, ToolCancelled):
                self.service_errors.append(
                    {
                        "service": "sam3",
                        "step": observation.step,
                        "camera": observation.camera,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
            raise
        mask = np.asarray(result.mask) if result.found else None
        reason = None
        if mask is not None:
            if mask.dtype != np.bool_ or mask.shape != observation.image_shape:
                raise ValueError("segmentation mask must be boolean and match RGB")
            if check_text_mask and not mask[tuple(point)]:
                mask = None
                reason = "text_mask_misses_positive_point"
        step = observation.step
        state = self._state
        index: int | None = None
        if state is not None:
            with self._lock:
                index = self._index
                self._index += 1
        data: dict[str, Any] = {
            "found": mask is not None,
            "camera": observation.camera,
            "source_step": step,
            "world_frame_id": observation.world_frame_id,
            "mode": "text" if prompt else "point",
            "prompt": prompt,
            "point": point,
            "min_score": min_score,
            "score": None if result.score is None else float(result.score),
            "mask_id": None,
            "mask_artifact": None,
        }
        if check_text_mask:
            data["mode"] = "text_with_point_check"
        if summarize:
            data.update(
                step=step,
                image_shape=list(observation.image_shape),
                evidence_status="identity_unchecked",
                units="m",
                world_xyz=None,
            )
        images: list[tuple[bytes, CameraMetadata]] = []
        if mask is not None:
            if summarize:
                if not mask.any():
                    raise ValueError("Segmenter returned an empty foreground mask.")
                if point is not None and not mask[tuple(point)]:
                    raise ValueError(
                        "Returned mask does not include the positive point."
                    )
                if observation.has_3d:
                    points = observation.sample_mask(mask)
                    coords = None if self._coordinates is None else self._coordinates()
                    if coords is not None:
                        if len(points):
                            points = coords.points(points)
                        data["frame_version"] = coords.version
                    n_valid = len(points)
                    data.update(
                        box=getattr(result, "box", None),
                        n_valid=n_valid,
                        definition="visible_mask_coordinate_median",
                    )
                    if n_valid >= 10:
                        data["world_xyz"] = np.median(points, axis=0).tolist()
                    else:
                        data["world_error"] = "too few valid metric samples in mask"
                else:
                    data.update(
                        box=getattr(result, "box", None),
                        n_valid=0,
                        definition="visible_mask_2d_only",
                        world_error="frame has no 3D depth or camera calibration",
                    )
            if state is not None:
                assert index is not None
                mask_name = f"{prefix}_mask_{tag}_{index:03d}.npz"
                data["mask_artifact"] = state.save(mask_name, mask, step=step)
                if data["mask_artifact"] is None:
                    raise RuntimeError("failed to persist segmentation mask")
            if self._render_overlay:
                overlay = _render_mask_overlay(observation.rgb, mask)
                overlay_name: str | None = None
                if state is not None:
                    assert index is not None
                    overlay_name = f"{prefix}_overlay_{tag}_{index:03d}.png"
                    data["overlay_artifact"] = state.save(
                        overlay_name, overlay, step=step
                    )
                    if data["overlay_artifact"] is None:
                        raise RuntimeError("failed to persist segmentation overlay")
                    raw = state.load_bytes(overlay_name, step=step)
                else:
                    raw = _encode_overlay_png(overlay)
                images.append(
                    (
                        raw,
                        CameraMetadata(
                            camera=observation.camera,
                            step=step,
                            image_shape=png_shape(raw),
                            media_type="image/png",
                            artifact=overlay_name,
                            role="segmentation_overlay",
                            kind="tool_image",
                        ),
                    )
                )
            if register_in_store and isinstance(self._observations, MaskStore):
                data["mask_id"] = self._observations.register_mask(
                    step=step, camera=observation.camera, mask=mask
                )
        else:
            data["reason"] = reason or result.reason or "segmenter found no mask"
            if check_text_mask:
                data["status"] = "need_observation"
        if state is not None:
            assert index is not None
            name = f"{prefix}_{tag}_{index:03d}.json"
            if state.save(name, data, step=step) is None:
                raise RuntimeError("failed to persist segmentation evidence")
            data["segment_artifact"] = name
        else:
            data["segment_artifact"] = None
        return ToolResult.from_images(data=data, images=images)


SegmentTool = PerceptionToolProvider
