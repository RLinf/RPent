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

"""Hide chosen objects from the policy's image, keeping the table as it is.

Enabled per task (``SO101Task.mask_policy_image``) and configured under
``perception.policy_mask`` in the robot config. The planner names the target
and what to hide with ``set_policy_target``.

By default SAM3 segments only the objects to hide in the native wrist frame
and they are painted over with the table colour; everything else, the table,
its shadows and the target, stays as the camera saw it. Keeping the table
matters: the contact between the object and the jaws and the shadow under it
are what show whether it is held, and a whitelist that paints the whole table
flat removes them. ``keep_only`` restores the whitelist, which keeps just the
target, the container and the gripper, for a scene too cluttered to list.

This is an inference-time change only: the policy was trained on unmasked
images, so the result is an experiment to compare against the unmasked
evaluation, not a fix.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Any

import numpy as np
from pydantic import Field

from rpent.tools.base import ToolResult, tool
from rpent.utils.logging import get_logger

logger = get_logger(__name__)

#: Smallest share of the wrist image a container may cover for its mask to be
#: trusted. Below this SAM3 returned a few pixels around the prompt rather than
#: a container, and the near edge taken from it is meaningless.
CONTAINER_MIN_SHARE = 0.015
#: SAM3's default acceptance score is 0.2. A mask used to hide something can be
#: rough, and an object seen only as a corner scores 0.1-0.3, so hide items are
#: accepted lower; the target and the container keep the default.
HIDE_MIN_SCORE = 0.08


#: A part of the target, such as a screwdriver's shaft, is a sliver of it. A
#: mask for it covering more than this share of the target is the whole tool,
#: so it is not painted: painting it would erase what the policy has to grasp.
PART_MAX_SHARE = 0.5
#: A hide mask covering more than this share of the policy image did not find
#: an object but the table or a whole wall; painting it would erase the scene.
PAINT_MAX_FRACTION = 0.45
#: Fewer valid table pixels than this share leaves nothing to estimate the
#: table's brightness from, and a fill from a bad estimate is worse than none.
PAINT_MIN_TABLE_FRACTION = 0.15
#: Table left untouched between the hole and the patch copied into it, so the
#: copy does not bring the hidden object's own edge along.
PAINT_COPY_GAP_PX = 12
#: Largest colour spread a copied patch may have and still count as bare table.
#: A patch holding part of another object varies far more than table shading.
PAINT_COPY_MAX_STD = 6.0
#: Pixels the paint mask is grown by on each side, to take in the shadow around
#: an object. The grown part never covers the target, the container or the
#: gripper.
PAINT_GROW_PX = 7
#: Sigma of the blur applied to the pixels just outside the hole, so the fill
#: does not end in a hard edge that itself looks like an object.
PAINT_FEATHER_SIGMA = 2.0
#: A hide phrase that lies on the destination container by at least this share
#: is dropped: painting it would take away the place the object is carried to.
CONTAINER_OVERLAP_SKIP_PCT = 25
#: A hide phrase whose mask lies on the target by at least this share looks like
#: the target, another marker beside a marker. It is left alone, neither it nor
#: the target painted: either one is as good a pick, so there is nothing to
#: protect, and painting the pair risks erasing what is grasped.
SIMILAR_SKIP_PCT = 25


def _plausible_container(mask: np.ndarray, shape: tuple[int, int]) -> bool:
    """Whether a point-prompt mask looks like a container rather than the table."""
    import numpy as np

    if not mask.any():
        return False
    if float(mask.mean()) < CONTAINER_MIN_SHARE:
        return False
    columns = np.where(mask.any(axis=0))[0]
    if not len(columns):
        return False
    return not (columns.min() <= 1 and columns.max() >= shape[1] - 2)


def _as_rgb(image: np.ndarray) -> np.ndarray:
    """The policy image, which the camera delivers as BGR, in RGB for a PNG.

    Writing it as is swaps red and blue in every viewer, which also misleads
    the planner reading the preview.
    """
    return np.ascontiguousarray(np.asarray(image, dtype=np.uint8)[..., ::-1])


def centre_square(array: np.ndarray) -> np.ndarray:
    """Return the centred square of an image, the region the policy sees."""
    height, width = array.shape[:2]
    side = min(height, width)
    top, left = (height - side) // 2, (width - side) // 2
    return array[top : top + side, left : left + side]


def mask_policy_image(image: np.ndarray, keep_native: np.ndarray) -> np.ndarray:
    """Keep only ``keep_native`` and fill the rest with the table surface.

    ``keep_native`` is a boolean mask over the native frame; it is cropped and
    scaled to ``image`` the same way the policy image is made. The removed
    pixels are filled from a surface fitted to what is kept plus the table, not
    with one flat colour: a flat colour is a patch with hard edges and the
    policy still reaches for it.
    """
    import cv2
    import numpy as np

    size = image.shape[0]
    keep = cv2.resize(
        centre_square(keep_native).astype(np.uint8),
        (size, size),
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)
    if keep.all():
        return image
    removed = ~keep
    source = np.asarray(image, dtype=np.uint8)
    # Nothing here is known to be bare table: what is kept is the target and
    # the container, and everything else is what gets replaced. The replaced
    # area is almost all table, so the surface is fitted to it and paints over
    # it, which keeps the lighting without leaving one flat colour.
    field = table_field(source, removed)
    out = np.array(source, copy=True)
    out[removed] = field[removed]
    blurred = cv2.GaussianBlur(out, (0, 0), PAINT_FEATHER_SIGMA)
    # Soften inside the painted area only: blurring the kept pixels would
    # smear the target and the container, which are the point of keeping them.
    near_kept = cv2.dilate(keep.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(
        bool
    )
    edge = removed & near_kept
    out[edge] = blurred[edge]
    return out


def to_policy(mask_native: np.ndarray, size: int) -> np.ndarray:
    """A native-frame mask at the policy image's resolution."""
    import cv2

    return cv2.resize(
        centre_square(np.asarray(mask_native)).astype(np.uint8),
        (size, size),
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)


def table_field(image: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Fit the bare table's colour over the image as a smooth surface.

    The table is lit unevenly and has a specular sheen, so one colour is
    visibly not the table: the fill reads as a patch and the policy still sees
    something there. A quadratic surface fitted to the valid table pixels
    follows that lighting, and leaving the object pixels out keeps their
    colours out of the fit.
    """
    import numpy as np

    height, width = image.shape[:2]
    rows, columns = np.mgrid[0:height, 0:width]
    u = columns.ravel() / max(width - 1, 1)
    v = rows.ravel() / max(height - 1, 1)
    design = np.stack([np.ones_like(u), u, v, u * u, v * v, u * v], axis=1)
    keep = valid.ravel()
    if not keep.any():
        return np.zeros_like(image)
    pixels = np.asarray(image, dtype=np.float64).reshape(-1, 3)
    surface = np.empty_like(pixels)
    for channel in range(3):
        coefficients, *_ = np.linalg.lstsq(
            design[keep], pixels[keep, channel], rcond=None
        )
        fitted = design @ coefficients
        # A quadratic extrapolated to a hole at the edge of the frame runs away
        # from the table's own range: fitted white next to a grey table is
        # glaring. Keep the fill inside the colours the table actually shows.
        low, high = np.percentile(pixels[keep, channel], [2, 98])
        surface[:, channel] = np.clip(fitted, low, high)
    return np.clip(surface.reshape(height, width, 3), 0, 255).astype(np.uint8)


def _copy_table_texture(
    source: np.ndarray, hole: np.ndarray, invalid: np.ndarray
) -> np.ndarray | None:
    """Fill the hole by copying real table pixels from beside it.

    A fitted surface gets the average brightness right but leaves a smooth,
    slightly off patch with hard edges, which is visible next to the table's
    texture and specular streaks. Copying a neighbouring piece of the same
    table keeps both. Returns None when no offset gives clean source pixels.
    """
    import numpy as np

    height, width = hole.shape
    rows, columns = np.where(hole)
    if not len(rows):
        return None
    hole_height = int(rows.max() - rows.min()) + 1
    hole_width = int(columns.max() - columns.min()) + 1
    offsets = (
        (0, hole_width + PAINT_COPY_GAP_PX),
        (0, -(hole_width + PAINT_COPY_GAP_PX)),
        (hole_height + PAINT_COPY_GAP_PX, 0),
        (-(hole_height + PAINT_COPY_GAP_PX), 0),
        (0, 2 * (hole_width + PAINT_COPY_GAP_PX)),
        (0, -2 * (hole_width + PAINT_COPY_GAP_PX)),
    )
    for row_offset, column_offset in offsets:
        source_rows = rows + row_offset
        source_columns = columns + column_offset
        inside = (
            (source_rows >= 0)
            & (source_rows < height)
            & (source_columns >= 0)
            & (source_columns < width)
        )
        if not inside.all():
            continue
        clean = (
            ~invalid[source_rows, source_columns] & ~hole[source_rows, source_columns]
        )
        if not clean.all():
            continue
        # Only bare table is worth copying: a patch that also takes in another
        # object puts a copy of that object where the bin was.
        patch = np.asarray(source[source_rows, source_columns], dtype=np.float64)
        if float(patch.reshape(-1, 3).std(axis=0).max()) > PAINT_COPY_MAX_STD:
            continue
        out = np.array(source, copy=True)
        out[rows, columns] = source[source_rows, source_columns]
        return out
    return None


def paint_hidden(
    image: np.ndarray,
    hidden: np.ndarray,
    exclude: np.ndarray | None = None,
) -> np.ndarray:
    """Fill the hidden pixels from the table's own brightness around them.

    ``hidden`` and ``exclude`` are at the policy image's resolution;
    ``exclude`` holds the pixels that are not table (the target, the gripper),
    which must not tint the estimate.
    """
    import cv2
    import numpy as np

    source = np.asarray(image, dtype=np.uint8)
    if not hidden.any() or hidden.all():
        return source
    invalid = (
        np.asarray(exclude, dtype=bool)
        if exclude is not None
        else np.zeros_like(hidden)
    )
    # An object's shadow reaches past its outline; painting only the outline
    # leaves a dark rim that still reads as something standing there. The grown
    # part never covers the target, the container or the gripper.
    kernel = np.ones((2 * PAINT_GROW_PX + 1, 2 * PAINT_GROW_PX + 1), np.uint8)
    grown = cv2.dilate(hidden.astype(np.uint8), kernel).astype(bool)
    hidden = grown & ~invalid
    if not hidden.any():
        return source
    if (~(invalid | hidden)).mean() < PAINT_MIN_TABLE_FRACTION:
        return source
    copied = _copy_table_texture(source, hidden, invalid)
    if copied is not None:
        out = copied
    else:
        field = table_field(source, ~(invalid | hidden))
        out = np.array(source, copy=True)
        out[hidden] = field[hidden]
    # Soften the seam: the fill follows the lighting, but the boundary between
    # fill and camera pixels is still a straight edge.
    blurred = cv2.GaussianBlur(out, (0, 0), PAINT_FEATHER_SIGMA)
    edge = (
        cv2.dilate(hidden.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        & ~hidden
        & ~invalid  # never soften the target or the container
    )
    out[edge] = blurred[edge]
    return out


class PolicyMasker:
    """Per-chunk SAM3 masking of the policy image.

    The target is segmented on every chunk and is never painted: a neighbour's
    mask has the target's pixels removed first, so a phrase that also matches
    the object being grasped, such as two black markers, cannot erase it. If the
    target is not found on a chunk, the target is left as the camera saw it;
    configured hide items are still painted, because an object held close to
    the camera is often too near for SAM3 and the other container still has to
    stay hidden. ``keep_only`` falls back to the unmasked image when the target
    is not found. ``hide`` lists neighbours and the other container,
    ``hide_parts`` lists parts of the target to paint out, such as a shaft; a
    part mask that covers most of the target is ignored. A hide item SAM3
    cannot find is left visible. ``keep_only`` is the whitelist: it keeps just
    the target, the container and the gripper. ``masked`` and ``unmasked``
    count the chunks of each kind, so a run that silently fell back to the full
    image is visible.
    """

    def __init__(
        self,
        sam3: Any,
        env: Any,
        gripper_points: Sequence[tuple[int, int]],
        prompts: Sequence[str] = (),
        *,
        keep_only: bool = False,
        calibration: Any | None = None,
        container_depth_m: float = 0.14,
    ) -> None:
        self._sam3 = sam3
        self._env = env
        self._container_depth_m = float(container_depth_m)
        self._prompts: list[str] = []
        self._hide: list[str] = []
        self._hide_parts: list[str] = []
        self._container_point: tuple[int, int] | None = None
        self._hide_points: list[tuple[int, int]] = []
        #: The same points in the base frame, so they can be re-projected at the
        #: arm's current pose instead of staying at the pixel they were given at.
        self._calibration: Any | None = None
        self._kinematics: Any | None = None
        self._container_world: np.ndarray | None = None
        self._hide_world: list[np.ndarray] = []
        self._hide_point_world: list[np.ndarray | None] = []
        #: Container name -> table point, recorded once with remember_container.
        self._named_world: dict[str, np.ndarray] = {}
        #: Container name -> reachable near-edge stage point.
        self._named_stage: dict[str, np.ndarray] = {}
        self._keep_only = False
        self._gripper_points = list(gripper_points)
        self._gripper: np.ndarray | None = None
        self.masked = 0
        self.unmasked = 0
        self.found_counts: dict[str, int] = {}
        self.hide_found: dict[str, bool] = {}
        self.calls = 0
        self.dump_dir: Path | None = None
        self.dump_label = ""
        self.preview: np.ndarray | None = None
        if calibration is not None:
            self._calibration = calibration
        if prompts:
            self.set_prompts(prompts, keep_only=keep_only)

    @property
    def ready(self) -> bool:
        """Whether a target has been named."""
        return bool(self._prompts)

    @property
    def image_size(self) -> tuple[int, int] | None:
        """The resolution the wrist calibration was made at, or ``None``."""
        return None if self._calibration is None else self._calibration.image_size

    def snapshot(self) -> dict[str, Any]:
        """Capture the prompt state so a refused call can restore it."""
        return {
            "prompts": list(self._prompts),
            "hide": list(self._hide),
            "hide_parts": list(self._hide_parts),
            "keep_only": self._keep_only,
            "container_point": self._container_point,
            "hide_points": list(self._hide_points),
            "container_world": (
                None if self._container_world is None else self._container_world.copy()
            ),
            "hide_world": [point.copy() for point in self._hide_world],
            "hide_point_world": [
                None if point is None else point.copy()
                for point in self._hide_point_world
            ],
            "found_counts": dict(self.found_counts),
        }

    def restore(self, snapshot: dict[str, Any]) -> None:
        """Undo :meth:`snapshot` after a refused ``set_policy_target``."""
        self._prompts = list(snapshot["prompts"])
        self._hide = list(snapshot["hide"])
        self._hide_parts = list(snapshot["hide_parts"])
        self._keep_only = bool(snapshot["keep_only"])
        self._container_point = snapshot["container_point"]
        self._hide_points = list(snapshot["hide_points"])
        self._container_world = snapshot["container_world"]
        self._hide_world = list(snapshot["hide_world"])
        self._hide_point_world = [
            None if point is None else point.copy()
            for point in snapshot["hide_point_world"]
        ]
        self.found_counts = dict(snapshot["found_counts"])

    def set_prompts(
        self,
        prompts: Sequence[str],
        hide: Sequence[str] = (),
        *,
        hide_parts: Sequence[str] = (),
        keep_only: bool = False,
        container_point: Sequence[int] | None = None,
        hide_points: Sequence[Sequence[int]] = (),
    ) -> None:
        """Name the target first and the container after it, and what to hide.

        ``hide`` names things to paint out that are not the target: the objects
        nearest it and the container that is not the destination. ``hide_parts``
        names parts of the target to paint out, the blade of a screwdriver that
        can only be grasped by its handle. ``keep_only`` instead keeps just the
        target, the container and the gripper and paints out everything else.
        """
        self._prompts = list(prompts)
        self._hide = list(hide)
        self._hide_parts = list(hide_parts)
        self._container_point = _pixel(container_point)
        self._hide_points = [
            point for point in (_pixel(item) for item in hide_points) if point
        ]
        self._remember_world_points()
        self._keep_only = bool(keep_only)
        self.found_counts = dict.fromkeys(self._prompts, 0)

    def _remember_world_points(self) -> None:
        """Turn the given pixels into base-frame points at the current pose.

        A pixel is only valid at the pose it was read from; the arm turns while
        it carries the object, so the bin leaves that pixel behind. Storing the
        table point lets each chunk re-project it where the bin actually is. A
        pixel on the table plane is used as is; one that cannot be placed
        (outside the image, a flat ray) falls back to staying a pixel.
        """
        import numpy as np

        self._container_world = None
        self._hide_world = []
        self._hide_point_world = []
        # An explicit pixel was read at this pose and is used as given; a
        # container recorded earlier is reused by name, so the planner does
        # not need a fresh pixel at a pose where the bin is out of view.
        if self._container_point is None and len(self._prompts) > 1:
            self._container_world = self._named_world.get(self._prompts[1])
        self._hide_world = [
            self._named_world[name] for name in self._hide if name in self._named_world
        ]
        if self._calibration is None:
            return
        try:
            from robots.so101.kinematics import SO101Kinematics

            if self._kinematics is None:
                self._kinematics = SO101Kinematics()
            joints = np.asarray(
                self._env.get_robot_state()["joint_position"], dtype=np.float64
            )
        except Exception:  # noqa: BLE001 - the pixel fallback is still usable
            return

        def world(point: tuple[int, int]) -> np.ndarray | None:
            try:
                hit = self._calibration.table_point(
                    (float(point[1]), float(point[0])), joints, self._kinematics
                )
            except Exception:  # noqa: BLE001
                return None
            return np.asarray(hit["point"], dtype=np.float64)

        if self._container_point is not None:
            self._container_world = world(self._container_point)
        self._hide_point_world = [world(point) for point in self._hide_points]
        self._hide_world += [
            found for found in self._hide_point_world if found is not None
        ]

    def _point_now(self, world: np.ndarray) -> tuple[int, int] | None:
        """Where a stored table point falls in this frame, or None."""
        import numpy as np

        if self._calibration is None or self._kinematics is None:
            return None
        try:
            joints = np.asarray(
                self._env.get_robot_state()["joint_position"], dtype=np.float64
            )
            pixel = self._calibration.project(world, joints, self._kinematics)
        except Exception:  # noqa: BLE001
            return None
        if pixel is None:
            return None
        column = int(round(float(pixel[0])))
        row = int(round(float(pixel[1])))
        if self._calibration is None:
            return None
        width, height = self._calibration.image_size
        if not (0 <= column < width and 0 <= row < height):
            return None
        return row, column

    def _hide_point_list(self) -> list[tuple[int, int]]:
        """The hide points as pixels in this frame, re-projected when possible.

        With a world point stored, a projection that misses means the bin is
        out of this frame, and the pixel it was given at is now somewhere else;
        using it would paint whatever moved there, usually the other bin. So it
        is left out rather than falling back. A point that could not be
        converted keeps its original pixel.
        """
        points: list[tuple[int, int]] = []
        if self._hide_world:
            points.extend(
                point
                for point in (self._point_now(world) for world in self._hide_world)
                if point is not None
            )
        for index, pixel in enumerate(self._hide_points):
            world = (
                self._hide_point_world[index]
                if index < len(self._hide_point_world)
                else None
            )
            if world is None:
                points.append(pixel)
        return points

    def _container_pixel_now(self) -> tuple[int, int] | None:
        """The destination bin's pixel in this frame, re-projected when possible."""
        if self._container_world is not None:
            return self._point_now(self._container_world)
        return self._container_point

    def remember(
        self,
        label: str,
        pixel: tuple[int, int],
        joints: np.ndarray,
        shape: tuple[int, int],
        at_centre: bool = False,
    ) -> dict[str, Any]:
        """Record a container's table point under ``label``, from one pixel.

        ``pixel`` is [row, col] in the native wrist image taken at ``joints``.
        The point is stored in the base frame, so every later chunk can project
        it to where the bin actually is, even after the arm has turned.

        By default ``pixel`` is anywhere inside the container and the middle is
        found by taking its near edge and stepping one container depth inwards.
        With ``at_centre`` the pixel already marks the middle, as a spot drawn
        on the container does, and no such step is made.
        """
        import numpy as np

        if self._calibration is None:
            raise ValueError(
                "recording a container needs the wrist calibration: set "
                "perception.wrist_calibration in the robot config"
            )
        if self._kinematics is None:
            from robots.so101.kinematics import SO101Kinematics

            self._kinematics = SO101Kinematics()
        row, column = int(pixel[0]), int(pixel[1])
        height, width = shape
        if not (0 <= row < height and 0 <= column < width):
            raise ValueError(
                f"pixel [{row}, {column}] is outside the native wrist image "
                f"{width}x{height}"
            )
        # The clicked pixel is usually somewhere inside the bin, on its far wall
        # or its rim; the ray from there clears the rim and lands far beyond the
        # bin. Segmenting the bin and taking the middle of its bottom edge gives
        # a pixel where the bin meets the table.
        contact = self._contact_pixel(pixel, shape, at_centre=at_centre)
        if contact is not None:
            row, column = contact
        hit = self._calibration.table_point(
            (float(column), float(row)),
            np.asarray(joints, dtype=np.float64),
            self._kinematics,
        )
        contact = np.asarray(hit["point"], dtype=np.float64)
        contact_range = float(np.hypot(contact[0], contact[1]))
        if not 0.15 <= contact_range <= 0.62:
            # Left recorded, this point projects to the wrong place for the
            # whole task, and the container is never hidden.
            raise ValueError(
                f"{label} measured {contact_range:.2f} m from the base, beyond "
                "the 0.62 m the arm can work at: the pixel did not land on the "
                "bin. aim_pan until the whole bin, base included, is in view, "
                "then pick a pixel inside it, low in the image."
            )
        # The contact pixel is where the bin meets the table, on the side that
        # faces the arm, so half the bin's depth still separates it from the
        # middle. Staging there is what left every carry on the near rim.
        point = (
            contact
            if at_centre
            else self._bin_centre(contact, np.asarray(joints, dtype=np.float64))
        )
        self._named_world[label] = point
        measured_range = float(np.hypot(point[0], point[1]))
        data = {
            "label": label,
            "table_point_m": [round(float(value), 3) for value in point],
            "contact_point_m": [round(float(value), 3) for value in contact],
            "range_m": round(measured_range, 3),
            "contact_range_m": round(contact_range, 3),
            "approach": {"pan_rad": None, "reach_m": round(measured_range, 3)},
            "remembered": sorted(self._named_world),
        }
        from robots.so101.tools import OVERVIEW_JOINTS_RAD

        # The point the arm can reach: the near edge. The middle is deeper into
        # the table than the arm can hold a load at, so the carry stages here.
        # With a centre mark the pixel is the middle, so the near edge is one
        # radius toward the arm; a far plate is often reachable only there.
        stage_point = np.asarray(contact, dtype=np.float64)
        if at_centre and measured_range > 1e-6:
            depth = float(self._container_depth_m)
            radial = np.array([point[0], point[1]], dtype=np.float64)
            near = point.copy()
            near[:2] = radial - radial / measured_range * (depth / 2.0)
            near_range = float(np.hypot(near[0], near[1]))
            stage_point = near
            data["near_edge_m"] = [round(float(value), 3) for value in near]
            data["near_edge_range_m"] = round(near_range, 3)
            stage_range = near_range
        else:
            stage_range = contact_range
        self._named_stage[label] = np.asarray(stage_point, dtype=np.float64)
        try:
            from robots.so101.kinematics import SO101Kinematics

            kinematics = self._kinematics or SO101Kinematics()
            data["approach"]["pan_rad"] = round(
                float(
                    kinematics.pan_toward(
                        stage_point, OVERVIEW_JOINTS_RAD, pivot=(0.0, 0.0)
                    )
                ),
                3,
            )
        except Exception:  # noqa: BLE001 - the point is still recorded
            pass
        data["approach"]["reach_m"] = round(stage_range, 3)
        data["stage"] = {
            "pan_rad": data["approach"]["pan_rad"],
            "reach_m": round(stage_range, 3),
        }
        if contact_range > 0.5:
            # A pixel on the rim lands beyond the bin. Keep the number, but say
            # so: approach would settle short of it.
            data["warning"] = (
                f"{contact_range:.2f} m is near the arm's limit; a pixel on the "
                "rim lands beyond the bin. If this is not the bin's true centre, "
                "aim_pan and measure again with a pixel lower inside it."
            )
        return data

    def container_world(self, label: str) -> np.ndarray | None:
        """The recorded table point of ``label``, or None when it was not measured."""
        point = self._named_world.get(str(label).strip())
        return None if point is None else np.asarray(point, dtype=np.float64)

    def stage_world(self, label: str) -> np.ndarray | None:
        """The reachable near-edge point of ``label``, or None when not measured."""
        point = self._named_stage.get(str(label).strip())
        return None if point is None else np.asarray(point, dtype=np.float64)

    def container_labels(self) -> list[str]:
        """Every container recorded so far."""
        return sorted(self._named_world)

    def _bin_centre(self, contact: np.ndarray, joints: np.ndarray) -> np.ndarray:
        """Move a bin's near table-edge point to the middle of its floor.

        ``contact`` is on the edge facing the arm. The bins stand on the table
        and are seen from the arm's side, so the direction away from the wrist
        camera is the bin's depth, and the middle is half of it in.
        """
        depth = float(self._container_depth_m)
        if depth <= 0.0 or self._calibration is None or self._kinematics is None:
            return contact
        camera = self._calibration.base_from_camera(joints, self._kinematics)[:3, 3]
        outward = np.asarray(contact[:2], dtype=np.float64) - np.asarray(
            camera[:2], dtype=np.float64
        )
        length = float(np.linalg.norm(outward))
        if length < 1e-6:
            return contact
        centre = np.array(contact, dtype=np.float64)
        centre[:2] += outward / length * (depth / 2.0)
        return centre

    def _contact_pixel(
        self, pixel: tuple[int, int], shape: tuple[int, int], *, at_centre: bool = False
    ) -> tuple[int, int] | None:
        """The middle of a bin's near edge, found by segmenting it.

        ``pixel`` only has to land somewhere inside the container. Returns
        None when SAM3 or the camera cannot help, so the caller keeps the
        given pixel.
        """
        import numpy as np

        frame = self._frame()
        if frame is None:
            return None
        try:
            result = self._sam3.segment(
                frame, point=[int(pixel[0]), int(pixel[1])], min_score=HIDE_MIN_SCORE
            )
        except Exception:  # noqa: BLE001 - the pixel fallback still works
            return None
        if not result.found:
            return None
        mask = np.asarray(result.mask).astype(bool)
        if not mask.any():
            return None
        columns = np.where(mask.any(axis=0))[0]
        if not len(columns):
            return None
        rows_all = np.where(mask.any(axis=1))[0]
        height, width = shape
        # A point prompt on the table returns the table, and one just outside
        # the container returns a few pixels. Either way the lowest row is not
        # the container's near edge, and the recorded point lands where nothing
        # stands: a plate measured this way was placed 27 cm from its middle.
        share = float(mask.mean())
        # With ``at_centre`` the pixel is used as given, so a mark drawn on the
        # container is enough: SAM3 then segments the mark itself, a few
        # thousand pixels, and the size of that mask says nothing. Only the
        # table case is still refused, because a point on the table is not a
        # container however it was meant.
        if share < CONTAINER_MIN_SHARE and not at_centre:
            raise ValueError(
                f"pixel [{int(pixel[0])}, {int(pixel[1])}] did not land on a "
                f"container: SAM3 returned only {share * 100:.1f}% of the image "
                "there. Give a pixel on the container's floor, away from its rim."
            )
        if columns.min() <= 1 and columns.max() >= width - 2:
            raise ValueError(
                f"pixel [{int(pixel[0])}, {int(pixel[1])}] did not land on a "
                "container: the region SAM3 returned there spans the whole "
                "image width, so it is the table or the background. Give a "
                "pixel on the container."
            )
        # A centre mark is used as given, so its near edge never enters the
        # measurement: a plate running past the bottom edge is still a valid
        # centre reading, and refusing it stranded every container at the
        # arm's reach limit.
        if not at_centre and int(rows_all.max()) >= height - 2:
            raise ValueError(
                f"the container at pixel [{int(pixel[0])}, {int(pixel[1])}] is "
                "cut off at the bottom of the image, so its base and near edge "
                "are not visible. Click its middle with at_centre=true, or "
                "aim_pan until the whole container is in view."
            )
        # The bin is seen from its side, so its near edge is a slanted line and
        # the lowest pixel of the mask sits in one corner: taking that row put
        # every carry at the container's near corner. Stay at the middle column
        # and drop to the mask's lowest row there.
        if at_centre:
            return int(pixel[0]), int(pixel[1])
        column = int(round(float(np.median(columns))))
        half = max(2, int(round(0.05 * float(columns.max() - columns.min() + 1))))
        near = mask[:, max(0, column - half) : column + half + 1]
        rows = np.where(near.any(axis=1))[0]
        if not len(rows):
            return None
        bottom = int(rows.max())
        return min(max(bottom, 0), shape[0] - 1), min(max(column, 0), shape[1] - 1)

    def _check_points(self, shape: tuple[int, int]) -> None:
        """Refuse a pixel outside the native wrist image, and say why.

        A planner reading coordinates off a scaled preview sends columns past
        640; SAM3 then fails with an opaque error from the RPC layer.
        """
        height, width = shape
        points = (
            [("container_point", self._container_point)]
            if self._container_point
            else []
        )
        points += [
            (f"hide_points[{index}]", point)
            for index, point in enumerate(self._hide_points)
        ]
        for name, point in points:
            row, column = point
            if not (0 <= row < height and 0 <= column < width):
                raise ValueError(
                    f"{name} [{row}, {column}] is outside the native wrist image "
                    f"{width}x{height}: pass [row, col] with row 0-{height - 1} and "
                    f"column 0-{width - 1}, read from the first image of "
                    "view_env_state at native resolution. The preview image this "
                    "tool returns is the policy view enlarged, so its "
                    "pixels do not match these coordinates."
                )

    def _plan(self, frame: np.ndarray, *, container: bool) -> dict[str, Any]:
        """Segment the target, the hide items and the parts once; report each.

        Returns the target mask (None when not found), what is kept for
        ``keep_only``, the paint mask for the default mode and a report. The
        container is segmented only when asked, since only ``keep_only`` and the
        preview need it.
        """
        shape = frame.shape[:2]
        report: dict[str, dict[str, Any]] = {}
        target: np.ndarray | None = None
        destination: np.ndarray | None = None
        keep = np.zeros(shape, dtype=bool)
        container_pixel = self._container_pixel_now() if container else None
        for index, prompt in enumerate(self._prompts):
            if index and not container:
                break
            if index == 1 and container_pixel is not None:
                # Two similar bins: the colour word in a phrase does not tell
                # them apart, SAM3 returns the same bin for both. A pixel does.
                result = self._sam3.segment(
                    frame, point=list(container_pixel), min_score=HIDE_MIN_SCORE
                )
            else:
                result = self._sam3.segment(frame, text_prompt=prompt)
            entry = self._describe(result, frame)
            report[prompt] = entry
            if index == 1 and container_pixel is not None:
                entry["point"] = list(container_pixel)
            if entry["found"]:
                mask = np.asarray(result.mask).astype(bool)
                if index == 1 and not _plausible_container(mask, shape):
                    # A point on the table segments the table. Accepting it
                    # would make every hide overlap the "destination" and
                    # silently disable masking.
                    entry["found"] = False
                    entry["reason"] = (
                        "the region is the table, not a container; give a "
                        "pixel inside the container"
                    )
                    report[prompt] = entry
                    continue
                keep |= mask
                if index == 0:
                    target = mask
                elif index == 1:
                    destination = mask
        neighbours = np.zeros(shape, dtype=bool)
        parts = np.zeros(shape, dtype=bool)
        hide_report: dict[str, dict[str, Any]] = {}
        for prompt in self._hide:
            result = self._sam3.segment(
                frame, text_prompt=prompt, min_score=HIDE_MIN_SCORE
            )
            entry = self._describe(result, frame)
            hide_report[prompt] = entry
            if entry["found"]:
                mask = np.asarray(result.mask).astype(bool)
                if target is not None and mask.any():
                    entry["on_target_pct"] = round(
                        float((mask & target).sum() / mask.sum()) * 100
                    )
                    if entry["on_target_pct"] >= SIMILAR_SKIP_PCT:
                        entry["skipped"] = "looks like the target"
                        continue
                if destination is not None and mask.any():
                    on_destination = float((mask & destination).sum() / mask.sum())
                    entry["on_container_pct"] = round(on_destination * 100)
                    if on_destination * 100 >= CONTAINER_OVERLAP_SKIP_PCT:
                        entry["skipped"] = "covers the destination container"
                        continue
                neighbours |= mask
        for point in self._hide_point_list():
            result = self._sam3.segment(
                frame, point=list(point), min_score=HIDE_MIN_SCORE
            )
            name = f"point({point[0]},{point[1]})"
            entry = self._describe(result, frame)
            entry["point"] = list(point)
            hide_report[name] = entry
            if entry["found"]:
                mask = np.asarray(result.mask).astype(bool)
                if destination is not None and mask.any():
                    on_destination = float((mask & destination).sum() / mask.sum())
                    entry["on_container_pct"] = round(on_destination * 100)
                    if on_destination * 100 >= CONTAINER_OVERLAP_SKIP_PCT:
                        entry["skipped"] = "covers the destination container"
                        continue
                neighbours |= mask
        part_report: dict[str, dict[str, Any]] = {}
        for prompt in self._hide_parts:
            result = self._sam3.segment(
                frame, text_prompt=prompt, min_score=HIDE_MIN_SCORE
            )
            entry = self._describe(result, frame)
            part_report[prompt] = entry
            if not entry["found"]:
                continue
            mask = np.asarray(result.mask).astype(bool)
            if target is None or not target.any():
                # Without the target the part cannot be checked; painting it
                # would erase whatever the phrase caught, often the held tool.
                entry["skipped"] = "no target to judge the part against"
                continue
            share = float((mask & target).sum() / target.sum())
            entry["share_of_target_pct"] = round(share * 100)
            if share > PART_MAX_SHARE:
                entry["skipped"] = "covers most of the target"
                continue
            parts |= mask
        paint = np.zeros(shape, dtype=bool)
        kept = keep & ~parts
        # A neighbour never takes the target or the destination with it. With no
        # target on this chunk the neighbours still go: the object being carried
        # is usually too close for SAM3, and that is exactly when the other
        # container has to stay hidden.
        others = neighbours.copy()
        if target is not None:
            others &= ~target
        if destination is not None:
            others &= ~destination
        paint = others | parts
        kept &= ~others
        return {
            "target": target,
            "keep": kept,
            "paint": paint,
            "report": report,
            "hide": hide_report,
            "parts": part_report,
        }

    def probe(self) -> dict[str, dict[str, Any]]:
        """Segment the current wrist frame and publish the preview.

        The preview is the policy image as it would be masked right now, so
        the operator sees what the next ``vla_grasp`` will be given. The report
        has one entry per prompt, hide item and part, each with whether it was
        found, its score and the share of the image it covers.
        """
        import cv2

        frame = self._frame()
        if frame is None:
            raise RuntimeError("the wrist camera has no fresh frame to segment")
        self._check_points(frame.shape[:2])
        plan = self._plan(frame, container=True)
        policy = cv2.resize(
            centre_square(frame[..., ::-1]), (128, 128), interpolation=cv2.INTER_AREA
        )
        gripper = self._gripper_mask(frame)
        if self._keep_only:
            if plan["target"] is not None:
                policy = mask_policy_image(policy, plan["keep"] | gripper)
        elif self._hide or self._hide_parts:
            # Same rule as __call__: the neighbours are painted even when the
            # target was not segmented, so the preview must show that too.
            size = policy.shape[0]
            if plan["paint"].mean() > PAINT_MAX_FRACTION:
                self.preview = policy
                self._publish(policy)
                report = dict(plan["report"])
                report["__hide__"] = plan["hide"]
                report["__parts__"] = plan["parts"]
                return report
            policy = paint_hidden(
                policy,
                to_policy(plan["paint"] & ~gripper, size),
                to_policy(plan["keep"] | gripper, size),
            )
        self.preview = policy
        self._publish(policy)
        report = dict(plan["report"])
        report["__hide__"] = plan["hide"]
        report["__parts__"] = plan["parts"]
        return report

    @staticmethod
    def _describe(result: Any, frame: np.ndarray) -> dict[str, Any]:
        found = bool(result.found)
        return {
            "found": found,
            "score": None if result.score is None else round(result.score, 2),
            "area_pct": (
                round(float(np.asarray(result.mask).astype(bool).mean()) * 100, 1)
                if found
                else 0.0
            ),
        }

    @property
    def misses(self) -> int:
        """Chunks that fell back to the unmasked image."""
        return self.unmasked

    def _frame(self) -> np.ndarray | None:
        frames = self._env.get_raw_frames()
        frame = frames.get("wrist_1")
        return None if frame is None else np.asarray(frame)[..., ::-1].copy()

    def _gripper_mask(self, frame: np.ndarray) -> np.ndarray:
        """The jaws' pixels, captured once at the first masked frame.

        The two points are fixed pixels of a hand-mounted camera. They can miss
        a jaw after the camera is remounted or while the arm turns, and a
        refused grasp costs the whole attempt; a miss therefore leaves the mask
        as it is instead of aborting the call.
        """
        if self._gripper is None:
            keep = np.zeros(frame.shape[:2], dtype=bool)
            for row, col in self._gripper_points:
                result = self._sam3.segment(frame, point=[row, col])
                if not result.found:
                    logger.warning(
                        "gripper point %s,%s not segmented; jaw mask stays partial",
                        row,
                        col,
                    )
                    continue
                keep |= np.asarray(result.mask).astype(bool)
            self._gripper = keep
        return self._gripper

    def __call__(self, observation: dict[str, Any]) -> dict[str, Any]:
        """Return ``observation`` with the policy image masked, if there is a target.

        An image is returned unchanged when nothing is set, the camera frame is
        unavailable, or the paint would cover most of the view.
        """
        self.calls += 1
        if not self._keep_only and not self._hide and not self._hide_parts:
            return self._unmasked(observation)
        frame = self._frame()
        if frame is None:
            return self._unmasked(observation)
        # The container is segmented even in the default mode: it must never be
        # painted, or the policy has nowhere to put the object. It costs one
        # SAM3 call per chunk, and only when a container is named.
        plan = self._plan(frame, container=len(self._prompts) > 1)
        if self._keep_only and plan["target"] is None:
            # Keep-only would otherwise paint over the target it could not
            # segment; leave the image untouched until SAM3 sees the target.
            return self._unmasked(observation)
        if plan["target"] is None and not plan["paint"].any():
            return self._unmasked(observation)
        self.found_counts[self._prompts[0]] += 1
        image = np.asarray(observation["main_images"], dtype=np.uint8)
        gripper = self._gripper_mask(frame)
        if not self._keep_only and plan["paint"].mean() > PAINT_MAX_FRACTION:
            # The point or phrase found the table or a wall, not an object.
            return self._unmasked(observation)
        self.masked += 1
        changed = dict(observation)
        if self._keep_only:
            changed["main_images"] = mask_policy_image(image, plan["keep"] | gripper)
        else:
            size = image.shape[0]
            changed["main_images"] = paint_hidden(
                image,
                to_policy(plan["paint"] & ~gripper, size),
                to_policy(plan["keep"] | gripper, size),
            )
        self._dump(image, "_orig")  # what the camera gave, to judge the painting
        self._dump(changed["main_images"])
        self._publish(changed["main_images"])
        return changed

    def _unmasked(self, observation: dict[str, Any]) -> dict[str, Any]:
        self.unmasked += 1
        image = np.asarray(observation["main_images"], dtype=np.uint8)
        self._dump(image)
        self._publish(image)
        return observation

    def _dump(self, image: np.ndarray, suffix: str = "") -> None:
        if self.dump_dir is None:
            return
        import imageio.v3 as iio

        name = f"{self.dump_label}_c{self.calls:02d}{suffix}.png"
        iio.imwrite(self.dump_dir / name, _as_rgb(image))

    def _publish(self, image: np.ndarray) -> None:
        """Write ``latest.png`` (RGB) for the live preview, replacing it atomically."""
        if self.dump_dir is None:
            return
        import imageio.v3 as iio

        temporary = self.dump_dir / "latest.tmp.png"
        iio.imwrite(temporary, _as_rgb(image))
        temporary.replace(self.dump_dir / "latest.png")


def _png(image: np.ndarray, scale: int = 3) -> bytes:
    """Encode the 128x128 policy image as a PNG large enough to read."""
    import io

    import cv2
    import imageio.v3 as iio

    enlarged = cv2.resize(
        _as_rgb(image),
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_NEAREST,
    )
    buffer = io.BytesIO()
    iio.imwrite(buffer, enlarged, extension=".png")
    return buffer.getvalue()


def _pixel(point: Sequence[int] | None) -> tuple[int, int] | None:
    """A [row, col] point, or None for an omitted or -1 placeholder.

    A planner with no pixel to give sends [-1, -1], the same convention as
    ``view_env_state(step=-1)``; that means "no point", not a coordinate.
    """
    if point is None or len(point) < 2:
        return None
    row, column = int(point[0]), int(point[1])
    if row < 0 or column < 0:
        return None
    return row, column


def _names(value: str | list[str] | None) -> list[str]:
    """A string or a list of phrases as a clean list."""
    items = [value] if isinstance(value, str) else list(value or [])
    return [item.strip() for item in items if item and item.strip()]


@tool(exclude=("masker", "state"), uncertain_on_error=False)
def remember_container(
    label: str,
    x: Annotated[float, Field(ge=0)],
    y: Annotated[float, Field(ge=0)],
    step: Annotated[int, Field(json_schema_extra={"default": -1})] = -1,
    at_centre: bool = False,
    *,
    masker: PolicyMasker,
    state: Any,
) -> ToolResult:
    """Record where a container stands, so masking follows it as the arm turns.

    The containers usually sit outside the wrist view from the poses used to
    grasp, and only come into view once the arm lifts the object. Record each
    one here, at a pose where you can see it, and masking re-projects the
    recorded point on every chunk afterwards: no new pixel is needed when the
    bin appears mid-carry.

    Look first with aim_pan(pan_rad, elbow_drop_rad≈0.5) until both containers
    are visible, then pick a pixel for each on its floor, near the middle of
    its opening: the point is where that pixel's ray meets the table, so a
    pixel on a rim lands beyond the container. Use the native wrist image, the
    first image view_env_state returns, and pass the step it came from.

    The result gives two reaches: ``stage`` is the near edge, where the arm can
    hold a load, and ``range_m`` is the middle of the floor, which is usually
    farther than the arm can carry. Approach the stage point and let the policy
    finish the placement.

    After recording, name the containers in set_policy_target instead of
    giving pixels: container="orange" and hide=["yellow"], or the reverse.

    Args:
        label: The name to use later, e.g. "orange" or "yellow".
        x: Column in the native wrist image.
        y: Row in the native wrist image.
        step: Recorded step whose joints to use; -1 is the latest.
        at_centre: True when the pixel marks the middle of the container, such
            as a spot drawn on it; the pixel is then used as given and the mark
            itself may segment as only a few pixels. False when it is any point
            inside: the middle is then found by stepping one container depth in
            from the near edge, so a pixel that catches only a sliver of the
            container is refused.
    """
    record = state.get(step)
    if not state.exists("wrist_raw.png", step=record.step_idx):
        raise ValueError(
            f"step {record.step_idx} has no native wrist image to measure a "
            "container in; call view_env_state or aim_pan first"
        )
    if record.step_idx != state.latest_step:
        # The mask comes from the live frame, while the point is projected with
        # this step's joints; a different pose would mix two of them silently.
        # Consecutive perception calls keep the arm still, so their steps are
        # interchangeable and must not force another look.
        latest = state.get(-1)
        same_pose = bool(
            np.max(
                np.abs(
                    np.asarray(latest.state["joint_position"], dtype=np.float64)
                    - np.asarray(record.state["joint_position"], dtype=np.float64)
                )
            )
            <= 1e-3
        )
        if not same_pose:
            raise ValueError(
                f"step {record.step_idx} was recorded at a different arm pose "
                f"from the latest step ({state.latest_step}): the container is "
                "segmented in the live frame, so record from the pose you are "
                "looking at right now"
            )
    image = np.asarray(state.load("wrist_raw.png", step=record.step_idx))
    size = masker.image_size
    if size is not None and (image.shape[1], image.shape[0]) != size:
        raise ValueError(
            f"the step image is {image.shape[1]}x{image.shape[0]} but the wrist "
            f"calibration is {size[0]}x{size[1]}; recalibrate at this resolution"
        )
    joints = np.asarray(record.state["joint_position"], dtype=np.float64)
    data = masker.remember(
        label.strip(), (int(y), int(x)), joints, image.shape[:2], at_centre=at_centre
    )
    return ToolResult(data={"ok": True, **data})


@tool(exclude=("masker",), uncertain_on_error=False)
def set_policy_target(
    target: str,
    container: str | None = None,
    hide: str | list[str] | None = None,
    hide_parts: str | list[str] | None = None,
    container_point: list[int] | None = None,
    hide_points: list[list[int]] | None = None,
    keep_only: bool = False,
    *,
    masker: PolicyMasker,
) -> ToolResult:
    """Choose which object the policy grasps by painting the others out of its view.

    vla_grasp refuses to run until this has been called, and the setting stays
    until you call it again, so call it before every pick. Name the one object
    to pick as target, and the destination container if it is in view, each as
    a short colour and shape phrase such as "black pen" or "orange container".

    hide lists the objects that could be mistaken for the target: the
    neighbours nearest to it, and the container that is not the destination.
    hide_parts lists parts of the target the policy must not grip, such as
    "metal shaft" for a screwdriver. Each is a string or a list. A neighbour of
    the same kind as the target, a second marker beside a marker, needs no
    hiding: either one is as good a pick, so leave it out. If a hide phrase
    turns out to fit the target as well, that item is skipped, neither it nor
    the target is painted, and the result lists it under
    the result's hide_skipped entry. The target is found on every chunk and is never
    painted. A part whose mask would cover most of the target is ignored, and
    the result says so.

    Two bins of the same kind cannot be told apart by the colour word in a
    phrase: SAM3 returns the same bin for "orange container" and
    "yellow container", so the destination would be protected only by luck and
    the other one would not be hidden at all. Give a pixel instead:
    container_point=[row, col] inside the destination bin, and
    hide_points=[[row, col], ...] inside each container to hide. Points are in
    the native wrist image, the first image view_env_state returns: row
    0-479, column 0-639. They are exact, so prefer them whenever two
    containers are in view. Do not take coordinates from the enlarged preview
    this tool returns; that is the policy view, not the native frame.

    The table, its shadows and the target stay exactly as the camera sees them;
    only the hide items are painted over with the table colour. Keeping the
    table is deliberate: how the object sits against the jaws is what tells
    you whether it is held. Each hide item and part costs one SAM3 call per
    chunk, so list the two or three objects nearest the target, not the whole
    table. An item SAM3 does not find is left visible, and the result says so
    under hide_not_found: if a close neighbour is there, reword it or choose
    another start before grasping. If the target itself is not found on a
    chunk, the target stays as the camera saw it and configured hide items are
    still painted; with keep_only=true the whole image is left unchanged.
    The result also gives the target's and container's score and share of the
    image, and a preview of what the policy will get.

    Pass keep_only=true only for a table too crowded to list: the policy then
    sees just the target, the container and the gripper, with everything else
    including the table painted flat. It hides the contact between the object
    and the jaws, so a grasp that missed can look like one that held.

    Args:
        target: The object to pick, e.g. "black pen".
        container: The destination container, e.g. "orange container"; omit if not in view.
        hide: Neighbours and the other container, e.g. ["blue box", "roll of clear tape"].
        hide_parts: Parts of the target to paint out, e.g. "metal shaft".
        container_point: [row, col] inside the destination container; omit or
            pass [-1, -1] when you have no pixel.
        hide_points: One [row, col] inside each container to hide; omit or pass
            [-1, -1] when you have no pixel.
        keep_only: Keep only the target, container and gripper; default false.
    """
    destination = (container or "").strip()
    prompts = [target.strip()] + ([destination] if destination else [])
    if not prompts[0]:
        raise ValueError("target must not be empty")
    snapshot = masker.snapshot()
    masker.set_prompts(
        prompts,
        hide=_names(hide),
        hide_parts=_names(hide_parts),
        keep_only=keep_only,
        container_point=container_point,
        hide_points=hide_points or [],
    )
    try:
        report = masker.probe()
    except Exception:
        # A refused call must not leave a half-set target that later passes
        # the "set_policy_target was called" check.
        masker.restore(snapshot)
        raise
    hide_report = report.get("__hide__", {})
    parts_report = report.get("__parts__", {})
    fixed_points = bool(masker._hide_points) or masker._container_point is not None
    warning = (
        "the wrist camera is not calibrated: fixed pixels stay where they were "
        "read while the arm turns. Use text prompts, or record containers with "
        "remember_container."
        if fixed_points and masker.image_size is None
        else None
    )
    return ToolResult(
        images=[_png(masker.preview)] if masker.preview is not None else [],
        data={
            "ok": True,
            **({} if warning is None else {"warning": warning}),
            "target": {"prompt": prompts[0], **report[prompts[0]]},
            **(
                {"container": {"prompt": prompts[1], **report[prompts[1]]}}
                if len(prompts) > 1
                else {}
            ),
            "hide_found": {
                name: entry["found"]
                for name, entry in hide_report.items()
                if not entry.get("skipped")
            },
            "hide_not_found": [
                name for name, entry in hide_report.items() if not entry["found"]
            ],
            "hide_skipped": {
                name: entry["skipped"]
                for name, entry in hide_report.items()
                if entry.get("skipped")
            },
            "parts": {
                name: {
                    key: entry[key]
                    for key in ("found", "share_of_target_pct", "skipped")
                    if key in entry
                }
                for name, entry in parts_report.items()
            },
            "container_point": (
                list(masker._container_point) if masker._container_point else None
            ),
            "hide_points": [list(point) for point in masker._hide_points],
            "keep_only": bool(keep_only),
        },
    )
