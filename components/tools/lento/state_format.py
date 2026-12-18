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

"""Shared ndarray IPC, observation refs, grounding, receipt and prompt helpers."""

from __future__ import annotations

import base64
import io
import time
import uuid
from collections.abc import Callable, Sequence
from copy import deepcopy
from typing import Annotated, Any

import numpy as np
from PIL import Image
from pydantic import Field

from rpent.session import StepRecord
from rpent.tools import ToolResult

NDARRAY_WIRE_KEY = "__ndarray__"
STATE_SCHEMA = "rpent.lento.current_state.v1"
MOLMO_DIRECT_XYZ_ERROR = (
    "Molmo mode requires target.query plus optional offset_xyz; direct xyz is disabled"
)
FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]
ExplanationText = Annotated[str, Field(min_length=1, max_length=800)]

_FIELDS = (
    ("rgb", None),
    ("depth", "meter"),
    ("intrinsics", "pixel"),
    ("world_from_camera", None),
)


def encode_ndarray_wire(array: np.ndarray) -> dict[str, Any]:
    """Encode a NumPy array into the worker ndarray IPC envelope."""
    arr = np.ascontiguousarray(array)
    b64 = base64.b64encode(arr.tobytes(order="C")).decode("ascii")
    return {
        NDARRAY_WIRE_KEY: {
            "dtype": str(arr.dtype),
            "shape": list(arr.shape),
            "b64": b64,
        }
    }


def decode_ndarray_wire(payload: dict[str, Any]) -> np.ndarray:
    """Decode an ndarray IPC envelope back to an independent NumPy array."""
    spec = payload[NDARRAY_WIRE_KEY]
    raw = base64.b64decode(spec["b64"].encode("ascii"))
    return (
        np.frombuffer(raw, dtype=np.dtype(spec["dtype"])).reshape(spec["shape"]).copy()
    )


def encode_png_bytes(rgb: np.ndarray) -> bytes:
    """Encode an HxWx3 uint8 RGB array to PNG bytes with fast compression."""
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


def is_unit_quaternion(values: Sequence[float], *, tol: float = 0.01) -> bool:
    """Return whether a 4-component quaternion has norm within ``tol`` of 1."""
    return abs(float(np.linalg.norm(np.asarray(values, float))) - 1.0) <= tol


def move_delta_guidance(
    reference_view: str = "agentview", *, python: bool = True
) -> str:
    """Return shared camera-to-world displacement guidance."""
    guidance = (
        f"Use {reference_view} as the primary visual reference for motion direction. "
        "move_delta.dxyz is a displacement in this environment's world axes, in "
        "meters, from the measured end-effector position at execution start. "
        "Image directions depend on the camera orientation. Use the calibration "
        "of the current view when converting image directions to world directions."
    )
    if python:
        guidance += (
            " Read the current camera's world_from_camera via data.read() and "
            "state observation_refs. The first three columns of its rotation block "
            "point image-right, image-down and optical-forward in world coordinates. "
            "Multiply a metric camera-frame displacement by that rotation block. "
            "For motion along a table or canvas, project the direction onto its "
            "plane and normalize before scaling to the desired distance."
        )
    return guidance


def snap_foreground_depth_pixel(
    depth_meters: np.ndarray,
    col: int,
    row: int,
    *,
    radius_px: int = 3,
    min_image_dim: int = 64,
    edge_jump_m: float = 0.04,
    center_offset_m: float = 0.025,
    fg_band_m: float = 0.015,
    candidate_valid: Callable[[int, int], bool] | None = None,
) -> tuple[int, int, bool]:
    """Snap a pixel near a sharp foreground/background depth jump onto the foreground.

    If a ``±radius_px`` neighborhood has a depth discontinuity larger than
    ``edge_jump_m`` and the pointed pixel is invalid or falls behind the near
    foreground by more than ``center_offset_m``, snap to the nearest valid
    foreground pixel within ``fg_band_m`` of the patch minimum.
    """
    h, w = depth_meters.shape[:2]
    if min(h, w) < min_image_dim or not (0 <= col < w and 0 <= row < h):
        return col, row, False
    center_d = float(depth_meters[row, col])
    r0, r1 = max(0, row - radius_px), min(h, row + radius_px + 1)
    c0, c1 = max(0, col - radius_px), min(w, col + radius_px + 1)
    patch_d = depth_meters[r0:r1, c0:c1]
    valid_mask = np.isfinite(patch_d) & (patch_d > 0)
    if not np.any(valid_mask):
        return col, row, False
    min_d = float(np.min(patch_d[valid_mask]))
    max_d = float(np.max(patch_d[valid_mask]))
    if (max_d - min_d) <= edge_jump_m:
        return col, row, False
    if np.isfinite(center_d) and center_d > 0 and center_d <= min_d + center_offset_m:
        return col, row, False
    fg_rows, fg_cols = np.nonzero(valid_mask & (patch_d <= min_d + fg_band_m))
    if len(fg_rows) == 0:
        return col, row, False
    abs_r = r0 + fg_rows
    abs_c = c0 + fg_cols
    d2 = (abs_r - row) ** 2 + (abs_c - col) ** 2
    for idx in np.argsort(d2, kind="stable"):
        cand_r, cand_c = int(abs_r[idx]), int(abs_c[idx])
        if candidate_valid is None or candidate_valid(cand_c, cand_r):
            return cand_c, cand_r, True
    return col, row, False


def backproject_pixel_to_world(
    depth_meters: np.ndarray,
    intrinsics: np.ndarray,
    world_from_camera: np.ndarray,
    col: int,
    row: int,
    *,
    out_dtype: np.typing.DTypeLike = np.float32,
) -> tuple[list[float] | None, str | None]:
    """Back-project one ``(col, row)`` depth pixel to world XYZ meters."""
    h, w = depth_meters.shape[:2]
    if not (0 <= col < w and 0 <= row < h):
        return None, "pixel outside source image"
    z = float(depth_meters[row, col])
    if not np.isfinite(z) or z <= 0.0:
        return None, "selected pixel has no valid measured depth"
    k = np.asarray(intrinsics, float)
    x, y = (col + 0.5 - k[0, 2]) * z / k[0, 0], (row + 0.5 - k[1, 2]) * z / k[1, 1]
    xyz = (np.array([x, y, z, 1.0]) @ np.asarray(world_from_camera, float).T)[
        :3
    ].astype(out_dtype)
    if not np.isfinite(xyz).all():
        return None, "selected pixel has no valid measured depth"
    return [float(v) for v in xyz], None


class StepArtifactRefs:
    """Hold only the latest native frame plus the arrays advertised in this cell."""

    def __init__(self, *, max_bytes: int) -> None:
        self.max_bytes, self.size = int(max_bytes), 0
        self._step_idx: int | None = None
        self._arrays: dict[str, dict[str, np.ndarray]] | None = None
        self._rows: dict[tuple[str, str | int], list[dict[str, Any]]] = {}
        self._tokens: dict[str, np.ndarray] = {}

    def put_step(self, step_idx: int, arrays: dict[str, dict[str, np.ndarray]]) -> None:
        if self._step_idx is None or step_idx >= self._step_idx:
            self._step_idx, self._arrays = step_idx, arrays

    def get_array(self, step_idx: int, camera: str, kind: str) -> np.ndarray:
        if self._arrays is None or self._step_idx != step_idx:
            raise KeyError(step_idx)
        return self._arrays[camera][kind]

    def clear(self, *, keep_step: int | None = None) -> None:
        if keep_step is None or self._step_idx != keep_step:
            self._step_idx, self._arrays = None, None
        self._rows.clear()
        self._tokens.clear()
        self.size = 0

    def check_capacity(self, needed: int) -> None:
        if self.size + needed > self.max_bytes:
            raise RuntimeError(
                "observation retention limit reached; existing references were not evicted"
            )

    def refs_for_step(
        self,
        record: StepRecord,
        cameras: Sequence[str],
        *,
        extra_items: Sequence[tuple[str, str, str, str | None, np.ndarray]] = (),
    ) -> list[dict[str, Any]]:
        """Reserve camera and fixed-reference bytes together before issuing any tokens."""
        st, s = record.state, record.step_idx
        ep, obs = st["episode_id"], st["observation_id"]
        groups: dict[int | str, list[tuple[str, str, str | None, np.ndarray]]] = {s: []}
        if (ep, s) not in self._rows:
            if self._arrays is None or self._step_idx != s:
                raise KeyError(s)
            arrs = self._arrays
            groups[s] = [
                (c, k, u, arrs[c][k])
                for c in cameras
                for k, u in _FIELDS
                if k in arrs[c]
            ]
        for oid, cam, kind, units, array in extra_items:
            entries = groups.setdefault(oid, [])
            if (ep, oid) not in self._rows:
                entries.append((cam, kind, units, array))
        needed = sum(a.nbytes for items in groups.values() for *_, a in items)
        self.check_capacity(needed)
        for key, items in groups.items():
            rows = self._rows.setdefault((ep, key), [])
            oid = obs if isinstance(key, int) else key
            for cam, kind, units, a in items:
                tok = uuid.uuid4().hex
                self._tokens[tok] = a.copy(order="C")
                rows.append(
                    {
                        "ref": tok,
                        "episode_id": ep,
                        "observation_id": oid,
                        "camera": cam,
                        "kind": kind,
                        "shape": list(a.shape),
                        "dtype": str(a.dtype),
                        "units": units,
                    }
                )
        self.size += needed
        return deepcopy([r for key in groups for r in self._rows[ep, key]])

    def read_wire(self, ref: str | dict[str, Any]) -> dict[str, Any]:
        """Resolve an advertised token to an independent ndarray payload."""
        token = ref.get("ref") if isinstance(ref, dict) else ref
        if not isinstance(token, str) or token not in self._tokens:
            raise ValueError("unknown or expired observation ref")
        return encode_ndarray_wire(self._tokens[token])


def ground_on_step(
    record: StepRecord,
    refs: StepArtifactRefs,
    *,
    camera: str,
    cameras: Sequence[str],
    molmo_client: Any,
    query: str,
    is_still_current: Callable[[], bool],
    out_dtype: np.typing.DTypeLike = np.float32,
) -> dict[str, Any]:
    """Localize a visible surface point via Molmo on ``record``."""
    if camera not in cameras:
        raise ValueError(f"unknown camera {camera!r}; available: {list(cameras)}")
    st, step = record.state, record.step_idx
    rgb, t0 = refs.get_array(step, camera, "rgb"), time.perf_counter()
    fn = getattr(molmo_client, "ground_surface", None) or molmo_client.ground
    ans = fn(rgb, query)
    res: dict[str, Any] = {
        "query": query,
        "camera": camera,
        "observation_id": st["observation_id"],
        "episode_id": st["episode_id"],
        "frame": "world",
        "units": "meter",
        "scope": "visible surface measurement, not a gripper pose",
        "molmo_s": time.perf_counter() - t0,
        "found": bool(ans.found),
    }
    if not is_still_current():
        return {
            **res,
            "found": False,
            "error": "observation changed during localization",
        }
    if not ans.found:
        return res
    pt, (h, w) = np.asarray(ans.point_xy, float), rgb.shape[:2]
    if (
        pt.shape != (2,)
        or not np.isfinite(pt).all()
        or tuple(ans.image_size or ()) != (w, h)
    ):
        return {
            **res,
            "found": False,
            "error": "invalid Molmo pixel or image dimensions",
        }
    col, row = (int(v) for v in np.rint(pt).astype(int))
    depth = refs.get_array(step, camera, "depth")
    intrinsics = refs.get_array(step, camera, "intrinsics")
    world_from_camera = refs.get_array(step, camera, "world_from_camera")
    snapped_col, snapped_row, depth_snapped = snap_foreground_depth_pixel(
        depth,
        col,
        row,
        candidate_valid=lambda c, r: backproject_pixel_to_world(
            depth, intrinsics, world_from_camera, c, r, out_dtype=out_dtype
        )[1]
        is None,
    )
    if depth_snapped:
        col, row = snapped_col, snapped_row
    xyz, err = backproject_pixel_to_world(
        depth,
        intrinsics,
        world_from_camera,
        col,
        row,
        out_dtype=out_dtype,
    )
    if err is not None:
        return {**res, "found": False, "error": err}
    out = {**res, "found": True, "pixel_xy": [col, row], "world_xyz": xyz}
    if depth_snapped:
        out["depth_edge_snapped"] = True
    return out


def format_terminal_record(
    *, stop_reason: str, status: str, summary: str
) -> dict[str, Any]:
    """Build the top-level finish fields."""
    return {
        "_finish": True,
        "status": status,
        "summary": summary,
        "stop_reason": stop_reason,
    }


def format_non_motion_receipt(
    status: str,
    error: str,
    observation_id: str | None,
    state: dict[str, Any],
    *,
    started: float | None = None,
    terminal: dict[str, Any] | None = None,
    uncertain: bool = False,
) -> ToolResult:
    """Build a structured non-motion error or terminal-rejection receipt."""
    act = {
        "status": status,
        "error": error,
        "motion_attempted": False,
        "observation_id": observation_id,
        "elapsed_s": 0.0 if started is None else time.perf_counter() - started,
    }
    return ToolResult(
        data={"result": act, "state": state, **(terminal or {})},
        execution_uncertain=uncertain,
    )


def cancelled_result(exc: Exception, *, state_certain: bool = True) -> ToolResult:
    """Build the standard ``tool_cancelled`` receipt without touching ``_scheduler``."""
    return ToolResult(
        data={"error": str(exc), "code": "tool_cancelled", "interrupted": True},
        execution_uncertain=not state_certain,
    )
