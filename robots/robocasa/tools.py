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

"""RoboCasa tool schemas and handlers backed by the run's ``EnvState``.

The state trace (``states.json`` manifest + per-step artifact files under
``<step:02d>/``) is owned by :class:`rpent.session.EnvState`. Tool handlers
that need to read it take a ``state: EnvState`` keyword argument (bound by the
toolkit via :func:`functools.partial`); state-advancing primitive tools capture
state automatically through :meth:`RoboCasaToolkit.get_env_state`.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from pydantic import Field

from robots.robocasa.primitives import RoboCasaPrimitives
from rpent.session import EnvState, StepRecord
from rpent.spatial.projection import (
    back_project_pixels,
    validate_calibration,
    world_from_depth,
)
from rpent.tools import ToolResult
from rpent.tools.base import tool
from rpent.tools.media import png_shape, recorded_image

# ---- state persistence (dump_state writes through the run's EnvState) ----

# Heavy npy artifacts pruned after the ``_keep_heavy`` window elapses (the
# agent localizes from the latest frame; old world/depth maps are dead weight
# that once filled the 100GB root and deadlocked everything).
_HEAVY_ARTIFACTS = (
    "agentview_depth.npy",
    "agentview_depth_high.npy",
    "navview_depth.npy",
    "wrist_depth.npy",
)

# Artifact base names exposed to the agent for each camera (high-res first).
_CAMERA_IMAGE_ARTIFACTS = {
    "agentview": ("agentview_high.png", "agentview.png"),
    "navview": ("navview.png",),
    "wrist": ("wrist_high.png", "wrist.png"),
}

# Camera -> (low-res depth artifact, high-res depth artifact or None)
_CAMERA_DEPTH_ARTIFACTS = {
    "agentview": ("agentview_depth.npy", "agentview_depth_high.npy"),
    "navview": ("navview_depth.npy", None),
    "wrist": ("wrist_depth.npy", None),
}

# Camera -> (low-res metadata artifact, high-res metadata artifact or None)
_CAMERA_META_ARTIFACTS = {
    "agentview": ("agentview_metadata.json", "agentview_metadata_high.json"),
    "navview": ("navview_metadata.json", None),
    "wrist": ("wrist_metadata.json", None),
}

FullWorldCacheKey = tuple[str, int, str, str, int, int, bytes, bytes]


class FullWorldCache:
    """Single-entry in-memory cache for full-image projection.

    Used ONLY by ``query_world_map(z_min, z_max, ...)``. Keyed by output_dir,
    step, camera, resolution, depth file stat, and calibration bytes to prevent
    stale hits across reset/reuse or calibration edits.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: dict[FullWorldCacheKey, np.ndarray] = {}

    def get(self, key: FullWorldCacheKey, shape: tuple[int, int]) -> np.ndarray | None:
        with self._lock:
            cached = self._entries.get(key)
            if cached is not None and cached.shape[:2] == shape:
                return cached
        return None

    def put(self, key: FullWorldCacheKey, world: np.ndarray) -> None:
        with self._lock:
            self._entries.clear()
            self._entries[key] = world

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


def _extract_calibration(meta: dict) -> tuple[np.ndarray, np.ndarray]:
    """Extract (intrinsic, cam2world) from a camera metadata dict.

    Supports both ``"intrinsic"`` and ``"intrinsic_K"`` keys for the 3x3
    pinhole matrix.
    """
    intrinsic = meta.get("intrinsic")
    if intrinsic is None:
        intrinsic = meta.get("intrinsic_K")
    if intrinsic is None:
        raise ValueError("camera metadata missing 'intrinsic' or 'intrinsic_K'")
    cam2world = meta.get("extrinsic_cam2world")
    if cam2world is None:
        raise ValueError("camera metadata missing 'extrinsic_cam2world'")
    return validate_calibration(intrinsic, cam2world, "opencv")


def _validate_depth_map(
    state: EnvState, record: StepRecord, image: str, depth: np.ndarray
) -> None:
    """Check a 2D metric depth map against the recorded RGB header when available."""
    if depth.ndim != 2:
        raise ValueError(f"Expected depth map shape [H,W], got {depth.shape}")
    if image in record.artifacts:
        with state.artifact_path(image, step=record.step_idx).open("rb") as file:
            shape = png_shape(file.read(24))
        if shape != depth.shape:
            raise ValueError(
                f"{image} shape {shape} does not match depth map {depth.shape}"
            )


def _get_cached_full_world(
    state: EnvState,
    step_idx: int,
    camera: str,
    resolution: str,
    depth: np.ndarray,
    intrinsic: np.ndarray,
    cam2world: np.ndarray,
    cache: FullWorldCache | None = None,
) -> np.ndarray:
    """Return the cached full-image world map for this step (at most 1 entry)."""
    if cache is None:
        return world_from_depth(
            depth,
            intrinsic,
            cam2world,
            camera_axes="opencv",
            mask_invalid=True,
        )
    _, depth_name, _ = _resolve_camera_artifacts(camera, resolution)
    mtime_ns = 0
    size = 0
    if depth_name is not None:
        try:
            st = state.artifact_path(depth_name, step=step_idx).stat()
        except OSError:
            pass
        else:
            mtime_ns = st.st_mtime_ns
            size = st.st_size
    key: FullWorldCacheKey = (
        str(state.output_dir),
        step_idx,
        camera,
        resolution,
        mtime_ns,
        size,
        intrinsic.tobytes(),
        cam2world.tobytes(),
    )
    cached = cache.get(key, depth.shape[:2])
    if cached is not None:
        return cached
    world = world_from_depth(
        depth,
        intrinsic,
        cam2world,
        camera_axes="opencv",
        mask_invalid=True,
    )
    cache.put(key, world)
    return world


def _resolve_camera_artifacts(
    camera: str, resolution: str
) -> tuple[str | None, str | None, str | None]:
    """Return (image_name, depth_name, meta_name) for a camera and resolution."""
    if camera not in _CAMERA_DEPTH_ARTIFACTS:
        return None, None, None
    low_d, hi_d = _CAMERA_DEPTH_ARTIFACTS[camera]
    low_m, hi_m = _CAMERA_META_ARTIFACTS[camera]
    depth_name = hi_d if resolution == "high" else low_d
    meta_name = hi_m if resolution == "high" else low_m
    image_name = f"{camera}_high.png" if resolution == "high" else f"{camera}.png"
    return image_name, depth_name, meta_name


def _load_depth_and_calibration(
    state: EnvState,
    record: StepRecord,
    camera: str,
    resolution: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load and validate depth map + camera calibration for one step."""
    image_name, depth_name, meta_name = _resolve_camera_artifacts(camera, resolution)
    assert image_name is not None and depth_name is not None and meta_name is not None
    nn = record.step_idx
    if depth_name not in record.artifacts:
        raise FileNotFoundError(
            f"{camera} {resolution}-resolution depth map not recorded for step {nn}"
        )
    if meta_name not in record.artifacts:
        raise FileNotFoundError(
            f"{camera} {resolution}-resolution camera metadata not recorded for step {nn}"
        )
    depth = np.asarray(state.load(depth_name, step=nn))
    if depth.ndim == 3 and depth.shape[2] == 1:
        depth = depth[..., 0]
    _validate_depth_map(state, record, image_name, depth)
    meta = state.load(meta_name, step=nn)
    if not isinstance(meta, dict):
        raise ValueError(f"{meta_name} must be a JSON object")
    if "height" in meta or "width" in meta:
        meta_height = meta.get("height")
        meta_width = meta.get("width")
        if not (meta_height is None and meta_width is None):
            if (
                isinstance(meta_height, bool)
                or isinstance(meta_width, bool)
                or meta_height != depth.shape[0]
                or meta_width != depth.shape[1]
            ):
                raise ValueError(
                    f"{meta_name} dimensions ({meta_height}, {meta_width}) do not "
                    f"match depth map {depth.shape}"
                )
    intrinsic, cam2world = _extract_calibration(meta)
    return depth, intrinsic, cam2world


def dump_state(
    primitives: RoboCasaPrimitives,
    env_state: EnvState,
    log: dict | None = None,
) -> StepRecord:
    """Record one RoboCasa observation through its owned state record.

    Appends a new :class:`StepRecord` (proprio + task + success + vla_desync)
    via :meth:`EnvState.record_step`, saves the rendered RGB / depth / world
    artifacts for that step, and prunes heavy npy artifacts that fell out of
    the ``_keep_heavy`` window.
    """
    state_dict = primitives.current_state_dict()
    log = log or {}
    with env_state.record_step(
        state=state_dict["state"],
        terminated=state_dict["robocasa_terminated"],
        truncated=False,
        command=log.get("command"),
        result=log.get("result"),
        elapsed_s=log.get("elapsed_s"),
        extras={
            "task_language": state_dict["task_language"],
            "success": state_dict["success"],
            "task_progress": state_dict["task_progress"],
            "vla_desync": primitives._vla_desync,
        },
    ) as step_idx:
        _save_observation_artifacts(primitives, env_state, step_idx)
        env_state.prune_artifacts(
            _HEAVY_ARTIFACTS, step=step_idx, keep_last=primitives._keep_heavy
        )
    return env_state.get(step_idx)


def _save_observation_artifacts(
    primitives: RoboCasaPrimitives,
    env_state: EnvState,
    step_idx: int,
) -> None:
    """Render and save all per-step observation artifacts for ``step_idx``."""
    env = primitives.env
    hi_res = primitives.hi_res

    # ---- agentview + wrist: rgb, float32 depth .npy, live camera meta ----
    for cam, image_name, depth_name, meta_name in (
        (
            "agentview",
            "agentview.png",
            "agentview_depth.npy",
            "agentview_metadata.json",
        ),
        (
            "wrist",
            "wrist.png",
            "wrist_depth.npy",
            "wrist_metadata.json",
        ),
    ):
        rgb, depth = env.render_camera(cam, depth=True)
        env_state.save(image_name, rgb, step=step_idx)
        env_state.save(depth_name, np.asarray(depth, dtype=np.float32), step=step_idx)
        env_state.save(meta_name, env.get_camera_meta(cam), step=step_idx)

    # ---- hi-res agentview (SAM grounding / fine localize) ----
    if hi_res:
        hrgb, hdepth = env.render_camera("agentview", hi_res, hi_res, depth=True)
        env_state.save("agentview_high.png", hrgb, step=step_idx)
        env_state.save(
            "agentview_depth_high.npy",
            np.asarray(hdepth, dtype=np.float32),
            step=step_idx,
        )
        env_state.save(
            "agentview_metadata_high.json",
            env.get_camera_meta("agentview", hi_res, hi_res),
            step=step_idx,
        )

    # ---- navview: base-mounted forward-down floor camera (follows the base) ----
    nrgb, ndepth = env.render_camera("navview", depth=True)
    ndepth_f32 = np.asarray(ndepth, dtype=np.float32)
    nmeta = env.get_camera_meta("navview")
    env_state.save("navview.png", nrgb, step=step_idx)
    env_state.save("navview_depth.npy", ndepth_f32, step=step_idx)
    env_state.save("navview_metadata.json", nmeta, step=step_idx)
    nintrinsic, ncam2world = _extract_calibration(nmeta)
    nworld = world_from_depth(
        ndepth_f32,
        nintrinsic,
        ncam2world,
        camera_axes="opencv",
        mask_invalid=True,
    )
    nz = nworld[:, :, 2]
    floor = np.isfinite(nz) & (nz < 0.12) & (nz > -0.2)
    overlay = nrgb.copy()
    overlay[floor] = [0, 255, 0]
    env_state.save("navview_floor.png", overlay, step=step_idx)


# ---- tool handlers (perception tools read the recorded EnvState) ----


@tool(readonly=True, exclude=("state",))
def view_env_state(step: int | None = None, *, state: EnvState) -> ToolResult:
    """Read step NN from states.json + the matching state images in the output dir. If step is null, returns the latest entry. Each entry contains the env state, robocasa_terminated flag, task_progress, vla_desync status, and log. Embeds available PNGs as multimodal image content blocks. Use calibration-frame agentview images for pixel back-projection; use navview for base navigation and floor walkability; use wrist for close-range details near the gripper.

    Args:
        step: Step number; 0 = initial. Null = latest.
    """
    images = []
    try:
        record = state.get(step if step is not None else -1)
    except Exception as exc:
        return ToolResult(data={"error": f"state step not available: {exc}"})

    nn = record.step_idx
    extras = record.extras
    out: dict = {
        "step": nn,
        "task_progress": extras.get("task_progress", {}),
        "task_language": extras.get("task_language", ""),
        "state": record.state,
        "robocasa_terminated": record.terminated,
        "vla_desync": extras.get("vla_desync", False),
        "success": extras.get("success", False),
        "log": {
            "command": record.command,
            "result": record.result,
            "elapsed_s": record.elapsed_s,
        },
        "images": [],
    }

    for camera, candidates in _CAMERA_IMAGE_ARTIFACTS.items():
        for name in candidates:
            if name not in record.artifacts:
                continue
            try:
                raw = state.load_bytes(name, step=nn)
            except FileNotFoundError:
                continue
            role = "nav_view" if camera == "navview" else "calibration_frame"
            low, high = _CAMERA_DEPTH_ARTIFACTS[camera]
            depth_artifact = high if name.endswith("_high.png") else low
            images.append(
                recorded_image(
                    raw, record, camera, name, depth=depth_artifact, role=role
                )
            )
            out["images"].append({"role": role, "camera": camera, "artifact": name})
            break

    return ToolResult.from_images(out, images)


@tool(readonly=True, exclude=("state",))
def back_project_batch(
    pixels: Annotated[
        list[Annotated[list[int], Field(min_length=2, max_length=2)]],
        Field(min_length=1, max_length=50),
    ],
    step: int | None = None,
    camera: Literal["agentview", "navview", "wrist"] = "agentview",
    resolution: Literal["high", "low"] = "low",
    *,
    state: EnvState,
) -> ToolResult:
    """Back-project MULTIPLE pixels to world XYZ points in a single call. Loads the world map once and queries all pixels — replaces N separate back_project calls. Returns each pixel's world_xyz plus a summary with median_xyz across valid pixels.

    USE THIS for robust object localization: sample 3-8 pixels on the target object and read summary.median_xyz. Maximum 50 pixels per call.

    Args:
        pixels: List of [row, col] pixel coordinates (max 50)
        step: Depth / world-map step to use (default latest).
        camera: Camera to back-project from (default agentview).
        resolution: Coordinate system for pixels (default low). Use 'low' for the standard 256x256 world map.
    """
    camera = camera or "agentview"
    resolution = resolution or "low"
    if camera not in _CAMERA_DEPTH_ARTIFACTS:
        return ToolResult(
            data={"error": f"bad camera '{camera}' (use agentview, navview, or wrist)"}
        )
    _, depth_artifact, _ = _resolve_camera_artifacts(camera, resolution)
    if depth_artifact is None:
        return ToolResult(
            data={"error": f"{camera} has no {resolution}-resolution depth map"}
        )

    try:
        record = state.get(step if step is not None else -1)
    except Exception as exc:
        return ToolResult(data={"error": f"state step not available: {exc}"})
    nn = record.step_idx

    try:
        depth, intrinsic, cam2world = _load_depth_and_calibration(
            state, record, camera, resolution
        )
    except Exception as exc:
        return ToolResult(data={"error": str(exc)})

    h, w = depth.shape
    results: list[dict] = [{} for _ in pixels]
    valid_indices: list[int] = []
    valid_rows: list[int] = []
    valid_cols: list[int] = []

    for idx, pixel in enumerate(pixels):
        if not isinstance(pixel, (list, tuple)) or len(pixel) != 2:
            results[idx] = {
                "pixel": pixel,
                "world_xyz": None,
                "valid": False,
                "error": "pixel must be [row, col]",
            }
            continue
        row, col = int(pixel[0]), int(pixel[1])
        if row < 0 or row >= h or col < 0 or col >= w:
            results[idx] = {
                "pixel": pixel,
                "world_xyz": None,
                "valid": False,
                "error": f"pixel ({row},{col}) out of bounds ({h}x{w})",
            }
            continue
        valid_indices.append(idx)
        valid_rows.append(row)
        valid_cols.append(col)

    valid_xyzs = []
    if valid_indices:
        projected = back_project_pixels(
            depth,
            valid_rows,
            valid_cols,
            intrinsic,
            cam2world,
            camera_axes="opencv",
            mask_invalid=True,
        )
        for idx, row, col, xyz in zip(
            valid_indices, valid_rows, valid_cols, projected, strict=True
        ):
            if not np.isfinite(xyz).all() or abs(float(xyz.sum())) <= 1e-6:
                results[idx] = {
                    "pixel": pixels[idx],
                    "world_xyz": None,
                    "valid": False,
                    "error": "invalid world xyz at pixel",
                }
                continue
            results[idx] = {
                "pixel": [row, col],
                "world_xyz": [
                    round(float(xyz[0]), 4),
                    round(float(xyz[1]), 4),
                    round(float(xyz[2]), 4),
                ],
                "valid": True,
                "error": None,
            }
            valid_xyzs.append([float(xyz[0]), float(xyz[1]), float(xyz[2])])

    summary: dict = {
        "valid_count": len(valid_xyzs),
        "total_count": len(pixels),
    }
    if valid_xyzs:
        median = np.median(valid_xyzs, axis=0)
        summary["median_xyz"] = [
            round(float(median[0]), 4),
            round(float(median[1]), 4),
            round(float(median[2]), 4),
        ]

    return ToolResult(
        data={
            "results": results,
            "summary": summary,
            "step": nn,
            "camera": camera,
            "resolution": resolution,
        }
    )


@tool(readonly=True, exclude=("state", "cache"))
def query_world_map(
    z_min: float = 0.85,
    z_max: float = 0.95,
    x_range: Annotated[list[float], Field(min_length=2, max_length=2)] | None = None,
    y_range: Annotated[list[float], Field(min_length=2, max_length=2)] | None = None,
    camera: Literal["agentview", "navview", "wrist"] = "agentview",
    resolution: Literal["high", "low"] = "low",
    min_cluster_size: int = 10,
    *,
    state: EnvState,
    cache: FullWorldCache | None = None,
) -> ToolResult:
    """Query the world map by Z-range / XY region to find objects at specific heights. Loads the world map once, filters pixels by z_min <= z <= z_max, optionally restricts to x_range / y_range, then clusters contiguous pixels into objects.

    TYPICAL USES:
    - z_min=0.85, z_max=0.95 -> countertop-height objects
    - z_min=0.0, z_max=0.12, camera='navview' -> walkable floor
    - z_min=0.85, z_max=0.95, x_range=[0,2], y_range=[-3,-1] -> counter objects in a specific quadrant

    Args:
        z_min: Minimum Z in meters (default 0.85 for counter height).
        z_max: Maximum Z in meters (default 0.95 for counter height).
        x_range: Optional X range [min, max] in meters; null = no filter.
        y_range: Optional Y range [min, max] in meters; null = no filter.
        camera: Camera world map to query (default agentview).
        resolution: World map resolution (default low).
        min_cluster_size: Minimum pixels per cluster to report (default 10).
    """
    if camera not in _CAMERA_DEPTH_ARTIFACTS:
        return ToolResult(
            data={"error": f"bad camera '{camera}' (use agentview, navview, or wrist)"}
        )
    _, depth_artifact, _ = _resolve_camera_artifacts(camera, resolution)
    if depth_artifact is None:
        return ToolResult(
            data={"error": f"{camera} has no {resolution}-resolution depth map"}
        )

    try:
        record = state.get(-1)
    except Exception:
        return ToolResult(data={"error": "no state trace available"})
    nn = record.step_idx
    try:
        depth, intrinsic, cam2world = _load_depth_and_calibration(
            state, record, camera, resolution
        )
    except Exception as exc:
        return ToolResult(data={"error": str(exc)})

    world_map = _get_cached_full_world(
        state, nn, camera, resolution, depth, intrinsic, cam2world, cache=cache
    )

    z = world_map[:, :, 2]
    mask = (z >= z_min) & (z <= z_max) & np.isfinite(z)
    if x_range:
        x = world_map[:, :, 0]
        mask &= (x >= x_range[0]) & (x <= x_range[1])
    if y_range:
        y = world_map[:, :, 1]
        mask &= (y >= y_range[0]) & (y <= y_range[1])

    ys, xs = np.where(mask)
    total_pixels = len(ys)
    if total_pixels < min_cluster_size:
        return ToolResult(
            data={
                "clusters": [],
                "summary": {"total_clusters": 0, "total_pixels_matched": 0},
            }
        )

    h, w = world_map.shape[:2]
    grid_cells = max(8, min(32, h // 32))
    cell_h = max(1, h // grid_cells)
    cell_w = max(1, w // grid_cells)
    cells: dict[tuple[int, int], dict] = {}
    for i in range(0, len(ys), 5):
        y, x = int(ys[i]), int(xs[i])
        gy, gx = y // cell_h, x // cell_w
        key = (gy, gx)
        if key not in cells:
            cells[key] = {"pixels": [], "world_pts": []}
        cells[key]["pixels"].append((y, x))
        cells[key]["world_pts"].append(world_map[y, x, :3])

    clusters = []
    for data in cells.values():
        if len(data["pixels"]) < min_cluster_size:
            continue
        pts = np.array(data["world_pts"])
        center = np.median(pts, axis=0)
        bbox_min = pts.min(axis=0)
        bbox_max = pts.max(axis=0)
        center_idx = len(data["pixels"]) // 2
        clusters.append(
            {
                "center_xyz": [
                    round(float(center[0]), 4),
                    round(float(center[1]), 4),
                    round(float(center[2]), 4),
                ],
                "pixel_count": len(data["pixels"]),
                "bbox_xyz": {
                    "min": [
                        round(float(bbox_min[0]), 4),
                        round(float(bbox_min[1]), 4),
                        round(float(bbox_min[2]), 4),
                    ],
                    "max": [
                        round(float(bbox_max[0]), 4),
                        round(float(bbox_max[1]), 4),
                        round(float(bbox_max[2]), 4),
                    ],
                },
                "sample_pixels": [list(data["pixels"][center_idx])],
            }
        )

    clusters.sort(key=lambda c: -c["pixel_count"])
    return ToolResult(
        data={
            "clusters": clusters[:20],
            "summary": {
                "total_clusters": len(clusters[:20]),
                "total_pixels_matched": total_pixels,
            },
        }
    )


@tool(readonly=True)
def finish(status: Literal["success", "failure", "stuck"], summary: str) -> ToolResult:
    """Declare the task finished. Call when robocasa_terminated becomes True (success detected), or when genuinely stuck after honest exploration. Provide a 1-3 sentence summary of what worked and what failed.

    Args:
        status: Task outcome classification.
        summary: 1-3 sentence summary of what worked / what failed.
    """
    return ToolResult(data={"_finish": True, "status": status, "summary": summary})


# ---- recipe export ----

_PRIMITIVE_ACTIONS = frozenset(
    {
        "move_to",
        "move_delta",
        "rotate_pitch",
        "set_gripper",
        "release",
        "scripted_grasp",
        "execute_action",
        "rldx_skill",
        "rldx_arm",
        "navigate_to",
        "move_base",
        "reset",
    }
)


def write_recipe_from_states(
    state: EnvState, recipe_tag: str, *, output_dir: Path | str | None = None
) -> str:
    """Export primitive commands, restricted to the winning attempt in exploration."""
    records = state.records()
    if output_dir is not None:
        if not records or not records[-1].extras.get("success", False):
            return ""
        last_reset = max(
            (
                record.step_idx
                for record in records
                if (record.command or {}).get("action") == "reset"
                and not (isinstance(record.result, dict) and record.result.get("error"))
            ),
            default=-1,
        )
        records = [record for record in records if record.step_idx > last_reset]
    commands = []
    for record in records:
        command = record.command
        if not isinstance(command, dict):
            continue
        if command.get("action") not in _PRIMITIVE_ACTIONS:
            continue
        result = record.result
        if isinstance(result, dict) and result.get("error"):
            continue
        commands.append(command)
    recipe_name = f"{recipe_tag}_recipe.jsonl"
    destination = EnvState(Path(output_dir)) if output_dir is not None else state
    destination.save(recipe_name, commands, step=None)
    return recipe_name
