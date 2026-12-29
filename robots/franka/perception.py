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

"""Franka RGBD back-projection helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Literal, NamedTuple

import numpy as np
from PIL import Image, ImageDraw
from pydantic import Field
from pydantic.json_schema import SkipJsonSchema

from robots.franka.runtime_config import (
    get_perception_calibration_mapping,
    get_robot_config_path,
    load_easy_handeye_yaml,
)
from robots.franka.tools import coerce_vec3
from rpent.session import EnvState
from rpent.spatial.orientation import unit_quat_to_rotmat
from rpent.spatial.projection import map_pixel, valid_depth
from rpent.spatial.transforms import pose_to_se3
from rpent.tools import ToolResult
from rpent.tools.base import tool

_CAMERA_ARTIFACTS = {
    "main": ("wrist.png", "wrist_depth.npy"),
    "extra_0": ("camera.png", "camera_depth.npy"),
}


def _resolve_step(state: EnvState, step: int | None) -> tuple[int, dict[str, Any]]:
    """Resolve a step selector (None or -1 = latest) to index and robot state."""
    record = state.get(-1 if step is None else step)
    return record.step_idx, record.state


def load_camera_meta(
    *,
    state: EnvState | None = None,
    step: int | None = None,
) -> dict[str, Any]:
    """Load the camera metadata saved with a recorded observation."""
    if state is None:
        raise ValueError("state is required to load camera metadata")
    step_idx, _ = _resolve_step(state, step)
    if not state.exists("camera_meta.json", step=step_idx):
        raise ValueError("camera metadata not found in the recorded state")
    return state.load("camera_meta.json", step=step_idx)


def load_calibration_bundle(*, require_wrist: bool = True) -> dict[str, Any]:
    """Load normalized hand-eye calibration for the Franka cameras.

    Reads the ``perception.calibration`` easy_handeye YAML mapping from the
    active robot config (``--robot-config``) and normalizes each camera entry.
    """
    sources = get_perception_calibration_mapping()
    if not sources:
        raise ValueError(
            "no hand-eye calibration configured: list easy_handeye YAMLs "
            "under perception.calibration in the robot config "
            f"({get_robot_config_path()})"
        )
    data: dict[str, Any] = {}
    paths: dict[str, Path] = {}
    for key, source in sources.items():
        source_path = Path(source).expanduser()
        try:
            data[key] = load_easy_handeye_yaml(source_path)
        except ValueError as exc:
            raise ValueError(
                f"cannot load easy_handeye calibration for {key!r}: {exc}"
            ) from exc
        paths[key] = source_path
    external = _calibration_entry(data, "external")
    bundle = {
        "external": _normalize_calibration(paths["external"], external),
        "convention": (
            "The YAML transformation is interpreted as the camera pose in the "
            "YAML base-frame coordinate system. The resulting matrix maps "
            "camera-frame homogeneous points into that base frame."
        ),
    }
    if require_wrist or "wrist" in data:
        wrist = _calibration_entry(data, "wrist")
        bundle["wrist"] = _normalize_calibration(paths["wrist"], wrist)
    return bundle


@tool(readonly=True, exclude=("state",))
def view_perception_setup(
    *,
    state: EnvState | None = None,
    step: Annotated[int, Field(json_schema_extra={"default": -1})] = -1,
) -> ToolResult:
    """Read calibrated camera geometry and projection conventions."""
    meta = load_camera_meta(state=state, step=step)
    calibration = load_calibration_bundle(require_wrist=False)
    return ToolResult(
        data={
            "camera_meta": meta,
            "calibration": {
                name: _compact_calibration(item)
                for (name, item) in calibration.items()
                if isinstance(item, dict)
            },
            "convention": calibration["convention"],
            "current_policy": (
                "back_project uses recorded RGB pixels, aligned depth, camera intrinsics "
                "and hand-eye calibration to estimate a point in the robot base frame. "
                "Depth uses 5x5, 11x11, then 21x21 neighborhoods in the depth image, "
                "preferring foreground at depth boundaries even when the center is valid. "
                "The tool applies the recorded external camera offset in the base "
                "frame and uses the recorded EE pose for the wrist when available. "
                "Callers should not manually compute camera transforms."
            ),
        }
    )


@tool(readonly=True, exclude=("state",))
def back_project(
    *,
    row: Annotated[int, Field(ge=0)],
    col: Annotated[int, Field(ge=0)],
    step: int | SkipJsonSchema[None] = None,
    camera: Literal["wrist", "third_person"] = "wrist",
    debug: Annotated[bool, Field(json_schema_extra={"default": False})] = False,
    state: EnvState | None = None,
) -> ToolResult:
    """Estimate a base-frame point near a recorded wrist or external RGB pixel.

    Depth uses a local foreground median, including when the center is valid.
    Check the selected surface in the image before using its coordinates.
    """
    if state is None:
        raise ValueError("state is required")
    step_idx, record_state = _resolve_step(state, step)
    meta = load_camera_meta(state=state, step=step)
    camera_alias = _normalize_camera_alias(camera)
    calibration = load_calibration_bundle(require_wrist=camera_alias == "wrist")
    tcp_pose, pose_source = _wrist_pose(record_state)
    t_base_tcp = pose7_to_matrix(tcp_pose)

    if camera_alias == "wrist":
        t_camera_target = calibration["wrist"]["matrix"]
        target_frame = "tcp"
    else:
        t_camera_target = calibration["external"]["matrix"]
        target_frame = "base"

    projection = _project_view_to_base(
        meta=meta,
        state=state,
        step_idx=step_idx,
        camera_alias=camera_alias,
        row=int(row),
        col=int(col),
        t_camera_target=t_camera_target,
        target_frame=target_frame,
        t_base_tcp=t_base_tcp,
    )
    overlay_path = _save_selected_pixel_overlay(
        state=state,
        step_idx=step_idx,
        meta=meta,
        camera_alias=camera_alias,
        row=int(row),
        col=int(col),
        projection=projection,
    )
    if "point_base" not in projection:
        out = {
            "error": projection.get("error", "back-projection failed"),
            "error_type": projection.get("error_type", "ValueError"),
            "camera": camera_alias,
            "pixel": [int(row), int(col)],
            "step": step_idx,
        }
        if overlay_path:
            out["selected_pixel_overlay"] = str(overlay_path)
        return ToolResult(data=out)

    out = {
        "camera": camera_alias,
        "pixel": [int(row), int(col)],
        "point_base": projection["point_base"],
        "world_xyz": projection["point_base"],
        "coordinate_frame": "franka_base",
        "depth_m": projection.get("depth_m"),
        "depth_source": projection["depth_source"],
        "raw_depth_at_pixel_m": projection["raw_depth_at_pixel_m"],
        "foreground_replaced": projection["foreground_replaced"],
        "step": step_idx,
        "source": "single_view_rgbd",
        "source_artifact": projection.get("depth_path"),
        "camera_key": projection.get("camera_key"),
        "camera_name": projection.get("camera_name"),
    }
    if overlay_path:
        out["selected_pixel_overlay"] = str(overlay_path)
    if debug:
        out["debug"] = {
            "depth_pixel": projection["depth_pixel"],
            "valid_depth_pixels": projection["valid_depth_pixels"],
            "distortion_model": projection["distortion_model"],
            "point_camera": projection.get("point_camera"),
            "point_target": projection.get("point_target"),
            "target_frame": projection.get("target_frame"),
            "tcp_pose_xyzw": _round_vec(tcp_pose),
            "tcp_pose_source": pose_source,
            "note": (
                "Wrist points use the recorded end-effector pose when available, "
                "otherwise the TCP pose. Third-person points use the fixed external "
                "calibration and any recorded base-frame offset."
            ),
        }
    return ToolResult(data=out)


def _save_selected_pixel_overlay(
    *,
    state: EnvState,
    step_idx: int,
    meta: dict[str, Any],
    camera_alias: str,
    row: int,
    col: int,
    projection: dict[str, Any],
) -> Path | None:
    """Save an RGB image marking the pixel selected for back-projection."""
    try:
        camera_key = projection.get("camera_key")
        camera_name = projection.get("camera_name")
        if not camera_key or not camera_name:
            camera_key, camera_name = _resolve_camera_alias(meta, camera_alias)

        image_name = _CAMERA_ARTIFACTS[camera_key][0]
        if not state.exists(image_name, step=step_idx):
            return None
        source = state.artifact_path(image_name, step=step_idx)

        image = Image.open(source).convert("RGB")
        draw = ImageDraw.Draw(image)
        width, height = image.size
        x = max(0, min(width - 1, int(col)))
        y = max(0, min(height - 1, int(row)))
        radius = 9

        # White halo plus red mark stays visible on dark and bright objects.
        draw.ellipse(
            (x - radius - 2, y - radius - 2, x + radius + 2, y + radius + 2),
            outline="white",
            width=4,
        )
        draw.ellipse(
            (x - radius, y - radius, x + radius, y + radius),
            outline="red",
            width=3,
        )
        draw.line((x - 16, y, x + 16, y), fill="red", width=3)
        draw.line((x, y - 16, x, y + 16), fill="red", width=3)

        status = "ok" if "point_base" in projection else "error"
        label = f"{status} {camera_alias} step={step_idx} row={row} col={col}"
        label_bg = (0, 0, 0)
        draw.rectangle((4, 4, min(width - 1, 12 + len(label) * 7), 24), fill=label_bg)
        draw.text((8, 8), label, fill="white")

        name = state.save("selected_pixel.png", np.asarray(image), step=step_idx)
        if name is None:
            return None
        return state.artifact_path(name, step=step_idx)
    except Exception:
        return None


@tool(readonly=True, exclude=("state",))
def back_project_correspondence(
    *,
    third_person_row: Annotated[int, Field(ge=0)] | SkipJsonSchema[None] = None,
    third_person_col: Annotated[int, Field(ge=0)] | SkipJsonSchema[None] = None,
    wrist_row: Annotated[int, Field(ge=0)] | SkipJsonSchema[None] = None,
    wrist_col: Annotated[int, Field(ge=0)] | SkipJsonSchema[None] = None,
    pixels: list[dict[str, Any]] | SkipJsonSchema[None] = None,
    step: int | SkipJsonSchema[None] = None,
    debug: Annotated[bool, Field(json_schema_extra={"default": False})] = False,
    state: EnvState | None = None,
) -> ToolResult:
    """Fuse matched wrist and external-camera pixels into a Franka base point."""
    if state is None:
        raise ValueError("state is required")
    step_idx, record_state = _resolve_step(state, step)
    meta = load_camera_meta(state=state, step=step)
    calibration = load_calibration_bundle()
    tcp_pose, pose_source = _wrist_pose(record_state)
    t_base_tcp = pose7_to_matrix(tcp_pose)
    requests = _normalize_pixel_requests(
        third_person_row=third_person_row,
        third_person_col=third_person_col,
        wrist_row=wrist_row,
        wrist_col=wrist_col,
        pixels=pixels,
    )
    depth_cache: dict[str, tuple[np.ndarray, Path]] = {}
    k_inv_cache: dict[str, np.ndarray] = {}

    points = [
        _back_project_one_correspondence(
            meta=meta,
            state=state,
            step_idx=step_idx,
            calibration=calibration,
            t_base_tcp=t_base_tcp,
            tcp_pose=tcp_pose,
            pose_source=pose_source,
            request=request,
            debug=debug,
            depth_cache=depth_cache,
            k_inv_cache=k_inv_cache,
        )
        for request in requests
    ]

    if pixels is not None:
        valid_points = [point for point in points if "point_base" in point]
        reliable_points = [
            point
            for point in valid_points
            if point.get("confidence", {}).get("level") in {"high", "medium"}
        ]
        return ToolResult(
            data={
                "points": points,
                "source": "multi_view_rgbd",
                "step": step_idx,
                "count": len(points),
                "valid_count": len(valid_points),
                "reliable_count": len(reliable_points),
                "aggregate": _aggregate_points(reliable_points or valid_points),
                "tcp_pose_source": pose_source,
            }
        )
    data = points[0]
    return ToolResult(data=data)


def _normalize_camera_alias(camera: str) -> str:
    value = str(camera).strip().lower()
    if value in {"wrist", "main"}:
        return "wrist"
    if value in {"third_person", "third-person", "external", "extra_0", "agentview"}:
        return "third_person"
    raise ValueError("unsupported camera; use 'wrist' or 'third_person'")


def _back_project_one_correspondence(
    *,
    meta: dict[str, Any],
    state: EnvState,
    step_idx: int,
    calibration: dict[str, Any],
    t_base_tcp: np.ndarray,
    tcp_pose: list[float],
    pose_source: str,
    request: dict[str, int | None],
    debug: bool,
    depth_cache: dict[str, tuple[np.ndarray, Path]],
    k_inv_cache: dict[str, np.ndarray],
) -> dict[str, Any]:
    third_person_row = request["third_person_row"]
    third_person_col = request["third_person_col"]
    wrist_row = request["wrist_row"]
    wrist_col = request["wrist_col"]

    wrist = _project_view_to_base(
        meta=meta,
        state=state,
        step_idx=step_idx,
        camera_alias="wrist",
        row=wrist_row,
        col=wrist_col,
        t_camera_target=calibration["wrist"]["matrix"],
        target_frame="tcp",
        t_base_tcp=t_base_tcp,
        depth_cache=depth_cache,
        k_inv_cache=k_inv_cache,
    )
    third = None
    if third_person_row is not None and third_person_col is not None:
        third = _project_view_to_base(
            meta=meta,
            state=state,
            step_idx=step_idx,
            camera_alias="third_person",
            row=third_person_row,
            col=third_person_col,
            t_camera_target=calibration["external"]["matrix"],
            target_frame="base",
            t_base_tcp=t_base_tcp,
            depth_cache=depth_cache,
            k_inv_cache=k_inv_cache,
        )

    if "point_base" not in wrist:
        return {
            "error": wrist.get("error", "wrist back-projection failed"),
            "error_type": wrist.get("error_type", "ValueError"),
            "source": "multi_view_rgbd",
            "step": step_idx,
            "pixel_correspondence": _pixel_correspondence(
                third_person_row,
                third_person_col,
                wrist_row,
                wrist_col,
            ),
            "warnings": _projection_warnings(third, wrist),
            "diagnostics": {
                "fusion_enabled": False,
                "confidence": _confidence_unavailable("wrist projection failed"),
                "third_person": _compact_projection(third),
                "wrist": _compact_projection(wrist),
            },
        }

    point_base = wrist["point_base"]
    point_base_wrist = wrist["point_base"]
    point_base_third = None
    base_point_delta_m = None
    confidence = _confidence_unavailable("third-person correspondence not provided")
    source = "wrist_only"
    fusion_enabled = False
    if third and "point_base" in third:
        point_base_third = third["point_base"]
        wrist_arr = np.asarray(point_base_wrist, dtype=np.float64)
        third_arr = np.asarray(point_base_third, dtype=np.float64)
        base_point_delta_m = float(np.linalg.norm(wrist_arr - third_arr))
        confidence = _confidence_from_delta(base_point_delta_m)
        if confidence["level"] in {"high", "medium"}:
            point_base = _round_vec((wrist_arr + third_arr) * 0.5)
            source = "multi_view_fused"
            fusion_enabled = True
        else:
            source = "wrist_with_low_confidence_third_person_check"

    diagnostics = {
        "fusion_enabled": fusion_enabled,
        "confidence": confidence,
        "wrist": _compact_projection(wrist),
        "third_person": _compact_projection(third),
    }
    if base_point_delta_m is not None:
        diagnostics["base_point_delta_m"] = round(base_point_delta_m, 5)

    result = {
        "point_base": point_base,
        "source": source,
        "step": step_idx,
        "pixel_correspondence": _pixel_correspondence(
            third_person_row,
            third_person_col,
            wrist_row,
            wrist_col,
        ),
        "confidence": confidence,
        "tcp_pose_source": pose_source,
        "warnings": _projection_warnings(third, wrist),
    }
    if point_base_wrist is not None:
        result["point_base_wrist"] = point_base_wrist
    if point_base_third is not None:
        result["point_base_third_person"] = point_base_third
    if base_point_delta_m is not None:
        result["base_point_delta_m"] = round(base_point_delta_m, 5)
    if debug:
        result["tcp_pose_xyzw"] = _round_vec(tcp_pose)
        result["transforms"] = {
            "T_base_to_tcp": _round_matrix(t_base_tcp),
            "note": (
                "Wrist points use the recorded hand-eye pose. Third-person points "
                "use the external calibration and any base-frame offset. Fusion "
                "requires close agreement between both base-frame estimates."
            ),
        }
        result["diagnostics"] = diagnostics
    return result


def _pixel_correspondence(
    third_person_row: int | None,
    third_person_col: int | None,
    wrist_row: int,
    wrist_col: int,
) -> dict[str, list[int] | None]:
    return {
        "third_person": (
            [int(third_person_row), int(third_person_col)]
            if third_person_row is not None and third_person_col is not None
            else None
        ),
        "wrist": [int(wrist_row), int(wrist_col)],
    }


_DEPTH_WINDOW_RADII = (2, 5, 10)
DEPTH_BIMODAL_JUMP_M = 0.04
_DEPTH_FOREGROUND_BAND_M = 0.03


class _DepthSample(NamedTuple):
    depth_m: float
    valid_pixels: int
    source: str
    raw_depth_at_pixel_m: float | None
    foreground_replaced: bool


def _robust_window_depth(
    depth: np.ndarray,
    row: int,
    col: int,
) -> _DepthSample | None:
    """Estimate foreground depth from the first nonempty 5/11/21-pixel window."""
    h, w = depth.shape
    for idx, radius in enumerate(_DEPTH_WINDOW_RADII):
        r0 = max(0, row - radius)
        r1 = min(h, row + radius + 1)
        c0 = max(0, col - radius)
        c1 = min(w, col + radius + 1)
        patch = np.asarray(depth[r0:r1, c0:c1], dtype=np.float64)
        mask = valid_depth(patch) & (patch <= 10.0)
        valid = patch[mask]
        if valid.size == 0:
            continue
        center = float(depth[row, col]) if mask[row - r0, col - c0] else None
        source = (
            "window_5x5"
            if idx == 0
            else f"expanded_window_{2 * radius + 1}x{2 * radius + 1}"
        )
        samples = valid
        replaced = False
        if valid.size >= 4:
            p15, p85 = np.percentile(valid, [15, 85])
            if p85 - p15 > DEPTH_BIMODAL_JUMP_M:
                limit = float(p15) + _DEPTH_FOREGROUND_BAND_M
                foreground = valid[valid <= limit]
                if foreground.size >= 2:
                    samples = foreground
                    replaced = center is not None and center > limit
        return _DepthSample(
            float(np.median(samples)), int(valid.size), source, center, replaced
        )
    return None


def _camera_ray_unit_z(
    *,
    row: int,
    col: int,
    rgb_shape: tuple[int, int],
    k_matrix: np.ndarray,
    k_inv: np.ndarray,
    camera_meta: dict[str, Any],
) -> tuple[np.ndarray, str]:
    """Use the native sampled pixel or the already cropped RLinf image geometry."""
    if "native_size" in camera_meta:
        width, height = camera_meta["native_size"]
        row, col = map_pixel((row, col), rgb_shape, (height, width))
        coeffs = camera_meta["distortion"]
        if "rs_distortion_model" not in camera_meta:
            import cv2

            xy = cv2.undistortPoints(
                np.array([[[col, row]]], dtype=np.float64),
                k_matrix,
                np.asarray(coeffs, dtype=np.float64),
            )[0, 0]
            return np.array([*xy, 1.0]), "opencv"
        model = camera_meta["rs_distortion_model"]
    else:
        height, width = rgb_shape
        raw = camera_meta.get("raw_color_intrinsics")
        model = raw["distortion_model"] if raw else "none"
        coeffs = raw.get("coeffs") if raw else None

    model = model.split(".")[-1]
    if model == "none" or (
        model in {"brown_conrady", "inverse_brown_conrady"}
        and np.array_equal(coeffs, np.zeros(5))
    ):
        return k_inv @ np.array([float(col), float(row), 1.0]), model
    if model not in {
        "brown_conrady",
        "inverse_brown_conrady",
        "ftheta",
        "kannala_brandt4",
    }:
        raise ValueError(f"unsupported deprojection distortion model: {model}")
    import pyrealsense2 as rs

    intrinsics = rs.intrinsics()
    intrinsics.width, intrinsics.height = width, height
    intrinsics.fx, intrinsics.fy = k_matrix[0, 0], k_matrix[1, 1]
    intrinsics.ppx, intrinsics.ppy = k_matrix[0, 2], k_matrix[1, 2]
    intrinsics.model = getattr(rs.distortion, model)
    intrinsics.coeffs = coeffs
    return np.asarray(
        rs.rs2_deproject_pixel_to_point(intrinsics, [col, row], 1.0),
        dtype=np.float64,
    ), model


def _project_view_to_base(
    *,
    meta: dict[str, Any],
    state: EnvState,
    step_idx: int,
    camera_alias: str,
    row: int,
    col: int,
    t_camera_target: np.ndarray,
    target_frame: str,
    t_base_tcp: np.ndarray,
    depth_cache: dict[str, tuple[np.ndarray, Path]] | None = None,
    k_inv_cache: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    try:
        camera_key, camera_name = _resolve_camera_alias(meta, camera_alias)
        camera_meta = _camera_meta_for_key(meta, camera_key, camera_name)
        k_key = "native_intrinsic_K" if "native_size" in camera_meta else "intrinsic_K"
        k_matrix = np.asarray(camera_meta.get(k_key), dtype=np.float64)
        if k_matrix.shape != (3, 3) or not np.isfinite(k_matrix).all():
            raise ValueError(f"{k_key} missing for camera {camera_name}")
        if k_inv_cache is not None and camera_key in k_inv_cache:
            k_inv = k_inv_cache[camera_key]
        else:
            k_inv = np.linalg.inv(k_matrix)
            if k_inv_cache is not None:
                k_inv_cache[camera_key] = k_inv
        depth, depth_path = _load_cached_depth(
            state=state,
            step_idx=step_idx,
            camera_key=camera_key,
            depth_cache=depth_cache,
        )
        if depth.ndim != 2:
            raise ValueError(f"expected 2D depth for {camera_key}, got {depth.shape}")
        dh, dw = depth.shape
        rgb_w, rgb_h = camera_meta.get("rgb_size") or camera_meta.get(
            "output_resolution", (dw, dh)
        )
        if row < 0 or row >= rgb_h or col < 0 or col >= rgb_w:
            raise ValueError(
                f"pixel ({row},{col}) out of bounds for {camera_key} view {rgb_h}x{rgb_w}"
            )
        aligned = camera_meta.get(
            "depth_aligned_to_color", meta.get("depth_aligned_to_color")
        )
        if aligned is False:
            raise ValueError("back-projection requires depth aligned to the RGB view")
        # Native recordings can retain full-resolution depth or sample it with RGB.
        rgb_shape = (rgb_h, rgb_w)
        d_row, d_col = map_pixel((row, col), rgb_shape, depth.shape)
        sample = _robust_window_depth(depth, d_row, d_col)
        if sample is None:
            raise ValueError(
                f"no valid depth near {camera_key} RGB pixel ({row},{col}) "
                f"at depth pixel ({d_row},{d_col}) after neighborhood search"
            )
        ray, distortion_model = _camera_ray_unit_z(
            row=row,
            col=col,
            rgb_shape=rgb_shape,
            k_matrix=k_matrix,
            k_inv=k_inv,
            camera_meta=camera_meta,
        )
        point_camera = ray * sample.depth_m
        point_target = t_camera_target @ np.array([*point_camera, 1.0])
        if target_frame == "base":
            point_base_h = point_target.copy()
            if "offset_base_m" in camera_meta:
                point_base_h[:3] += coerce_vec3(
                    camera_meta["offset_base_m"], name="offset_base_m"
                )
        elif target_frame == "tcp":
            point_base_h = t_base_tcp @ point_target
        else:
            raise ValueError(f"unknown target frame {target_frame!r}")
        return {
            "camera_alias": camera_alias,
            "camera_key": camera_key,
            "camera_name": camera_name,
            "pixel": [int(row), int(col)],
            "depth_m": round(sample.depth_m, 5),
            "depth_source": sample.source,
            "raw_depth_at_pixel_m": (
                round(sample.raw_depth_at_pixel_m, 5)
                if sample.raw_depth_at_pixel_m is not None
                else None
            ),
            "foreground_replaced": sample.foreground_replaced,
            "depth_pixel": [d_row, d_col],
            "valid_depth_pixels": sample.valid_pixels,
            "distortion_model": distortion_model,
            "depth_path": str(depth_path),
            "point_camera": _round_vec(point_camera),
            "point_target": _round_vec(point_target[:3]),
            "point_base": _round_vec(point_base_h[:3]),
            "target_frame": target_frame,
        }
    except Exception as exc:
        return {
            "camera_alias": camera_alias,
            "pixel": [int(row), int(col)],
            "error": str(exc),
            "error_type": type(exc).__name__,
        }


def pose7_to_matrix(pose: list[float] | tuple[float, ...] | np.ndarray) -> np.ndarray:
    """Convert [x, y, z, qx, qy, qz, qw] to a homogeneous transform."""
    arr = np.asarray(pose, dtype=np.float64)
    if arr.shape != (7,):
        raise ValueError(f"expected tcp_pose shape (7,), got {arr.shape}")
    return pose_to_se3(arr, quat_order="xyzw")


def quat_xyzw_to_matrix(quat: np.ndarray) -> np.ndarray:
    """Convert an xyzw quaternion to a 3x3 rotation matrix."""
    quat = np.asarray(quat, dtype=np.float64)
    norm = float(np.linalg.norm(quat))
    if norm <= 0:
        raise ValueError("zero-norm quaternion")
    return unit_quat_to_rotmat(quat / norm, quat_order="xyzw")


def quat_wxyz_to_matrix(values: dict[str, Any]) -> np.ndarray:
    """Convert YAML qw/qx/qy/qz fields to a 3x3 rotation matrix."""
    return quat_xyzw_to_matrix(
        np.array(
            [
                float(values["qx"]),
                float(values["qy"]),
                float(values["qz"]),
                float(values["qw"]),
            ],
            dtype=np.float64,
        )
    )


def _normalize_pixel_requests(
    *,
    third_person_row: int | None,
    third_person_col: int | None,
    wrist_row: int | None,
    wrist_col: int | None,
    pixels: list[dict[str, Any]] | None,
) -> list[dict[str, int | None]]:
    if pixels is not None:
        if not isinstance(pixels, list) or not pixels:
            raise ValueError("pixels must be a non-empty list")
        return [
            _normalize_pixel_request(item, index=idx) for idx, item in enumerate(pixels)
        ]

    values = {"wrist_row": wrist_row, "wrist_col": wrist_col}
    missing = [name for name, value in values.items() if value is None]
    if missing:
        raise ValueError(
            "single-point call is missing required fields: " + ", ".join(missing)
        )
    if (third_person_row is None) != (third_person_col is None):
        raise ValueError(
            "third_person_row and third_person_col must be provided together"
        )
    return [
        {
            "third_person_row": (
                int(third_person_row) if third_person_row is not None else None
            ),
            "third_person_col": (
                int(third_person_col) if third_person_col is not None else None
            ),
            "wrist_row": int(wrist_row),
            "wrist_col": int(wrist_col),
        }
    ]


def _normalize_pixel_request(
    item: dict[str, Any], *, index: int
) -> dict[str, int | None]:
    if not isinstance(item, dict):
        raise ValueError(f"pixels[{index}] must be an object")
    third = item.get("third_person")
    wrist = item.get("wrist")
    if third is None and (
        item.get("third_person_row") is not None
        or item.get("third_person_col") is not None
    ):
        third = [item.get("third_person_row"), item.get("third_person_col")]
    if wrist is None:
        wrist = [item.get("wrist_row"), item.get("wrist_col")]
    wrist_row, wrist_col = _coerce_pixel_pair(wrist, name=f"pixels[{index}].wrist")
    if third is None:
        third_row = None
        third_col = None
    else:
        third_row, third_col = _coerce_pixel_pair(
            third,
            name=f"pixels[{index}].third_person",
        )
    return {
        "third_person_row": third_row,
        "third_person_col": third_col,
        "wrist_row": wrist_row,
        "wrist_col": wrist_col,
    }


def _coerce_pixel_pair(value: Any, *, name: str) -> tuple[int, int]:
    if not isinstance(value, list | tuple) or len(value) != 2:
        raise ValueError(f"{name} must be [row, col]")
    try:
        return int(value[0]), int(value[1])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain integer row/col values") from exc


def _resolve_camera_alias(meta: dict[str, Any], alias: str) -> tuple[str, str | None]:
    observation_map = meta.get("observation_camera_map") or {}
    cameras = meta.get("cameras") or {}
    if alias in {"third_person", "external", "extra_0", "agentview"}:
        camera_key = "extra_0"
        camera_name = observation_map.get(camera_key)
        if camera_name is None:
            extras = [
                name for name in sorted(cameras) if name != observation_map.get("main")
            ]
            camera_name = extras[0] if extras else None
        return camera_key, camera_name
    if alias in {"wrist", "main"}:
        camera_key = "main"
        camera_name = observation_map.get(camera_key)
        if camera_name is None:
            wrist_names = [name for name in sorted(cameras) if "wrist" in name.lower()]
            camera_name = wrist_names[0] if wrist_names else None
        return camera_key, camera_name
    raise ValueError(f"unsupported camera alias {alias!r}")


def _camera_meta_for_key(
    meta: dict[str, Any],
    camera_key: str,
    camera_name: str | None,
) -> dict[str, Any]:
    cameras = meta.get("cameras") or {}
    if camera_name and camera_name in cameras:
        return cameras[camera_name]
    if camera_key in cameras:
        return cameras[camera_key]
    raise ValueError(
        f"camera metadata not found for key={camera_key!r}, name={camera_name!r}"
    )


def _depth_artifact_path(
    state: EnvState,
    step_idx: int,
    camera_key: str,
) -> Path:
    depth_name = _CAMERA_ARTIFACTS[camera_key][1]
    depth_path = state.artifact_path(depth_name, step=step_idx)
    if not depth_path.exists():
        raise ValueError(f"depth artifact not found: {depth_path}")
    return depth_path


def _load_cached_depth(
    *,
    state: EnvState,
    step_idx: int,
    camera_key: str,
    depth_cache: dict[str, tuple[np.ndarray, Path]] | None,
) -> tuple[np.ndarray, Path]:
    if depth_cache is not None and camera_key in depth_cache:
        return depth_cache[camera_key]
    depth_path = _depth_artifact_path(state, step_idx, camera_key)
    depth = np.asarray(np.load(depth_path), dtype=np.float32)
    if depth_cache is not None:
        depth_cache[camera_key] = (depth, depth_path)
    return depth, depth_path


def _wrist_pose(record_state: dict[str, Any]) -> tuple[list[float], str]:
    """Hand-eye calibration follows the controller EE, even for an offset tool tip."""
    raw = (record_state or {}).get("raw_base_state") or {}
    if raw.get("ee_pose") is not None:
        return [float(v) for v in raw["ee_pose"]], "raw_base_state.ee_pose"
    pose = raw.get("tcp_pose")
    if pose is None:
        raise ValueError("recorded state is missing raw_base_state.tcp_pose")
    return [float(v) for v in pose], "RLinf raw_base_state.tcp_pose"


def _calibration_entry(bundle: dict[str, Any], name: str) -> dict[str, Any]:
    if name not in bundle:
        raise ValueError(
            f"Franka calibration missing the {name!r} camera entry (expected "
            "under perception.calibration in the robot config)"
        )
    return bundle[name]


def _normalize_calibration(path: Path, data: dict[str, Any]) -> dict[str, Any]:
    params = data["parameters"]
    transform = data["transformation"]
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = quat_wxyz_to_matrix(transform)
    matrix[:3, 3] = [
        float(transform["x"]),
        float(transform["y"]),
        float(transform["z"]),
    ]
    return {
        "path": str(path),
        "source_name": data.get("source_name"),
        "parameters": params,
        "matrix": matrix,
        "base_frame": (
            params.get("robot_effector_frame")
            if params.get("eye_on_hand")
            else params.get("robot_base_frame")
        ),
        "tracking_base_frame": params.get("tracking_base_frame"),
        "eye_on_hand": bool(params.get("eye_on_hand")),
    }


def _compact_calibration(item: dict[str, Any]) -> dict[str, Any]:
    matrix = item["matrix"]
    return {
        "path": item["path"],
        "eye_on_hand": item["eye_on_hand"],
        "base_frame": item["base_frame"],
        "tracking_base_frame": item["tracking_base_frame"],
        "translation": _round_vec(matrix[:3, 3], ndigits=6),
        "matrix_maps": "camera_frame_point -> base_frame_point",
    }


def _compact_projection(result: dict[str, Any] | None) -> dict[str, Any] | None:
    if result is None:
        return None
    keys = [
        "camera_alias",
        "camera_key",
        "camera_name",
        "pixel",
        "depth_m",
        "raw_depth_at_pixel_m",
        "foreground_replaced",
        "point_base",
        "target_frame",
        "error",
        "error_type",
    ]
    return {key: result[key] for key in keys if key in result}


def _confidence_from_delta(delta_m: float) -> dict[str, Any]:
    delta = float(delta_m)
    if delta <= 0.015:
        level = "high"
    elif delta <= 0.03:
        level = "medium"
    elif delta <= 0.06:
        level = "low"
    else:
        level = "very_low"
    score = max(0.0, min(1.0, 1.0 - delta / 0.08))
    return {
        "score": round(score, 3),
        "level": level,
        "base_point_delta_m": round(delta, 5),
        "meaning": (
            "Confidence is based on disagreement between independently "
            "back-projected wrist and third-person base-frame points."
        ),
    }


def _confidence_unavailable(reason: str) -> dict[str, Any]:
    return {
        "score": None,
        "level": "unavailable",
        "reason": reason,
    }


def _aggregate_points(points: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not points:
        return None
    arr = np.asarray([point["point_base"] for point in points], dtype=np.float64)
    confidence_scores = [
        point.get("confidence", {}).get("score")
        for point in points
        if isinstance(point.get("confidence", {}).get("score"), int | float)
    ]
    deltas = [
        point.get("base_point_delta_m")
        for point in points
        if isinstance(point.get("base_point_delta_m"), int | float)
    ]
    return {
        "point_base_mean": _round_vec(arr.mean(axis=0)),
        "point_base_median": _round_vec(np.median(arr, axis=0)),
        "confidence_score_mean": (
            round(float(np.mean(confidence_scores)), 3) if confidence_scores else None
        ),
        "base_point_delta_mean_m": (
            round(float(np.mean(deltas)), 5) if deltas else None
        ),
    }


def _projection_warnings(
    third: dict[str, Any] | None,
    wrist: dict[str, Any],
) -> list[str]:
    warnings = []
    if third and "error" in third:
        warnings.append(f"third_person back-projection failed: {third['error']}")
    if "error" in wrist:
        warnings.append(f"wrist back-projection failed: {wrist['error']}")
    for view in (wrist, third):
        if view and view.get("foreground_replaced"):
            warnings.append(
                f"{view['camera_alias']} replaced center depth "
                f"{view['raw_depth_at_pixel_m']} m with foreground depth {view['depth_m']} m"
            )
    if third and "point_base" in third and "point_base" in wrist:
        delta = float(
            np.linalg.norm(
                np.asarray(third["point_base"]) - np.asarray(wrist["point_base"])
            )
        )
        if delta > 0.06:
            warnings.append(
                f"third_person/wrist base-frame estimates differ by {delta:.3f}m; "
                "treat this correspondence as low confidence"
            )
    return warnings


def _round_vec(vec: Any, ndigits: int = 5) -> list[float]:
    return [round(float(v), ndigits) for v in np.asarray(vec).reshape(-1).tolist()]


def _round_matrix(matrix: Any, ndigits: int = 6) -> list[list[float]]:
    arr = np.asarray(matrix, dtype=np.float64)
    return [[round(float(value), ndigits) for value in row] for row in arr.tolist()]
