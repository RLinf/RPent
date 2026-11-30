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

"""Sparse RGB-only surface estimates from contemporaneous calibrated cameras."""

from __future__ import annotations

import hashlib
import json
from typing import Annotated, Literal

import numpy as np
from pydantic import Field

from rpent.session import EnvState
from rpent.tools import ToolResult, tool
from rpent.tools.base import tool_error

VIEWS = ("head", "left_wrist", "right_wrist")


def _view(rgb: np.ndarray, meta: dict, table_z: float):
    from robots.robodojo._vendor import agp_zmatch as matcher

    k = np.asarray(meta["intrinsic_matrix"], dtype=float)
    t = np.asarray(meta["extrinsic_matrix"], dtype=float)
    if (
        k.shape != (3, 3)
        or t.shape != (4, 4)
        or not np.isfinite(k).all()
        or not np.isfinite(t).all()
        or k[0, 0] <= 0
        or k[1, 1] <= 0
        or not np.allclose(t[3], [0, 0, 0, 1])
        or not np.allclose(t[:3, :3].T @ t[:3, :3], np.eye(3), atol=1e-4)
    ):
        raise ValueError(
            "Expected finite intrinsics and rigid camera-to-world USD transform"
        )
    if rgb.ndim != 3 or rgb.shape[2] < 3 or min(rgb.shape[:2]) < 32:
        raise ValueError("Expected RGB image at least 32 by 32 pixels")
    # Matcher uses continuous pixel centres; shift K and query pixels together.
    k = k.copy()
    k[:2, 2] += 0.5
    t = t @ np.diag([1.0, -1.0, -1.0, 1.0])
    t[2, 3] -= table_z
    return matcher.View(rgb[..., :3], k, t)


def _paired_point(source, target, source_uv, target_uv):
    """Intersect two forward calibrated rays; consistency is not correspondence."""
    rays = [
        camera.T[:3, :3] @ np.linalg.solve(camera.K, [*uv, 1.0])
        for camera, uv in ((source, source_uv), (target, target_uv))
    ]
    a, b = [ray / np.linalg.norm(ray) for ray in rays]
    sine = float(np.linalg.norm(np.cross(a, b)))
    if sine < 0.05:
        raise ValueError("paired rays are nearly parallel")
    origin_a, origin_b = source.T[:3, 3], target.T[:3, 3]
    lengths = np.linalg.lstsq(
        np.column_stack((a, -b)), origin_b - origin_a, rcond=None
    )[0]
    if min(lengths) <= 0:
        raise ValueError("paired point is behind a camera")
    pa, pb = origin_a + lengths[0] * a, origin_b + lengths[1] * b
    gap = float(np.linalg.norm(pa - pb))
    if gap > 0.003:
        raise ValueError("paired rays disagree by more than 3 mm")
    return (pa + pb) / 2, {"ray_gap_m": gap, "crossing_sine": sine}


@tool(readonly=True, exclude=("state",))
def estimate_rgb_xyz(
    state: EnvState,
    view: Literal["head", "left_wrist", "right_wrist"],
    pixels: Annotated[list[list[int]], Field(min_length=1, max_length=8)],
    step: int = -1,
    table_z_m: float = 0.765,
    paired_view: Literal["head", "left_wrist", "right_wrist"] | None = None,
    paired_pixels: list[list[float]] | None = None,
) -> ToolResult:
    """Estimate visible surface xyz from same-frame RGB and calibration, without depth.

    Pixels are [row,column] in the selected saved view. table_z_m is the known
    table height in world metres; default 0.765 applies to the standard scene.
    Automatic matching searches 5 mm below to 200 mm above that plane. Returns
    candidate estimates, not measured depth or object centres. Inspect numbered
    source/matched pixels in the returned overlays before using a candidate.
    Matching can be wrong despite passing consistency checks. Uncertain points
    have no xyz: obtain a view where the same surface is visible, then requery.
    This tool never refreshes images or moves the robot.
    If automatic matching fails, optionally supply paired_view and paired_pixels
    identifying the SAME physical surface points in another view at this step.
    Paired pixels are [row,column], may be fractional, and must match pixels in
    length/order. Small ray residuals do not prove that the selected points agree.
    """
    from PIL import Image, ImageDraw

    from robots.robodojo._vendor import agp_zmatch as matcher

    if view not in VIEWS or not np.isfinite(table_z_m):
        return tool_error(
            "invalid_query", "Expected a supported view and finite table height"
        )
    if not 1 <= len(pixels) <= 8 or any(
        len(p) != 2 or any(type(v) is not int for v in p) for p in pixels
    ):
        return tool_error("invalid_pixels", "Provide 1–8 integer [row,column] pairs")
    try:
        record = state.get(step)
    except (IndexError, KeyError, ValueError) as exc:
        return tool_error("missing_frame", str(exc))
    actual_step = record.step_idx
    cameras, images, unavailable = {}, {}, {}
    for name in VIEWS:
        rgb_name, meta_name = f"cam_{name}.png", f"{name}_camera_meta.json"
        if rgb_name not in record.artifacts or meta_name not in record.artifacts:
            unavailable[name] = "same-frame RGB or calibration unavailable"
            continue
        try:
            rgb = np.asarray(state.load(rgb_name, step=actual_step))
            meta = state.load(meta_name, step=actual_step)
            cameras[name] = _view(rgb, meta, table_z_m)
            images[name] = Image.fromarray(rgb[..., :3].astype(np.uint8))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            unavailable[name] = str(exc)
    if view not in cameras:
        return tool_error(
            "missing_calibration",
            "Source RGB/calibration unavailable",
            detail=unavailable,
        )
    h, w = cameras[view].shape
    if any(not (0 <= r < h and 0 <= c < w) for r, c in pixels):
        return tool_error(
            "invalid_pixels", f"Pixels must be within rows 0–{h - 1}, columns 0–{w - 1}"
        )
    if paired_view is not None or paired_pixels is not None:
        if paired_view == view or paired_view not in cameras or paired_pixels is None:
            return tool_error(
                "invalid_pair", "Provide another available view and matching pixels"
            )
        try:
            paired = np.asarray(paired_pixels, dtype=float)
        except (TypeError, ValueError):
            return tool_error("invalid_pair", "Provide numeric [row,column] pairs")
        ph, pw = cameras[paired_view].shape
        if (
            paired.shape != (len(pixels), 2)
            or not np.isfinite(paired).all()
            or (paired < 0).any()
            or (paired[:, 0] >= ph).any()
            or (paired[:, 1] >= pw).any()
        ):
            return tool_error(
                "invalid_pair",
                "Paired pixels must match the source count and image bounds",
            )
    rows = []
    for i, (r, c) in enumerate(pixels):
        source = cameras[view]
        point = np.array([c + 0.5, r + 0.5])
        attempts, candidates = [], []
        for name, target in cameras.items():
            if name == view:
                continue
            if paired_view is not None:
                if name != paired_view:
                    continue
                uv = paired[i, ::-1] + 0.5
                try:
                    xyz, diagnostics = _paired_point(source, target, point, uv)
                    xyz[2] += table_z_m
                    candidates.append((name, xyz, uv))
                    attempts.append(
                        {"view": name, "status": "candidate", **diagnostics}
                    )
                except ValueError as exc:
                    attempts.append(
                        {"view": name, "status": "uncertain", "reason": str(exc)}
                    )
                continue
            match = matcher.match_height(source, target, point)
            attempts.append(
                {
                    "view": name,
                    **{
                        k: match.get(k)
                        for k in ("status", "peak", "margin", "lr_h", "h")
                    },
                }
            )
            if match["status"] != "match":
                continue
            xyz = matcher.ray_point(source.K, source.T, point, match["h"])
            uv = matcher.back_point(source, target, point, match["h"])
            xyz[2] += table_z_m
            candidates.append((name, xyz, uv))
        # Two independently accepted partners should not disagree substantially.
        conflict = (
            len(candidates) == 2
            and np.linalg.norm(candidates[0][1] - candidates[1][1]) > 0.01
        )
        entry = {
            "pixel_rc": [r, c],
            "status": "uncertain",
            "world_xyz": None,
            "attempts": attempts,
            "method": "explicit_correspondence"
            if paired_view is not None
            else "automatic_matching",
        }
        if candidates and not conflict:
            name, xyz, uv = candidates[0]
            entry.update(
                status="candidate",
                world_xyz=xyz.tolist(),
                matched_view=name,
                matched_pixel_rc=[uv[1] - 0.5, uv[0] - 0.5],
            )
            d = ImageDraw.Draw(images[name])
            u, v = uv[0] - 0.5, uv[1] - 0.5
            d.ellipse((u - 4, v - 4, u + 4, v + 4), outline="yellow", width=2)
            d.text((u + 6, v), str(i), fill="yellow")
        else:
            entry["reason"] = (
                "partner_views_disagree" if conflict else "no_consistent_match"
            )
        d = ImageDraw.Draw(images[view])
        d.ellipse((c - 4, r - 4, c + 4, r + 4), outline="cyan", width=2)
        d.text((c + 6, r), str(i), fill="cyan")
        rows.append(entry)
    data = {
        "source": "rgb_multiview_estimate",
        "step_idx": actual_step,
        "view": view,
        "table_z_m": table_z_m,
        "points": rows,
        "unavailable_views": unavailable,
        "warning": "Candidate does not guarantee accuracy. Inspect matching overlays; no depth was read.",
    }
    tag = hashlib.sha256(
        json.dumps([view, pixels, table_z_m, paired_view, paired_pixels]).encode()
    ).hexdigest()[:12]
    overlays = []
    for name, im in images.items():
        artifact = f"rgb_match_{tag}_{name}.png"
        if state.save(artifact, np.asarray(im), step=actual_step) is None:
            raise OSError(f"Could not save {artifact}")
        overlays.append({"view": name, "artifact": artifact})
    data["overlays"] = overlays
    artifact = f"rgb_match_{tag}.json"
    if state.save(artifact, data, step=actual_step) is None:
        raise OSError(f"Could not save {artifact}")
    return ToolResult(
        data=data,
        images=[state.load_bytes(x["artifact"], step=actual_step) for x in overlays],
    )
