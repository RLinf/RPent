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


"""Offline tool inputs and independent surface references for a recorded target."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rpent.session import EnvState

import numpy as np
from scipy.ndimage import distance_transform_edt

from tool_test.mesh_reference import section_radii


@dataclass
class Case:
    """One invocation and its independent back-projection reference, if applicable."""

    mode: str
    inputs: dict
    expected: dict | None = None


def cases(tool: str, sample: dict, truth: dict) -> list[Case]:
    """Build deterministic requests on the primary camera's native pixel grid."""
    query = sample["query"]
    if tool == "geometry":
        result = []
        for mode in sample.get("geometry_modes", ()):
            if mode in ("surface_point", "visible_region"):
                inputs = {"query": query, "measurement": mode}
            else:
                target = (
                    f"the top face of {query}"
                    if mode in ("plane", "plane_normal")
                    else query
                )
                inputs = {"query": target, "required_geometry": [mode]}
            result.append(Case(mode, inputs))
        return result
    mask, pixels, xyz = truth["mask"], truth["pixels"], truth["xyz"]
    if not len(pixels):
        raise ValueError("The primary target must have independent ray hits")
    shape = list(mask.shape)
    matched = np.zeros(mask.shape, bool)
    matched[tuple(pixels.T)] = True
    # A target may continue beyond the image. Keep the prompt and its box on-frame.
    interior = distance_transform_edt(np.pad(matched, 1))[1:-1, 1:-1]
    row, col = map(int, np.unravel_index(interior.argmax(), mask.shape))
    if tool == "segment":
        point = {"image_shape": shape, "point": [row, col]}
        return [
            Case("point", point),
            Case("prompt", {"prompt": query}),
            Case("text_with_point_check", {"prompt": query, **point}),
        ]

    rng = np.random.default_rng(sample["point_seed"])

    def points(mode, indices, *, scale=1, threshold=None):
        native = pixels[indices]
        selection = {
            "image_shape": [n // scale for n in shape],
            "points_rc": (native // scale).tolist(),
        }
        expected = xyz[indices].tolist()
        if threshold is not None:
            selection["height_m"] = [threshold, None]
            expected = [
                p if np.dot(p, truth["up"]) >= threshold else None for p in expected
            ]
        return Case(
            mode,
            {"selection": selection},
            {"points_rc": native.tolist(), "samples_xyz": expected},
        )

    # A square strictly inside the matched mask excludes background and unmatched edge rays.
    radius = max(1, int(interior[row, col] / 2))
    box = [row - radius, col - radius, row + radius + 1, col + radius + 1]
    region = xyz[
        (abs(pixels[:, 0] - row) <= radius) & (abs(pixels[:, 1] - col) <= radius)
    ]
    if len(region) != (2 * radius + 1) ** 2:
        raise ValueError("No fully ray-matched interior box for this target")
    center = np.median(region, axis=0)
    surface = region[np.linalg.norm(region - center, axis=1).argmin()]
    heights = xyz @ truth["up"]
    batch = [heights.argmin(), rng.integers(len(xyz)), heights.argmax()]
    # A quarter-size selection reads native pixel 4*i+2 on both axes.
    scaled = np.flatnonzero(np.all(pixels % 4 == 2, axis=1))
    if any(n % 4 for n in shape) or not len(scaled):
        raise ValueError("Quarter-resolution mode needs a matching native pixel center")
    return [
        points("point", [rng.integers(len(xyz))]),
        points("batch", batch),
        Case(
            "box",
            {"selection": {"image_shape": shape, "box_rc": box}},
            {
                "surface_xyz": surface,
                "visible_bounds_xyz": [region.min(0), region.max(0)],
            },
        ),
        points(
            "height_filter", batch, threshold=float((heights.min() + heights.max()) / 2)
        ),
        points("scaled", [rng.choice(scaled)], scale=4),
    ]


def _error_cm(actual, expected, *, components=False):
    a, b = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    if a.shape != b.shape or not np.isfinite(a).all():
        raise ValueError("Missing or invalid predicted coordinates")
    delta = a - b
    distances = np.abs(delta) if components else np.linalg.norm(delta, axis=-1)
    return float(100 * distances.mean())


def _unit(v):
    v = np.asarray(v, dtype=float)
    if v.shape != (3,) or not np.isfinite(v).all() or np.linalg.norm(v) < 1e-10:
        raise ValueError("Expected a finite, nonzero 3D direction")
    return v / np.linalg.norm(v)


def _angle(a, b, directed=False):
    cosine = _unit(a) @ _unit(b)
    return float(
        np.degrees(np.arccos(np.clip(cosine if directed else abs(cosine), -1, 1)))
    )


def _fit_errors(mode, value, target, camera):
    if mode in ("top_corners", "cuboid_corners"):
        corners = np.asarray(target)
        roof = corners[:4]
        far, near = np.argsort(roof @ -camera[:3, 2], kind="stable").reshape(2, 2)
        order = np.r_[
            far[np.argsort(roof[far] @ camera[:3, 0])],
            near[np.argsort(roof[near] @ camera[:3, 0])],
        ]
        if mode == "cuboid_corners":
            order = np.r_[order, order + 4]
        return {"corner_error_cm": _error_cm(value, corners[order])}
    if mode == "rim_extrema":
        n = _unit(target["normal"])
        right = _unit(camera[:3, 0] - (camera[:3, 0] @ n) * n)
        near = np.cross(n, right)
        if near @ -camera[:3, 2] < 0:
            near = -near
        points = target["center"] + target["radius"] * np.array(
            [-right, right, near, -near]
        )
        return {"extrema_error_cm": _error_cm(value, points)}
    if mode == "axis":
        direction = _unit(target["direction"])
        delta = np.asarray(value["point"]) - target["point"]
        return {
            "axis_offset_cm": 100 * float(np.linalg.norm(np.cross(delta, direction))),
            "angle_error_deg": _angle(
                value["direction"], direction, value["sign"] == "bottom_to_rim"
            ),
        }
    if mode == "body_radii":
        ends = np.asarray(value["axis_point"]) + np.outer(
            value["axial_range"], _unit(value["axis_direction"])
        )
        h = (ends - target["origin"]) @ target["direction"]
        low, high = target["range_m"]
        clipped = np.clip(h, low, high)
        r = section_radii(target["sections"], clipped)
        return {
            "radius_error_cm": _error_cm(value["radii"], r, components=True),
            "axial_overrun_cm": 100 * float(np.max(abs(h - clipped))),
        }
    if mode == "plane_normal":
        return {"angle_error_deg": _angle(value, target)}
    if mode == "plane":
        normal = _unit(value["normal"])
        return {
            "angle_error_deg": _angle(normal, target["normal"]),
            "plane_offset_cm": 100
            * abs(float((np.asarray(target["point"]) - value["point"]) @ normal)),
        }
    if mode == "top_size":
        return {"size_error_cm": _error_cm(value, target, components=True)}
    if mode in (
        "height",
        "object_height",
        "supported_height",
        "height_above_support",
        "inner_rim_radius",
        "rim_radius",
        "radius",
    ):
        key = "radius_error_cm" if "radius" in mode else "height_error_cm"
        return {key: _error_cm(value, target, components=True)}
    return {"position_error_cm": _error_cm(value, target)}


def score(
    tool: str, case: Case, data: dict, truth: dict, state: "EnvState"
) -> tuple[str | None, dict[str, float]]:
    """Return the failure reason and all measurable metrics for this call."""
    reason = data.get("error") or data.get("reason") or data.get("status")
    if data.get("status") == "error":
        return reason, {}
    if tool == "back_project":
        expected = case.expected
        if data["status"] != "sampled":
            return reason, {}
        if case.mode == "box":
            return None, {
                "position_error_cm": _error_cm(
                    data["surface_xyz"], expected["surface_xyz"]
                ),
                "bounds_corner_error_cm": _error_cm(
                    data["visible_bounds_xyz"], expected["visible_bounds_xyz"]
                ),
            }
        actual, target = data["samples_xyz"], expected["samples_xyz"]
        if data["points_rc"] != expected["points_rc"] or [
            p is None for p in actual
        ] != [p is None for p in target]:
            return "pixel_or_filtered_slot_mismatch", {}
        return None, {
            "position_error_cm": _error_cm(
                [p for p in actual if p is not None],
                [p for p in target if p is not None],
            )
        }
    if tool == "segment":
        if not data["found"]:
            return reason or "not_found", {"mask_iou": 0.0}
        mask = truth["mask"]
        predicted = state.load(data["mask_artifact"], step=data["step"])
        if predicted.shape != mask.shape or predicted.dtype != np.bool_:
            raise ValueError("Prediction must be a boolean mask on the GT pixel grid")
        metrics = {
            "mask_iou": float((mask & predicted).sum() / (mask | predicted).sum())
        }
        if data["world_xyz"] is None:
            return "missing_world_xyz", metrics
        metrics["position_error_cm"] = _error_cm(
            data["world_xyz"], truth["median_world_m"]
        )
        return (
            None if metrics["mask_iou"] > 0 else "mask_disjoint_from_target"
        ), metrics

    gt = truth["geometry"]
    if case.mode not in gt:
        return "target_not_visible_in_result_view", {}
    if "required_geometry" in case.inputs:
        field = data.get("geometry", {}).get(case.mode, {})
        accepted = field.get("fit_accepted", False)
        metrics = {}
        if field.get("value") is not None:
            metrics = _fit_errors(
                case.mode, field["value"], gt[case.mode], truth["direction_camera"]
            )
            if accepted:
                return None, metrics
        failure = (
            field.get("reason")
            or ", ".join(field.get("warnings", []))
            or reason
            or "no_fit"
        )
        return failure, {"inspection_" + k: v for k, v in metrics.items()}
    if data["status"] != "usable":
        return reason, {}
    if case.mode == "surface_point":
        point = np.asarray(data["world_xyz"], dtype=float)
        hits = truth["xyz"]
        nearest = np.linalg.norm(hits - point, axis=1).argmin()
        return None, {"surface_error_cm": _error_cm(point, hits[nearest])}
    region = gt["visible_region"]
    return None, {
        "position_error_cm": _error_cm(data["world_xyz"], region["position"]),
        "bounds_corner_error_cm": _error_cm(
            data["visible_bounds_xyz"], region["bounds"]
        ),
    }
