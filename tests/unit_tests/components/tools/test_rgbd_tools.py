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

"""Offline contracts for calibrated measurements and target identity."""

import io
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from components.models.molmo.client import MolmoResult
from components.models.sam3.client import Sam3Result
from components.tools.rgbd.geometry.geometry_tool import GeometryTool
from components.tools.rgbd.geometry.local_point_agent import LocalPointAgent
from components.tools.rgbd.observation import GeometryObservation
from rpent.session import EnvState


def test_back_project_measures_declared_raster_without_claiming_identity():
    from components.tools.rgbd.back_project import back_project
    from components.tools.rgbd.observation import GeometryObservation

    h, w = 24, 32
    rr, cc = np.indices((h, w))
    xyz = np.stack((cc / 100, 1 + rr / 100, np.zeros_like(rr)), axis=-1)
    valid = np.ones((h, w), bool)
    valid[3, 5] = False
    obs = GeometryObservation(
        "overhead",
        0,
        "rotated",
        np.zeros((h, w, 3), np.uint8),
        world_xyz=xyz,
        valid_mask=valid,
        up_direction=np.array([0.0, 1.0, 0.0]),
    )
    source = SimpleNamespace(get_observation=lambda **_: obs)

    def run(selection):
        return back_project(
            camera="overhead", step=0, selection=selection, observations=source
        ).data

    result = run({"image_shape": [12, 16], "points_rc": [[1, 2], [3, 4]]})
    assert result["status"] == "sampled" and "world_xyz" not in result
    assert result["samples_xyz"] == [None, xyz[7, 9].tolist()]
    points = {"image_shape": [12, 16], "points_rc": [[1, 2], [3, 4], [5, 6]]}
    filtered = run({**points, "height_m": [1.07, 1.07]})
    assert filtered["samples_xyz"] == [None, xyz[7, 9].tolist(), None]
    assert filtered["n_height_filtered"] == 1
    empty_points = run({**points, "height_m": [2, None]})
    assert empty_points["reason"] == "no_selected_points_in_height_interval"
    assert empty_points["status"] == "need_observation"
    assert empty_points["samples_xyz"] == [None, None, None]
    assert "low <= high" in run({**points, "height_m": [2, 1]})["error"]
    for bad, diagnostic in (
        ({"points_rc": [[1, 2], [1, 16]]}, "[1, 16] at index 1"),
        ({"box_rc": [4, 4, 13, 16]}, "bottom <= 12"),
    ):
        invalid = run({"image_shape": [12, 16], **bad})
        assert diagnostic in invalid["error"] and "[12, 16]" in invalid["error"]
        assert "surface_xyz" not in invalid and "samples_xyz" not in invalid
    sampled = run(
        {"image_shape": [24, 32], "box_rc": [2, 4, 12, 20], "height_m": [1.06, 1.08]}
    )
    assert sampled["n_valid"] == 48 and 1.06 <= sampled["surface_xyz"][1] <= 1.08
    assert run({"image_shape": [12, 12], "points_rc": [[1, 1]]})["status"] == "error"
    empty = run(
        {"image_shape": [24, 32], "box_rc": [2, 4, 12, 20], "height_m": [3.0, 4.0]}
    )
    assert empty["status"] == "need_observation" and "surface_xyz" not in empty


def test_text_segmentation_checks_the_positive_point_on_the_native_mask(tmp_path):
    from components.tools.rgbd.segment import SegmentTool

    xyz = np.ones((6, 8, 3))
    state = EnvState(tmp_path)
    with state.record_step(state={}):
        pass
    frame = GeometryObservation(
        "overhead", 0, "table", np.zeros((6, 8, 3), np.uint8), world_xyz=xyz
    )
    source = SimpleNamespace(get_observation=lambda **_: frame)
    mask = np.zeros((6, 8), dtype=bool)
    mask[2:, 4:] = True
    prompts = []

    def infer(image, *, text_prompt, point, min_score):
        prompts.append((text_prompt, point))
        return Sam3Result(found=text_prompt == "cup", score=0.9, mask=mask)

    tool = SegmentTool(
        observations=source, state=state, segmenter=SimpleNamespace(segment=infer)
    )
    args = {"camera": frame.camera, "image_shape": [3, 4]}
    text_only = tool.segment(**args, prompt="cup").data
    accepted = tool.segment(**args, prompt="cup", point=[1, 2]).data
    assert accepted["mode"] == "text_with_point_check" and accepted["point"] == [3, 5]
    assert accepted["segment_artifact"].startswith("segment_")
    unscaled = tool.segment(camera=frame.camera, prompt="cup", point=[1, 2]).data
    assert unscaled["status"] == "error" and "image_shape" in unscaled["error"]
    assert accepted["world_xyz"] == text_only["world_xyz"] == [1.0, 1.0, 1.0]
    assert state.load(accepted["mask_artifact"], step=0)[3, 5]
    for prompt, point, reason in (
        ("cup", [0, 2], "text_mask_misses_positive_point"),
        ("unseen object", [1, 2], "segmenter found no mask"),
    ):
        rejected = tool.segment(**args, prompt=prompt, point=point)
        assert rejected.data["status"] == "need_observation"
        assert not rejected.data["found"] and rejected.data["reason"] == reason
        assert (
            rejected.data["mask_artifact"] is None
            and rejected.data["world_xyz"] is None
        )
        assert not rejected.images
    invalid = tool.segment(**args, point=[3, 2]).data
    assert invalid["status"] == "error" and "rows 0..2" in invalid["error"]
    negative = tool.segment(**args, prompt="cup", point=[-1, 0]).data
    assert negative["status"] == "error"
    assert prompts == [
        ("cup", None),
        ("cup", None),
        ("cup", None),
        ("unseen object", None),
    ]


@pytest.mark.parametrize(("camera", "step"), [("wrist", 0), ("agentview", 1)])
def test_geometry_rejects_a_frame_from_a_different_camera_or_step(
    tmp_path, camera, step
):
    observation = GeometryObservation(
        camera,
        step,
        "table",
        np.zeros((1, 1, 3), np.uint8),
        world_xyz=np.ones((1, 1, 3)),
    )
    state = EnvState(tmp_path)
    with state.record_step(state={}):
        pass
    tool = GeometryTool(
        state=state,
        observations=SimpleNamespace(get_observation=lambda **_: observation),
        grounder=SimpleNamespace(),
    )
    result = tool.geometry(
        "cup",
        "agentview",
        object_prompt="cup",
        required_geometry=["ring_center"],
    ).data
    assert result["code"] == "observation_unavailable"
    assert (result["camera"], result["step"]) == ("agentview", 0)


def test_geometry_overlay_and_cache_follow_the_selected_object_and_source_step(
    tmp_path,
):
    rows, cols = np.indices((60, 100))
    left = np.hypot(rows - 30, cols - 22) <= 14
    right = np.hypot(rows - 30, cols - 72) <= 14
    rgb = np.full((*rows.shape, 3), 140, np.uint8)
    rgb[left | right] = [255, 0, 0]
    xyz = np.stack((cols * 0.002, rows * 0.002, (left | right) * 0.038), axis=-1)
    pose = np.diag([1.0, -1.0, -1.0, 1.0])
    pose[2, 3] = 1.0

    def snapshot(*, camera, step):
        return GeometryObservation(
            camera,
            step,
            "bench",
            rgb,
            world_xyz=xyz,
            camera_to_world=pose,
            up_direction=[0, 0, 1],
        )

    state = EnvState(tmp_path)
    candidates = Mock(return_value=[Sam3Result(True, mask=left, score=0.9)])
    ground = Mock(return_value=MolmoResult(False))
    tool = GeometryTool(
        state=state,
        observations=SimpleNamespace(get_observation=snapshot),
        segmenter=SimpleNamespace(segment_candidates=candidates),
        grounder=SimpleNamespace(ground=ground),
    )

    def measure():
        return tool.geometry(
            "the red disk on the right",
            "overhead",
            object_prompt="red disk",
            required_geometry=["disk_center"],
        )

    with state.record_step(state={}):
        pass
    result = measure()
    data = result.data
    assert data["status"] == "usable"
    np.testing.assert_allclose(
        data["geometry"]["disk_center"]["value"], xyz[30, 22], atol=0.002
    )
    # Only the left disk was proposed, although the query asked for the right one.
    with Image.open(io.BytesIO(result.images[0])) as image:
        overlay = np.asarray(image)
    np.testing.assert_array_equal(overlay[~left], rgb[~left])
    assert np.abs(overlay[left].astype(int) - rgb[left]).max() > 64
    record = state.load(data["geometry_artifact"], step=0)
    assert record["request"] == {
        "query": "the red disk on the right",
        "object_prompt": "red disk",
        "required_geometry": ["disk_center"],
    }
    assert "feature" not in record and "feature" not in data
    assert (
        record["geometry"]["disk_center"]["source_refs"]["object_mask"]
        == record["object_mask_artifact"]
    )
    assert measure() == result
    candidates.assert_called_once()
    ground.assert_not_called()

    with state.record_step(state={}):
        pass
    candidates.return_value.append(Sam3Result(True, mask=right, score=0.8))
    fallback = measure().data
    assert fallback["step"] == 1 and fallback["status"] == "warning"
    assert fallback["warnings"] == [
        {
            "stage": "object",
            "reason": "no_single_molmo_point",
            "source_camera": "overhead",
        }
    ]
    np.testing.assert_allclose(
        fallback["geometry"]["disk_center"]["value"], xyz[30, 22], atol=0.002
    )

    with state.record_step(state={}):
        pass
    xyz[left] = np.nan
    missing = measure().data
    assert missing["status"] == "insufficient_evidence"
    assert missing["reason"] == "no_valid_depth_in_object_mask"
    assert missing["missing_geometry"] == ["disk_center"]
    assert "value" not in missing["geometry"]["disk_center"]


def test_back_project_uses_the_calibrated_frame_and_optical_depth():
    from components.tools.rgbd.back_project import back_project

    pose = np.eye(4)
    pose[:3, 3] = [4.0, 2.0, 1.0]
    obs = GeometryObservation(
        "side",
        3,
        "station",
        np.zeros((4, 6, 3), np.uint8),
        depth_m=np.full((4, 6), 0.5),
        intrinsics=np.diag([2.0, 2.0, 1.0]),
        camera_to_world=pose,
    )
    data = back_project(
        "side",
        {"image_shape": [4, 6], "points_rc": [[2, 4]]},
        3,
        observations=SimpleNamespace(get_observation=lambda **_: obs),
    ).data
    assert data["world_frame_id"] == "station" and data["units"] == "m"
    np.testing.assert_allclose(data["samples_xyz"], [[5.0, 2.5, 1.5]])


def _tool_for_mask(tmp_path, observation, mask):
    state = EnvState(tmp_path)
    with state.record_step(state={}):
        pass
    return GeometryTool(
        state=state,
        observations=SimpleNamespace(get_observation=lambda **_: observation),
        segmenter=SimpleNamespace(
            segment_candidates=Mock(
                return_value=[Sam3Result(True, mask=mask, score=0.9)]
            )
        ),
        grounder=Mock(),
    ), state


def _fit_centers(mask, x, y, z, quantities):
    from components.tools.rgbd.geometry.geometry import FitOptions
    from components.tools.rgbd.geometry.object_features import fit_centers

    pose = np.diag([1.0, -1.0, -1.0, 1.0])
    pose[2, 3] = 1.0
    obs = GeometryObservation(
        "front",
        0,
        "table",
        np.zeros((*mask.shape, 3), np.uint8),
        world_xyz=np.stack((x, y, z), axis=-1),
        camera_to_world=pose,
        up_direction=[0, 0, 1],
    )
    mask.setflags(write=False)
    return dict(fit_centers(quantities, obs, mask, FitOptions(), lambda: None))


@pytest.mark.parametrize("step_height", [None, 0.002])
def test_disk_center_stays_on_its_offset_face_inside_a_circular_rim(step_height):
    rows, cols = np.indices((151, 151))
    x, y = (cols - 75) * 0.0008, (75 - rows) * 0.0008
    mask = np.hypot(x, y) <= 0.055
    # The planar patch is offset from the enclosing circular outline.
    radius = np.hypot(x - 0.0032, y)
    rise = (
        step_height * (radius > 0.038)
        if step_height is not None
        else 0.008 * np.clip((radius - 0.035) / 0.018, 0, 1)
    )
    z = np.where(mask, 0.05 + rise, 0.01)
    fits = _fit_centers(mask, x, y, z, ["ring_center", "disk_center"])
    assert fits["ring_center"].accepted and fits["disk_center"].accepted
    np.testing.assert_allclose(
        fits["disk_center"].parameters["center"], [0.0032, 0, 0.05], atol=0.0003
    )
    np.testing.assert_allclose(
        fits["ring_center"].parameters["center"],
        [0, 0, 0.05 + (step_height or 0.008)],
        atol=0.0003,
    )


@pytest.mark.parametrize("view", ["clipped_rim", "missing_arc", "clipped_handle"])
def test_rim_needs_its_whole_circle_while_the_recessed_face_stays_measurable(
    tmp_path, view
):
    rows, cols = np.indices((335, 380))
    cx, cy = 159 if view == "clipped_rim" else 187, 167
    x, y = cols - cx, rows - cy
    radius = np.hypot(x, y)
    mask = radius <= 160
    height = np.select([radius <= 98, mask], [0.07, 0.08], default=0.0)
    if view == "missing_arc":
        height[mask & (radius > 125) & (x > 0) & (abs(y) < 0.5 * x)] = np.nan
    else:
        if view == "clipped_handle":
            handle = (abs(y) <= 4) & (x < 0) & ~mask
            mask |= handle
            height[handle] = 0.045
        # Depth alone cannot tell whether the part at the image edge is the rim.
        height[:, 0] = np.nan
    pose = np.diag([1.0, -1.0, -1.0, 1.0])
    pose[2, 3] = 1.0
    obs = GeometryObservation(
        "front",
        0,
        "table",
        np.zeros((*mask.shape, 3), np.uint8),
        depth_m=1 - height,
        intrinsics=np.array([[1800, 0, cx], [0, 1800, cy], [0, 0, 1]]),
        camera_to_world=pose,
        up_direction=[0, 0, 1],
    )
    tool, _ = _tool_for_mask(tmp_path, obs, mask)
    out = tool.geometry(
        "plate",
        "front",
        object_prompt="plate",
        required_geometry=["ring_center", "disk_center"],
    ).data
    np.testing.assert_allclose(
        out["geometry"]["disk_center"]["value"], [0, 0, 0.07], atol=0.0005
    )
    rim = out["geometry"]["ring_center"]
    if view == "clipped_handle":
        assert out["status"] == "usable"
        np.testing.assert_allclose(rim["value"], [0, 0, 0.08], atol=0.0005)
    else:
        assert out["status"] == "partial" and out["missing_geometry"] == ["ring_center"]
        assert "value" not in rim
        expected = (
            "circular_boundary_at_image_border"
            if view == "clipped_rim"
            else "insufficient_circle_angular_coverage"
        )
        assert expected in rim["warnings"]


def test_square_face_does_not_supply_a_circular_center():
    rows, cols = np.indices((65, 65))
    x, y = (cols - 32) * 0.002, (rows - 32) * 0.002
    mask = (abs(x) <= 0.04) & (abs(y) <= 0.04)
    fits = _fit_centers(
        mask, x, y, np.where(mask, 0.08, 0), ["ring_center", "disk_center"]
    )
    assert all(not fit.accepted for fit in fits.values())


def test_clipped_disk_keeps_rejected_coordinates_out_of_planner_results(tmp_path):
    rows, cols = np.indices((96, 128))
    mask = np.hypot(cols - 3, rows - 3) <= 25
    pose = np.diag([1.0, -1.0, -1.0, 1.0])
    pose[2, 3] = 0.75
    obs = GeometryObservation(
        "front",
        0,
        "table",
        np.zeros((*mask.shape, 3), np.uint8),
        depth_m=np.where(mask, 0.72, 0.75),
        intrinsics=np.array([[300.0, 0, 64], [0, 300.0, 48], [0, 0, 1]]),
        camera_to_world=pose,
        up_direction=[0, 0, 1],
    )
    tool, state = _tool_for_mask(tmp_path, obs, mask)

    def measure():
        return tool.geometry(
            "plate", "front", object_prompt="plate", required_geometry=["disk_center"]
        ).data

    out = measure()
    assert out["status"] == "insufficient_evidence" and out["missing_geometry"] == [
        "disk_center"
    ]
    field = out["geometry"]["disk_center"]
    assert (
        "value" not in field
        and "insufficient_circle_angular_coverage" in field["warnings"]
    )
    artifact = out["geometry_artifact"]
    record = state.load(artifact, step=0)
    rejected = record["geometry"]["disk_center"]
    assert rejected["value"] is None

    # Cached records from earlier versions kept rejected coordinates in value.
    record.update(
        status="warning", found=True, evidence_status="inferred", feature="upper_face"
    )
    del record["missing_geometry"], record["reason"]
    rejected.update(
        value=rejected["quality"].pop("candidate_parameters")["center"],
        reason=None,
        evidence_status="inferred",
    )
    state.save(artifact, record, step=0)
    assert measure() == out
    assert state.load(artifact, step=0) == record


def test_rim_center_tracks_the_lip_above_a_cylindrical_wall():
    angles = np.linspace(0, 2 * np.pi, 144, endpoint=False)
    heights = np.linspace(0.2, 0.31, 28)
    mask = np.zeros((30, 146), dtype=bool)
    mask[1:-1, 1:-1] = True
    world = np.ones((*mask.shape, 3))
    world[1:-1, 1:-1, 0] = 0.04 * np.cos(angles)
    world[1:-1, 1:-1, 1] = 0.04 * np.sin(angles)
    world[1:-1, 1:-1, 2] = heights[:, None]
    fit = _fit_centers(mask, *np.moveaxis(world, -1, 0), ["ring_center"])["ring_center"]
    assert fit.accepted
    np.testing.assert_allclose(fit.parameters["center"], [0, 0, 0.31], atol=0.002)
    assert fit.parameters["radius"] == pytest.approx(0.04, abs=0.001)


@pytest.mark.parametrize(
    "interior", ["recess", "solid", "through_hole", "rim_depth_only"]
)
def test_rim_and_face_return_their_own_evidence_in_any_request_order(
    tmp_path, interior
):
    rows, cols = np.indices((84, 84))
    radius = np.hypot(cols - 42, rows - 42)
    mask = radius <= 26
    height = np.where(mask, 0.08, 0)
    if interior == "recess":
        height[radius < 18] = 0.076
    elif interior == "rim_depth_only":
        height[(radius < 25) | ~mask] = np.nan
    elif interior == "through_hole":
        mask[radius < 18] = False
        height[radius < 18] = 0.0
    world = np.stack((cols * 0.002, rows * 0.002, height), axis=2)
    rgb = np.zeros((*mask.shape, 3), np.uint8)
    rgb[mask] = 220
    pose = np.diag([1.0, -1.0, -1.0, 1.0])
    pose[2, 3] = 1.0
    obs = GeometryObservation(
        "front",
        0,
        "table",
        rgb,
        world_xyz=world,
        camera_to_world=pose,
        up_direction=[0, 0, 1],
    )
    tool, state = _tool_for_mask(tmp_path, obs, mask)

    def measure(names):
        tool.reset_cache()
        return tool.geometry(
            "round object",
            "front",
            object_prompt="round object",
            required_geometry=names,
        ).data

    both = measure(["ring_center", "disk_center"])
    fields = both["geometry"]
    stored = state.load(both["geometry_artifact"], step=0)["geometry"]
    np.testing.assert_allclose(
        fields["ring_center"]["value"], [0.084, 0.084, 0.08], atol=0.0005
    )
    assert {"radius_m", "normal_world"}.isdisjoint(fields["ring_center"])
    assert stored["ring_center"]["radius_m"] == pytest.approx(0.052, abs=0.002)
    if interior in {"recess", "solid"}:
        assert both["status"] == "usable"
        z = 0.076 if interior == "recess" else 0.08
        np.testing.assert_allclose(
            fields["disk_center"]["value"], [0.084, 0.084, z], atol=0.0005
        )
        assert stored["disk_center"]["radius_m"] == pytest.approx(
            0.036 if interior == "recess" else 0.052, abs=0.002
        )
    else:
        assert both["status"] == "partial" and both["missing_geometry"] == [
            "disk_center"
        ]
        assert "value" not in fields["disk_center"]

    if interior in {"recess", "rim_depth_only"}:
        for name in fields:
            assert measure([name])["geometry"] == {name: fields[name]}
        reversed_order = measure(["disk_center", "ring_center"])
        assert (
            reversed_order["geometry"] == fields
            and reversed_order["warnings"] == both["warnings"]
        )


def test_disk_center_uses_the_upper_circular_face_in_a_rotated_world_frame():
    from components.tools.rgbd.geometry.geometry import FitOptions
    from components.tools.rgbd.geometry.object_features import fit_centers

    rows, cols = np.indices((90, 140))
    left_col, right_col, row = 40, 98, 45
    left = np.hypot(cols - left_col, rows - row) <= 21
    right = np.hypot(cols - right_col, rows - row) <= 26
    # A thin bridge connects the two levels in the object mask.
    bridge = (rows == row) & (cols > left_col) & (cols < right_col)
    mask = left | right | bridge
    heights = np.select([left, right, bridge], [0.12, 0.06, 0.09], default=0.0)
    noise = 0.0004 * np.sin(0.8 * cols) * np.cos(0.6 * rows)
    world = np.stack((cols * 0.002, rows * 0.002, heights + noise), axis=2)
    rgb = np.zeros((*mask.shape, 3), np.uint8)
    pose = np.diag([1.0, -1.0, -1.0, 1.0])
    pose[2, 3] = 1.0
    # Tilt both faces in a Y-up world frame. Normals must follow the fitted plane.
    c, s = np.cos(0.19), np.sin(0.19)
    rotation = np.array([[c, 0, s], [-s, 0, c], [0, -1, 0]])
    pose[:3] = rotation @ pose[:3]
    world = world @ rotation.T
    obs = GeometryObservation(
        "front",
        0,
        "table",
        rgb,
        world_xyz=world,
        camera_to_world=pose,
        up_direction=[0, 1, 0],
    )
    _, fit = next(fit_centers(["disk_center"], obs, mask, FitOptions(), lambda: None))
    assert fit.accepted, fit.reason
    np.testing.assert_allclose(
        fit.parameters["center"], world[row, left_col], atol=0.002
    )
    np.testing.assert_allclose(fit.parameters["normal"], rotation[:, 2], atol=0.005)
    assert fit.parameters["radius"] == pytest.approx(0.042, abs=0.003)


@pytest.mark.parametrize(
    (
        "point",
        "image_size",
        "hit_indices",
        "selected_index",
        "warning",
    ),
    [
        ((2.75, 4.25), (14, 12), [2], 2, None),
        ((5, 4), (14, 12), [1, 2], 0, "molmo_point_hits_multiple_object_masks"),
        # A point in a hole in the mask still misses the object.
        ((10, 4), (14, 12), [], 0, "molmo_point_outside_object_masks"),
        (None, (14, 12), None, 0, "no_single_molmo_point"),
        ((11, 4), (12, 14), None, 0, "molmo_point_does_not_match_source_image"),
        ((14, 4), (14, 12), None, 0, "molmo_point_does_not_match_source_image"),
    ],
)
def test_geometry_selects_unique_molmo_hits_and_warns_on_sam_fallback(
    tmp_path, point, image_size, hit_indices, selected_index, warning
):
    shape = (12, 14)
    masks = []
    for x, score in ((9, 0.99), (4, 0.85), (2, 0.45)):
        mask = np.zeros(shape, bool)
        mask[2:7, x : x + 5] = True
        masks.append(Sam3Result(True, mask=mask, score=score))
    masks[0].mask[4, 10] = False
    state = EnvState(tmp_path)
    with state.record_step(state={}):
        pass
    rgb = np.zeros((*shape, 3), np.uint8)
    obs = GeometryObservation(
        "front",
        0,
        "table",
        rgb,
        world_xyz=np.ones((*shape, 3)),
        camera_to_world=np.eye(4),
        up_direction=[0, 0, 1],
    )

    stages = []

    def ground(image, query):
        assert stages == ["object"]
        assert image == obs.png_bytes()
        assert query == "the cup next to the bowl"
        stages.append("grounding")
        return MolmoResult(point is not None, point, image_size)

    def segment(image, *, text_prompt, min_score):
        assert text_prompt == "white cup" and min_score == 0.4
        assert image == obs.png_bytes()
        stages.append("object")
        return masks

    tool = GeometryTool(
        state=state,
        observations=SimpleNamespace(get_observation=lambda **_: obs),
        grounder=SimpleNamespace(ground=ground),
        segmenter=SimpleNamespace(segment_candidates=segment),
    )
    result = tool.geometry(
        "the cup next to the bowl",
        "front",
        object_prompt="  white cup  ",
        required_geometry=["disk_center"],
    ).data
    detail = state.load(result["geometry_artifact"], step=0)
    assert detail["calls"] == {
        "segment": 1,
        "grounding": 1,
        "back_project": 1,
    }
    attempt = detail["segment_attempts"][0]
    assert attempt.get("point_hit_indices") == hit_indices
    assert attempt.get("selected_index") == selected_index
    assert result["status"] == "insufficient_evidence"
    assert result["reason"] == "too_few_valid_object_points"
    assert result["missing_geometry"] == ["disk_center"]
    assert stages == ["object", "grounding"]
    assert detail["identity_evidence"]["object"]["accepted"] is (warning is None)
    assert attempt.get("reason") == warning
    expected_warnings = (
        [{"stage": "object", "reason": warning, "source_camera": "front"}]
        if warning
        else []
    )
    assert result.get("warnings", []) == expected_warnings
    if hit_indices is not None:
        assert attempt["point_rc"] == [round(point[1]), round(point[0])]
    np.testing.assert_array_equal(
        state.load(detail["object_mask_artifact"], step=0),
        masks[selected_index].mask,
    )


@pytest.mark.parametrize(
    ("outcome", "reason"),
    [
        ("valid", None),
        ("no_point", "no_single_molmo_point"),
        ("wrong_image", "molmo_point_does_not_match_source_image"),
        ("no_mask", "below threshold"),
        ("wrong_shape", "invalid_sam3_point_mask"),
        ("empty", "invalid_sam3_point_mask"),
        ("miss", "sam3_point_mask_misses_point"),
    ],
)
def test_geometry_point_prompt_recovers_only_an_aligned_mask(tmp_path, outcome, reason):
    rows, cols = np.indices((40, 60))
    mask = np.hypot(rows - 17, cols - 38) <= 14
    xyz = np.stack((cols * 0.002, rows * 0.002, mask * 0.04), axis=-1)
    pose = np.diag([1.0, -1.0, -1.0, 1.0])
    pose[2, 3] = 1.0
    obs = GeometryObservation(
        "front",
        0,
        "table",
        np.zeros((40, 60, 3), np.uint8),
        world_xyz=xyz,
        camera_to_world=pose,
        up_direction=[0, 0, 1],
    )
    calls = []

    def candidates(image, *, text_prompt, min_score):
        assert image == obs.png_bytes() and text_prompt == "tin"
        calls.append("text")
        return []

    def ground(image, query):
        assert image == obs.png_bytes() and query == "black tin next to the cup"
        calls.append("ground")
        if outcome == "no_point":
            return MolmoResult(False)
        size = (40, 60) if outcome == "wrong_image" else (60, 40)
        return MolmoResult(True, (32.7, 12.2), size)

    def segment(image, *, point):
        assert image == obs.png_bytes() and point == [12, 33]
        calls.append("point")
        if outcome == "no_mask":
            return Sam3Result(False, reason="below threshold")
        proposed = mask.copy()
        if outcome == "wrong_shape":
            proposed = proposed.T
        elif outcome == "empty":
            proposed[:] = False
        elif outcome == "miss":
            proposed[tuple(point)] = False
        return Sam3Result(True, score=0.9, mask=proposed)

    state = EnvState(tmp_path)
    with state.record_step(state={}):
        pass
    tool = GeometryTool(
        state=state,
        observations=SimpleNamespace(get_observation=lambda **_: obs),
        grounder=LocalPointAgent(SimpleNamespace(ground=ground)),
        segmenter=SimpleNamespace(segment_candidates=candidates, segment=segment),
    )
    measurement = tool.geometry(
        "black tin next to the cup",
        "front",
        object_prompt="tin",
        required_geometry=["disk_center"],
    )
    result = measurement.data
    prompted = outcome not in {"no_point", "wrong_image"}
    assert calls == (["text", "ground", "point"] if prompted else ["text", "ground"])
    detail = state.load(result["geometry_artifact"], step=0)
    assert detail["calls"]["segment"] == 1 + prompted
    assert detail["calls"]["grounding"] == 1
    assert [a["mode"] for a in detail["segment_attempts"]] == (
        ["text", "point"] if prompted else ["text"]
    )
    field = result["geometry"]["disk_center"]
    if reason:
        assert (
            result["status"] == "insufficient_evidence" and result["reason"] == reason
        )
        assert not field["fit_accepted"] and "value" not in field
        assert "object_mask_artifact" not in detail
        assert not measurement.images
    else:
        assert result["status"] == "usable" and field["fit_accepted"]
        assert len(measurement.images) == 1
        np.testing.assert_allclose(field["value"], xyz[17, 38], atol=0.002)
        assert detail["identity_evidence"]["object"]["method"] == "sam3_point_prompt"
        np.testing.assert_array_equal(
            state.load(detail["object_mask_artifact"], step=0), mask
        )
