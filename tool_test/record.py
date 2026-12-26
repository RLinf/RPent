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

"""Record standard and shape-specific geometry datasets or one custom RGB-D frame."""

import argparse
import json
import os
from importlib.metadata import version
from itertools import groupby, product
from multiprocessing import get_context
from operator import attrgetter, itemgetter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from tool_test.mesh_reference import FACE_RMS_M, GROUPS, RING_RMS_M, mesh_reference

SETTLING_STEPS = 15
SETTLING_ACTION = (0, 0, 0, 0, 0, 0, -1)


# Five native initial states per task. Instance names refer to the packaged BDDL.
_LIBERO_TASKS = (
    ("libero_object_swap", 0, "alphabet_soup_1", "the alphabet soup can"),
    ("libero_object_swap", 1, "cream_cheese_1", "the cream cheese box"),
    ("libero_object_swap", 4, "ketchup_1", "the ketchup bottle"),
    ("libero_object_swap", 7, "milk_1", "the milk carton"),
    ("libero_spatial", 0, "akita_black_bowl_1", "the black bowl between the plate and the ramekin"),
    ("libero_spatial", 2, "glazed_rim_porcelain_ramekin_1", "the white ramekin"),
    ("libero_goal", 5, "plate_1", "the plate"),
    ("libero_goal", 9, "wine_bottle_1", "the wine bottle"),
    ("libero_10", 4, "white_yellow_mug_1", "the yellow and white mug"),
    ("libero_10", 5, "black_book_1", "the black book"),
)

# Published demo_randomized seeds, paired with the same seeds in demo_clean.
_ROBOTWIN_TASKS = (
    ("handover_block", "box", "the red block", (100001, 100002, 100003, 100004, 100005)),
    ("place_shoe", "shoe", "the shoe", (100001, 100002, 100003, 100004, 100005)),
    ("move_can_pot", "can", "the sauce can", (100000, 100001, 100004, 100005, 100006)),
    ("place_bread_skillet", "skillet", "the skillet", (100001, 100006, 100008, 100011, 100013)),
    ("place_empty_cup", "coaster", "the coaster", (100000,)),
    ("place_empty_cup", "cup", "the cup", (100001, 100002, 100003, 100004)),
)


def standard_samples(simulator: str) -> list[dict]:
    """Expand the fixed recording manifest in its canonical prefix order."""
    rows = []
    if simulator == "libero":
        for suite, task_id, target, prompt in _LIBERO_TASKS:
            for init_id in range(5):
                rows.append({
                    "sample_id": f"{suite}_{task_id:02d}_{init_id:02d}",
                    "suite": suite, "task_id": task_id, "init_id": init_id,
                    "seed": init_id, "point_seed": len(rows),
                    "camera": "agentview", "resolution": 1024,
                    "target": target, "prompt": prompt,
                })
    elif simulator == "robotwin":
        for task, targets in groupby(_ROBOTWIN_TASKS, itemgetter(0)):
            for config, (_, target, prompt, seeds) in product(
                ("demo_clean", "demo_randomized"), targets
            ):
                for seed in seeds:
                    rows.append({
                        "sample_id": f"{task}_{config}_{seed}",
                        "task": task, "task_config": config,
                        "seed": seed, "point_seed": len(rows),
                        "target": target, "prompt": prompt,
                    })
    else:
        raise ValueError(f"Unknown simulator: {simulator}")
    return rows


def geometry_samples(simulator: str) -> list[dict]:
    """Native task resets chosen for distinct assets, layouts and supported poses."""
    if simulator == "libero":
        # Shape(s), suite, task index, initial state, target, visual query.
        rows = [
            ("box rigid", "object_swap", 1, 0, "cream_cheese_1", "the cream cheese box"),
            ("box", "object", 6, 9, "butter_1", "the butter box"),
            ("box", "10", 6, 11, "chocolate_pudding_1", "the chocolate pudding box"),
            ("box", "spatial", 6, 4, "cookies_1", "the cookie box"),
            ("box", "study_table", 0, 0, "popcorn_1", "the popcorn box"),
            ("plate rigid", "goal", 5, 0, "plate_1", "the plate"),
            ("plate", "spatial_object", 8, 7, "yellow_plate_1", "the yellow plate"),
            ("plate", "10", 4, 2, "plate_2", "the plate on the right"),
            ("plate", "10", 6, 13, "plate_1", "the plate"),
            ("plate", "90", 35, 4, "plate_1", "the plate"),
            ("can rigid", "object_swap", 0, 0, "alphabet_soup_1", "the alphabet soup can"),
            ("can", "object", 5, 5, "tomato_sauce_1", "the tomato sauce can"),
            ("can", "10_object", 7, 8, "red_alphabet_soup_1", "the red alphabet soup can"),
            ("can", "10_object", 0, 10, "yellow_tomato_sauce_1", "the yellow tomato sauce can"),
            ("can", "object_object", 0, 6, "bigger_alphabet_soup_1", "the large alphabet soup can"),
            ("opening rigid", "spatial", 2, 0, "glazed_rim_porcelain_ramekin_1", "the white ramekin"),
            ("opening", "goal", 8, 6, "akita_black_bowl_1", "the black bowl"),
            ("opening", "10", 4, 3, "white_yellow_mug_1", "the yellow and white mug"),
            ("opening", "10", 6, 7, "red_coffee_mug_1", "the red coffee mug"),
            ("opening", "10", 9, 12, "porcelain_mug_1", "the porcelain mug"),
            ("rigid", "object", 4, 2, "ketchup_1", "the ketchup bottle"),
        ]
        return [
            dict(sample_id=f"{i:02d}_{target}", shapes=groups.split(), suite=f"libero_{suite}",
                 task_id=task, init_id=init, target=target, prompt=prompt, seed=init,
                 point_seed=i, camera="agentview", resolution=1024)
            for i, (groups, suite, task, init, target, prompt) in enumerate(rows, 1)
        ]
    rows = [
        ("box rigid", "scan_object", "randomized", 100007, "object", "the tea box"),
        ("box", "move_playingcard_away", "clean", 100001, "playingcards", "the playing card box"),
        ("box", "place_a2b_left", "randomized", 100004, "object", "the coffee box"),
        ("box", "handover_block", "clean", 100001, "box", "the red block"),
        ("box", "blocks_ranking_size", "randomized", 100002, "block1", "the largest block"),
        ("plate", "place_container_plate", "clean", 100000, "plate", "the plate"),
        ("plate", "place_container_plate", "randomized", 100001, "plate", "the plate"),
        ("plate", "place_container_plate", "clean", 100002, "plate", "the plate"),
        ("plate", "place_container_plate", "randomized", 100003, "plate", "the plate"),
        ("plate", "place_container_plate", "randomized", 100005, "plate", "the plate"),
        ("can rigid", "move_can_pot", "clean", 100000, "can", "the sauce can"),
        ("can", "place_can_basket", "randomized", 100001, "can", "the beverage can"),
        ("can", "place_cans_plasticbox", "randomized", 100002, "object1", "the can on the left"),
        ("can", "place_can_basket", "randomized", 100003, "can", "the beverage can"),
        ("can", "move_can_pot", "randomized", 100005, "can", "the sauce can"),
        ("opening rigid", "stack_bowls_two", "clean", 100000, "bowl1", "the bowl closer to the front of the table"),
        ("opening", "place_container_plate", "randomized", 100002, "container", "the bowl"),
        ("opening rigid", "place_empty_cup", "clean", 100001, "cup", "the blue cup"),
        ("opening", "hanging_mug", "randomized", 100004, "mug", "the blue mug"),
        ("opening", "hanging_mug", "clean", 100002, "mug", "the mug"),
        ("rigid", "place_shoe", "clean", 100003, "shoe", "the shoe"),
    ]
    return [
        dict(sample_id=f"{i:02d}_{task}_{target}", shapes=groups.split(), task=task,
             task_config=f"demo_{config}", seed=seed, point_seed=i, target=target, prompt=prompt)
        for i, (groups, task, config, seed, target, prompt) in enumerate(rows, 1)
    ]


def validate_geometry_samples(dataset: Path, rows: list[dict]) -> None:
    """Check recorded modes, visual assets and physical poses before benchmarking."""
    by_group = {g: [] for g in GROUPS}
    for row in rows:
        folder = dataset / row["sample_id"]
        meta = json.loads((folder / "sample.json").read_text())
        ref = json.loads((folder / "gt/geometry.json").read_text())
        obj = json.loads((folder / "gt/object.json").read_text())
        groups = row["shapes"]
        modes = [m for g in groups for m in GROUPS[g]]
        primary = meta["cameras"][0]
        fields = ref["world"] | ref["views"][primary]
        visible = json.loads((folder / "gt" / primary / "visible.json").read_text())
        if visible["matched_ray_pixels"] < 1:
            raise ValueError(f"{folder}: no target surface visible in {primary}")
        if "suite" in row:
            reset = {k: row[k] for k in ("suite", "task_id", "init_id")}
            target = obj["instance"]
            family = asset = target.rsplit("_", 1)[0]
        else:
            reset = {"task_name": row["task"], "task_config": row["task_config"]}
            target = obj["task_attribute"]
            family, asset = obj["instance"], tuple(obj["visual_assets"])
        expected = {
            **reset,
            "sample_id": row["sample_id"],
            "seed": row["seed"],
            "point_seed": row["point_seed"],
            "query": row["prompt"],
            "geometry_modes": modes,
        }
        if (
            any(meta[k] != v for k, v in expected.items())
            or target != row["target"]
            or ref["groups"] != groups
            or set(modes) - fields.keys()
        ):
            raise ValueError(
                f"{folder}: recording does not match its manifest or geometry references"
            )
        residuals = []
        if "box" in groups:
            residuals.append(("face_rms_m", FACE_RMS_M))
        if set(groups).intersection(("can", "opening", "plate")):
            residuals.append(("ring_rms_m", RING_RMS_M))
        if "can" in groups:
            residuals.append(("lower_ring_rms_m", RING_RMS_M))
        for key, limit in residuals:
            if not np.all(np.asarray(fields[key]) <= limit):
                raise ValueError(f"{folder}: {key} exceeds {limit * 1000:g} mm")
        position = np.asarray(obj["position_world_m"])
        quat = np.asarray(obj["quaternion_wxyz"])
        quat = quat / np.linalg.norm(quat)
        for g in groups:
            for other, p, q, _ in by_group[g]:
                # q and -q describe the same rotation. Reject numerical reset jitter.
                if np.linalg.norm(position - p) < 0.01 and abs(quat @ q) > np.cos(
                    np.deg2rad(2.5)
                ):
                    raise ValueError(
                        f"{g}: near-duplicate poses in {other} and {folder.name}"
                    )
            by_group[g].append(
                (folder.name, position, quat, family if g == "rigid" else asset)
            )
    for group, samples in by_group.items():
        distinct = len({asset for _, _, _, asset in samples})
        if group != "plate" and distinct != len(samples):
            raise ValueError(
                f"{group}: {len(samples)} frames contain only {distinct} distinct assets"
            )


def _geometry_gt(output, shapes, triangles, rotation, up, support, cameras):
    refs = {}
    for shape in shapes:
        refs.update(mesh_reference(shape, triangles, rotation, up, support))
    if group_radii := refs.get("body_radii"):
        sections = group_radii.pop("sections")
        np.savez_compressed(
            output / "gt/body_sections.npz",
            lines=np.concatenate(sections),
            split=np.cumsum([len(section) for section in sections[:-1]]),
        )
        group_radii["sections_file"] = "body_sections.npz"
    views = {cam: {} for cam in cameras}
    if "rigid" in shapes:
        for cam in cameras:
            gt = output / "gt" / cam
            visible = json.loads((gt / "visible.json").read_text())
            if not visible["matched_ray_pixels"]:
                continue
            with np.load(gt / "ray_hits.npz") as hits:
                highest = float((hits["world_xyz_m"] @ up).max())
            views[cam] = {
                "surface_point": f"{cam}/ray_hits.npz",
                "visible_region": {
                    "position": visible["median_world_m"],
                    "bounds": visible["bounds_world_m"],
                },
                "object_height": visible["height_m"],
                "height_above_support": highest - support,
            }
    write_json(
        output / "gt/geometry.json",
        {"groups": shapes, "world": refs, "views": views},
    )


def write_json(path: Path, value: dict) -> None:
    """Write finite, human-readable recording metadata."""
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def write_view(
    output: Path,
    camera: str,
    meta: dict,
    rgb: np.ndarray,
    depth: np.ndarray,
    world: np.ndarray,
    mask: np.ndarray,
    hit_pixels: np.ndarray,
    hits: np.ndarray,
) -> None:
    """Save native-precision arrays and reference hits in matching row-column order."""
    Image.fromarray(rgb).save(output / f"{camera}_high.png")
    np.savez_compressed(output / f"{camera}_world_high.npz", array=world)
    np.savez_compressed(output / f"{camera}_depth_high.npz", array=depth)
    write_json(output / f"{camera}_metadata_high.json", meta)

    pixels = np.argwhere(mask)
    gt = output / "gt" / camera
    gt.mkdir(parents=True)
    Image.fromarray(mask).save(gt / "mask.png")
    np.savez_compressed(gt / "ray_hits.npz", pixels_rc=hit_pixels, world_xyz_m=hits)
    write_json(
        gt / "visible.json",
        {
            "mask_pixels": len(pixels),
            "matched_ray_pixels": len(hits),
            "bbox_rc_half_open": np.r_[pixels.min(0), pixels.max(0) + 1].tolist()
            if len(pixels)
            else None,
            "bounds_world_m": [hits.min(0).tolist(), hits.max(0).tolist()]
            if len(hits)
            else None,
            "median_world_m": np.median(hits, axis=0).tolist() if len(hits) else None,
            "height_m": float(np.ptp(hits @ meta["up_direction"]))
            if len(hits)
            else None,
        },
    )


def _local_bounds(model, data, body, geom_ids):
    """Bound visual mesh vertices or analytic primitives in the root body's frame."""
    import mujoco

    kind = mujoco.mjtGeom
    body_rot = data.xmat[body].reshape(3, 3)
    bounds = []
    for geom in geom_ids:
        center = (data.geom_xpos[geom] - data.xpos[body]) @ body_rot
        rotation = body_rot.T @ data.geom_xmat[geom].reshape(3, 3)
        size = model.geom_size[geom]
        shape = model.geom_type[geom]
        if shape == kind.mjGEOM_MESH:
            mesh = model.geom_dataid[geom]
            first = model.mesh_vertadr[mesh]
            vertices = model.mesh_vert[first : first + model.mesh_vertnum[mesh]]
            points = vertices @ rotation.T + center
            bounds.extend((points.min(axis=0), points.max(axis=0)))
            continue
        if shape == kind.mjGEOM_BOX:
            half = abs(rotation) @ size
        elif shape == kind.mjGEOM_SPHERE:
            half = np.full(3, size[0])
        elif shape == kind.mjGEOM_ELLIPSOID:
            half = np.linalg.norm(rotation * size, axis=1)
        elif shape in (kind.mjGEOM_CYLINDER, kind.mjGEOM_CAPSULE):
            radial = (
                np.linalg.norm(rotation[:, :2], axis=1)
                if shape == kind.mjGEOM_CYLINDER
                else 1.0
            )
            half = size[0] * radial + size[1] * abs(rotation[:, 2])
        else:
            raise ValueError(f"Unsupported object geometry type: {shape}")
        bounds.extend((center - half, center + half))
    return np.array([np.min(bounds, axis=0), np.max(bounds, axis=0)])


def _libero_view(env, args, output, camera, target):
    import mujoco
    from robosuite.utils import camera_utils

    from robots.libero.tools import _metric_depth, _world_from_depth

    sim = env.sim
    model, data = sim.model._model, sim.data._data
    size = args.resolution
    name = "robot0_eye_in_hand" if camera == "wrist" else camera
    render = {"width": size, "height": size, "camera_name": name}
    rgb, raw_depth = sim.render(**render, depth=True)
    segments = sim.render(**render, segmentation=True)[::-1]
    intrinsic = camera_utils.get_camera_intrinsic_matrix(sim, name, size, size)
    pose = camera_utils.get_camera_extrinsic_matrix(sim, name)
    meta = {
        "camera_name": name,
        "height": size,
        "width": size,
        "intrinsic_K": intrinsic.tolist(),
        "extrinsic_cam2world": pose.tolist(),
        "depth_near": model.vis.map.znear * model.stat.extent,
        "depth_far": model.vis.map.zfar * model.stat.extent,
        "world_frame_id": f"libero_world/{output.name}",
        "up_direction": [0, 0, 1],
        "framebuffer_samples": int(sim._render_context_offscreen.con.offSamples),
        "world_unprojection_offset_uv": [0.0, 0.0],
        "gt_ray_offset_uv": [0.5, 0.5],
    }
    depth = _metric_depth(raw_depth, meta)[::-1]
    world = _world_from_depth(depth, meta).astype(np.float16)
    geom_image = np.where(
        segments[..., 0] == mujoco.mjtObj.mjOBJ_GEOM, segments[..., 1], -1
    )
    objects = env.env.objects_dict

    def visual_ids(instance):
        return [
            sim.model.geom_name2id(label) for label in objects[instance].visual_geoms
        ]

    if target is None:
        target = max(
            sorted(objects), key=lambda k: np.isin(geom_image, visual_ids(k)).sum()
        )
    ids = visual_ids(target)
    mask = np.isin(geom_image, ids)
    pixels = np.argwhere(mask)
    uv = pixels[:, ::-1] + 0.5
    directions = (
        np.column_stack((uv, np.ones(len(uv))))
        @ np.linalg.inv(intrinsic).T
        @ pose[:3, :3].T
    )
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    groups = sim._render_context_offscreen.vopt.geomgroup
    eye = pose[:3, 3].copy()
    distances = np.empty(len(pixels))
    geoms = np.empty(len(pixels), dtype=np.int32)
    for i, direction in enumerate(np.ascontiguousarray(directions)):
        distances[i] = mujoco.mj_ray(
            model, data, eye, direction, groups, 1, -1, geoms[i : i + 1]
        )
    matched = (distances >= 0) & (geoms == geom_image[mask])
    hits = eye + distances[matched, None] * directions[matched]
    if camera == args.camera and not len(hits):
        raise ValueError(f"No visible ray hits for {target} in primary camera {camera}")
    write_view(
        output, camera, meta, rgb[::-1], depth, world, mask, pixels[matched], hits
    )
    return target, ids


def _libero_frame(env, args, output):
    import mujoco

    cameras = [args.camera, "wrist" if args.camera == "agentview" else "agentview"]
    target, ids = _libero_view(env, args, output, cameras[0], args.target)
    _libero_view(env, args, output, cameras[1], target)
    sim = env.sim
    model, data = sim.model._model, sim.data._data
    body = env.env.obj_body_id[target]
    bounds = _local_bounds(model, data, body, ids)
    # A downward ray through the object's origin measures its support independently of RGB-D.
    geom = np.empty(1, dtype=np.int32)
    distance = mujoco.mj_ray(
        model,
        data,
        data.xpos[body],
        np.array([0.0, 0.0, -1.0]),
        sim._render_context_offscreen.vopt.geomgroup,
        1,
        body,
        geom,
    )
    if distance < 0:
        raise ValueError(f"No supporting surface below {target}")
    support = float(data.xpos[body, 2] - distance)
    write_json(
        output / "gt/object.json",
        {
            "instance": target,
            "body_id": int(body),
            "visual_geom_ids": ids,
            "position_world_m": data.xpos[body].tolist(),
            "quaternion_wxyz": data.xquat[body].tolist(),
            "visual_bounds_body_m": bounds.tolist(),
            "visual_size_body_xyz_m": np.ptp(bounds, axis=0).tolist(),
            "support_height_m": support,
            "support_geom": sim.model.geom_id2name(int(geom[0])),
        },
    )
    if args.profile == "geometry":
        if "rigid" in args.shapes:
            from robosuite.utils.sim_utils import get_contacts

            contacts = get_contacts(sim, env.env.objects_dict[target])
            if not any(name and ("table" in name or "floor" in name) for name in contacts):
                raise ValueError(f"{target}: expected floor or table contact, got {contacts}")
        triangles = []
        for geom_id in ids:
            mesh = model.geom_dataid[geom_id]
            if model.geom_type[geom_id] != mujoco.mjtGeom.mjGEOM_MESH:
                raise ValueError(
                    "Expected visual mesh geometry for the LIBERO reference"
                )
            i, j = model.mesh_vertadr[mesh], model.mesh_faceadr[mesh]
            vertices = model.mesh_vert[i : i + model.mesh_vertnum[mesh]].astype(float)
            faces = model.mesh_face[j : j + model.mesh_facenum[mesh]]
            triangles.append(
                vertices[faces] @ data.geom_xmat[geom_id].reshape(3, 3).T
                + data.geom_xpos[geom_id]
            )
        _geometry_gt(
            output,
            args.shapes,
            np.concatenate(triangles),
            data.xmat[body].reshape(3, 3),
            np.array([0.0, 0.0, 1.0]),
            support,
            cameras,
        )
    return {
        "simulator": "LIBERO-PRO",
        "liberopro_version": version("rpent-liberopro"),
        "robosuite_version": version("robosuite"),
        "mujoco_version": mujoco.__version__,
        "suite": args.suite,
        "task_id": args.task_id,
        "task_language": env.language_instruction,
        "init_id": args.init_id,
        "seed": args.seed,
        "settling_steps": SETTLING_STEPS,
        "settling_action": SETTLING_ACTION,
        "cameras": cameras,
        "query": args.prompt or target.replace("_", " "),
    }


def _libero(jobs):
    args = jobs[0]
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    from liberopro.liberopro import benchmark
    from liberopro.liberopro.envs import OffScreenRenderEnv

    suite = benchmark.get_benchmark(args.suite)()
    if args.task_id >= suite.n_tasks:
        raise ValueError(f"Task index outside suite of {suite.n_tasks} tasks")
    states = suite.get_task_init_states(args.task_id)
    env = OffScreenRenderEnv(
        bddl_file_name=suite.get_task_bddl_file_path(args.task_id),
        camera_heights=256,
        camera_widths=256,
        camera_depths=True,
        ignore_done=True,
    )
    try:
        for args in jobs:
            if args.init_id >= len(states):
                raise ValueError(f"Initial state index outside set of {len(states)} states")
            env.seed(args.seed)
            env.reset()
            env.set_init_state(states[args.init_id])
            action = np.array(SETTLING_ACTION, dtype=float)
            for _ in range(SETTLING_STEPS):
                env.step(action)
            _publish(args, env, _libero_frame)
    finally:
        env.close()


def _robotwin_view(output, name, camera, rgb, entity_id, metadata):
    from components.sim.robotwin.rlinf_env import _camera_depth, _camera_meta
    from robots.robotwin.toolkit import _world_from_depth

    native = _camera_meta(camera)
    depth = _camera_depth(camera)
    world = _world_from_depth(depth, native)
    intrinsic, gl = native["intrinsic_K"], native["cam2world_gl"]
    pose = gl @ np.diag([1, -1, -1, 1])
    np.testing.assert_allclose(
        native["extrinsic_cv"][:3] @ pose, np.eye(4)[:3], atol=1e-5
    )

    valid = np.isfinite(depth) & (depth > 0)
    rows, cols = np.nonzero(valid)
    pixels = np.column_stack((cols, rows, np.ones_like(rows)))
    cv = (pixels @ np.linalg.inv(intrinsic.astype(float)).T) * depth[valid, None]
    calibrated = cv @ pose[:3, :3].T + pose[:3, 3]
    np.testing.assert_allclose(calibrated, world[valid], atol=1e-5)

    # Position contains the renderer's actual first-hit XYZ, before depth unprojection.
    position = camera.get_picture("Position")[..., :3]
    projected = (position[valid].astype(float) * [1, -1, -1]) @ intrinsic.T
    offsets = projected[:, :2] / projected[:, 2:] - pixels[:, :2]
    median = np.median(offsets, axis=0)
    mask = camera.get_picture("Segmentation")[..., 1] == entity_id
    selected = mask & valid
    if name == "head" and not selected.any():
        raise ValueError(f"No visible surface for entity {entity_id} in head camera")
    hits = position[selected].astype(float) @ gl[:3, :3].T + gl[:3, 3]
    meta = {
        **metadata,
        **{
            key: value.tolist() if isinstance(value, np.ndarray) else value
            for key, value in native.items()
        },
        "camera_name": name,
        "extrinsic_cam2world": pose.tolist(),
        "world_unprojection_offset_uv": [0, 0],
        "gt_ray_offset_uv": median.tolist(),
        "gt_offset_abs_deviation_p99_uv": np.percentile(
            abs(offsets - median), 99, axis=0
        ).tolist(),
        "cv_native_world_max_error_m": float(
            np.linalg.norm(calibrated - world[valid], axis=1).max()
        ),
    }
    write_view(output, name, meta, rgb, depth, world, mask, np.argwhere(selected), hits)


def _robotwin_frame(env, args, output, info):
    import sapien
    from robotwin.assets import validate_root

    from components.sim.robotwin.observation import ROBOTWIN_CAMERAS

    sub = env._sub_env(0)
    with sub.lock:
        task = sub.task
        obs = task.get_obs()["observation"]
        target = getattr(task, args.target).actor
        gravity = task.scene.physx_system.config.gravity
        up = -gravity / np.linalg.norm(gravity)
        # Only support-dependent geometry references require a PhysX contact.
        needs_contact = args.profile == "standard" or bool({"rigid", "box"}.intersection(args.shapes))
        if needs_contact and not any(
            {body.entity for body in contact.bodies} == {target, task.table}
            for contact in task.scene.get_contacts()
        ):
            raise ValueError(f"Expected {target.name} to be in contact with the table")
        metadata = {
            "world_frame_id": f"robotwin_world/{output.name}",
            "up_direction": up.tolist(),
            "framebuffer_samples": sapien.render.get_msaa(),
            "camera_shader": Path(sapien.render.get_camera_shader_dir()).name,
            "ray_tracing_samples_per_pixel": sapien.render.get_ray_tracing_samples_per_pixel(),
            "gt_source": "SAPIEN Position.xyz and Segmentation entity ID from the same capture; depth shares Position.z",
        }
        for name, key in zip(
            ROBOTWIN_CAMERAS,
            ("head_camera", "left_camera", "right_camera"),
            strict=True,
        ):
            _robotwin_view(
                output,
                name,
                env._get_camera(sub, name),
                obs[key]["rgb"],
                target.per_scene_id,
                metadata,
            )

        visual = target.find_component_by_type(sapien.render.RenderBodyComponent)
        # An identity-pose copy gives the same tight mesh bounds in body coordinates.
        local = sapien.Entity()
        copy = visual.clone()
        local.add_component(copy)
        bounds = copy.compute_global_aabb_tight()
        assets = []
        if args.profile == "geometry":
            triangles = []
            for shape in visual.render_shapes:
                if isinstance(shape, sapien.render.RenderShapeBox):
                    scale = shape.half_size
                    assets.append(f"box/{scale.tolist()}")
                else:
                    scale = shape.scale
                    assets.append(
                        Path(shape.filename)
                        .relative_to(
                            Path(args.assets_path).resolve() / "assets/objects"
                        )
                        .as_posix()
                    )
                transform = (target.pose * shape.local_pose).to_transformation_matrix()
                for part in shape.parts:
                    v = np.asarray(part.vertices, dtype=float) * scale
                    triangles.append(
                        v[part.triangles] @ transform[:3, :3].T + transform[:3, 3]
                    )
            triangles = np.concatenate(triangles)
            bbox = [triangles.min(axis=(0, 1)), triangles.max(axis=(0, 1))]
            np.testing.assert_allclose(
                bbox, visual.compute_global_aabb_tight(), atol=2e-6
            )
            _geometry_gt(
                output,
                args.shapes,
                triangles,
                target.pose.to_transformation_matrix()[:3, :3],
                up,
                float(task.table.pose.p @ up),
                ROBOTWIN_CAMERAS,
            )
        write_json(
            output / "gt/object.json",
            {
                "instance": target.name,
                **({"visual_assets": assets} if assets else {}),
                "task_attribute": args.target,
                "entity_id": target.per_scene_id,
                "position_world_m": target.pose.p.tolist(),
                "quaternion_wxyz": target.pose.q.tolist(),
                "visual_bounds_body_m": bounds.tolist(),
                "visual_size_body_xyz_m": np.ptp(bounds, axis=0).tolist(),
                "visual_bounds_world_m": visual.compute_global_aabb_tight().tolist(),
                "support_geom": task.table.name,
                "support_height_m": float(task.table.pose.p @ up),
            },
        )
    return {
        "simulator": "RoboTwin",
        "robotwin_version": version("rlinf-robotwin-runtime"),
        "sapien_version": version("sapien"),
        "assets_revision": validate_root(args.assets_path)["revision"],
        "task_name": args.task,
        "task_config": args.task_config,
        "task_language": info["instruction"],
        "seed": info["episode_status"]["actual_seed"],
        "cameras": ROBOTWIN_CAMERAS,
        "query": args.prompt,
    }


def _robotwin(jobs):
    from components.sim.robotwin.env_server import RoboTwinEnvFacade, make_env

    first = jobs[0]
    config = dict(task_name=first.task, task_config=first.task_config, seed=first.seed)
    env = make_env(**config, assets_path=first.assets_path)
    facade = RoboTwinEnvFacade(env, metadata=config)
    try:
        for args in jobs:
            if args is not first:
                # Native reset builds language from the prewalk for the requested seed.
                sub = env._sub_env(0)
                sub.env_seed = args.seed
                sub.setup_task()
                facade = RoboTwinEnvFacade(env, metadata=dict(config, seed=args.seed))
            _, info = facade.reset()
            _publish(args, env, _robotwin_frame, info)
    finally:
        facade.close()


def _publish(args, env, capture, *extra):
    with TemporaryDirectory(dir=args.output.parent) as temp:
        sample = Path(temp) / args.output.name
        sample.mkdir()
        metadata = capture(env, args, sample, *extra)
        if args.profile == "geometry":
            metadata["geometry_modes"] = [m for group in args.shapes for m in GROUPS[group]]
        write_json(
            sample / "sample.json",
            {
                "schema_version": 2,
                "sample_id": sample.name,
                "step": 0,
                "point_seed": args.point_seed,
                **metadata,
            },
        )
        if not args.single and args.output.is_dir():
            if (args.output / "sample.json").is_file():
                return
            args.output.rename(Path(temp) / "incomplete")
        sample.rename(args.output)


def main() -> None:
    """Record or resume a dataset, or capture one custom reset frame."""
    selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    selector.add_argument(
        "--simulator", choices=("libero", "robotwin"), default="libero"
    )
    selector.add_argument(
        "--single", action="store_true", help="Record one custom sample"
    )
    selector.add_argument(
        "--profile", choices=("standard", "geometry"), default="standard"
    )
    mode, _ = selector.parse_known_args()
    parser = argparse.ArgumentParser(
        prog="python -m tool_test.record", parents=[selector], allow_abbrev=False,
        description="Record a standard or shape-specific geometry dataset, or one custom sample.",
        epilog=None if mode.single else "Use --single --help for custom sample options.",
    )
    parser.add_argument(
        "--output", required=True, type=Path,
        help="Dataset directory to create or resume, or new sample directory with --single",
    )
    libero = mode.simulator == "libero"
    if not libero:
        parser.add_argument("--assets-path", default="checkpoints/robotwin_assets")
    if mode.single:
        if mode.profile == "geometry":
            parser.add_argument("--shape", dest="shapes", nargs="+", choices=GROUPS, required=True)
        parser.add_argument("--seed", type=int, default=0)
        parser.add_argument("--point-seed", type=int, default=0)
        parser.add_argument(
            "--target", help="Movable instance or table-supported rigid actor attribute"
        )
        parser.add_argument("--prompt", help="Visual description of the target")
        if libero:
            parser.add_argument("--suite", default="libero_object_swap")
            parser.add_argument("--task-id", type=int, default=0)
            parser.add_argument("--init-id", type=int, default=0)
            parser.add_argument("--camera", choices=("agentview", "wrist"), default="agentview")
            parser.add_argument("--resolution", type=int, default=1024)
        else:
            parser.add_argument("--task")
            parser.add_argument("--task-config", default="demo_clean")
    else:
        manifest = (
            geometry_samples if mode.profile == "geometry" else standard_samples
        )(mode.simulator)
        parser.add_argument(
            "--limit",
            type=int,
            default=len(manifest),
            help=f"Record the first N samples (1–{len(manifest)})",
        )
        parser.add_argument(
            "--workers", type=int, default=1, help="Parallel simulator processes (default: 1)"
        )
    args, unknown = parser.parse_known_args()
    if unknown:
        parser.error(
            f"unrecognized arguments for --simulator {mode.simulator}: {' '.join(unknown)}. "
            "Use --single for custom settings or --limit for the first N samples."
        )
    if mode.single:
        if args.profile == "geometry" and len(set(args.shapes)) != len(args.shapes):
            parser.error("--shape requires distinct groups")
        if min(args.seed, args.point_seed) < 0:
            parser.error("--seed and --point-seed must be nonnegative")
        if libero and (args.resolution < 1 or min(args.task_id, args.init_id) < 0):
            parser.error("expected positive --resolution and nonnegative --task-id and --init-id")
        if not libero and not (args.task and args.target and args.prompt):
            parser.error("--simulator robotwin requires --task --target --prompt")
        if args.output.exists() or args.output.is_symlink():
            parser.error(f"Output already exists: {args.output}")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        jobs = [args]
    else:
        if not 1 <= args.limit <= len(manifest):
            parser.error(f"--limit must be between 1 and {len(manifest)}")
        if args.workers < 1:
            parser.error("--workers must be a positive integer")
        if args.output.exists() and not args.output.is_dir():
            parser.error(f"Expected a dataset directory: {args.output}")
        args.output.mkdir(parents=True, exist_ok=True)
        if args.profile == "geometry":
            stale = {p.parent.name for p in args.output.glob("*/sample.json")} - {r["sample_id"] for r in manifest}
            if stale:
                parser.error(f"Unexpected samples in geometry dataset: {sorted(stale)}")
        jobs = []
        for row in manifest[:args.limit]:
            output = args.output / row["sample_id"]
            if not (output / "sample.json").is_file():
                jobs.append(argparse.Namespace(**(vars(args) | row | {"output": output})))
    record, key = (_libero, attrgetter("suite", "task_id")) if libero else (
        _robotwin, attrgetter("task", "task_config")
    )
    groups = {}
    for job in jobs:
        groups.setdefault(key(job), []).append(job)
    if not mode.single and args.workers > 1 and groups:
        with get_context("spawn").Pool(min(args.workers, len(groups))) as pool:
            pool.map(record, groups.values(), chunksize=1)
    else:
        for group in groups.values():
            record(group)
    if not mode.single and args.profile == "geometry":
        validate_geometry_samples(args.output, manifest[:args.limit])


if __name__ == "__main__":
    main()
