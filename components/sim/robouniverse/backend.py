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

"""Isolate a single RoboUniverse operable environment from the RPent worker."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import os
import sys
import tempfile
from multiprocessing.connection import Connection
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

_RLINF_DATA_PACKAGE = "rlinf.envs.sim.robouniverse"
_CAMERA_ROLES = ("external", "wrist")
_VERDICTS = ("success", "failure", "inconclusive")
_PIPER_URDF_SHA256 = "fdc7d17b62be6e3315a93460cdb47baccd0aef1ae975b0e1a29437d79dce9d09"
_PIPER_X_URDF_SHA256 = (
    "7d4b9bcb49f9d337fa429a681c360af9a86a465ebd2d6d405aecfa0ddd7b20d8"
)


def _workspace_entrypoint(value: str) -> Any:
    module, name = value.split(":", 1)
    return getattr(importlib.import_module(module), name)


def _extract_camera_calibration_entry(
    data: Any, camera: dict[str, Any], role: str
) -> dict[str, Any] | None:
    if not isinstance(data, dict):
        return None
    cid = str(camera["id"])

    def _pick_K(entry: dict[str, Any]) -> list[list[float]] | None:
        for kname in (
            f"K_{cid}",
            f"K_{role}",
            "K",
            "intrinsic_K",
            "intrinsic_matrix",
            "K_px",
            "camera_matrix",
            "intrinsics",
        ):
            val = entry.get(kname)
            if isinstance(val, list) and len(val) == 3:
                return val
            if isinstance(val, dict):
                for subk in (cid, role, "K", "matrix"):
                    if isinstance(val.get(subk), list) and len(val[subk]) == 3:
                        return val[subk]
                if all(x in val for x in ("fx", "fy", "cx", "cy")):
                    return [
                        [float(val["fx"]), 0.0, float(val["cx"])],
                        [0.0, float(val["fy"]), float(val["cy"])],
                        [0.0, 0.0, 1.0],
                    ]
        if all(x in entry for x in ("fx", "fy", "cx", "cy")):
            return [
                [float(entry["fx"]), 0.0, float(entry["cx"])],
                [0.0, float(entry["fy"]), float(entry["cy"])],
                [0.0, 0.0, 1.0],
            ]
        return None

    def _normalize_entry(entry: dict[str, Any]) -> dict[str, Any]:
        out = dict(entry)
        k_mat = _pick_K(entry)
        if k_mat is not None:
            out["intrinsic_K"] = np.asarray(k_mat, dtype=np.float64).tolist()
        return out

    # 1. Direct lookup by camera id or role
    for key in (cid, role):
        if isinstance(data.get(key), dict):
            return _normalize_entry(data[key])
    # 2. Nested under "cameras" (dict or list)
    cams_node = data.get("cameras")
    if isinstance(cams_node, dict):
        for key in (cid, role):
            if isinstance(cams_node.get(key), dict):
                return _normalize_entry(cams_node[key])
    elif isinstance(cams_node, list):
        for item in cams_node:
            if isinstance(item, dict) and (
                item.get("id") in (cid, role)
                or item.get("role") in (cid, role)
                or item.get("name") in (cid, role)
            ):
                return _normalize_entry(item)
    # 3. Keyed by USD prim path (e.g. "/World/External", "/World/Right/link6/Wrist")
    for key, val in data.items():
        if isinstance(val, dict) and _pick_K(val) is not None:
            kl = str(key).lower()
            # Use the same prim labels as the Isaac RGB-D extension.
            is_wrist = any(
                w in kl
                for w in ("wrist", "hand", "link6", "gripper", "panda_link", "tool")
            )
            if (role == "wrist" and is_wrist) or (role == "external" and not is_wrist):
                return _normalize_entry(val)
    # 4. Top-level dict itself holds per-camera or shared K
    if _pick_K(data) is not None:
        return _normalize_entry(data)
    return None


def _camera_metadata(
    workspace: Path, cameras: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    calibrations: dict[str, Any] = {}
    for role, camera in cameras.items():
        calibration_path = camera.get("calibration_path")
        if not calibration_path:
            continue
        path = (workspace / calibration_path).resolve()
        if not path.is_relative_to(workspace):
            raise ValueError(
                f"Camera calibration for {role!r} escapes the task workspace"
            )
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            entry = _extract_camera_calibration_entry(data, camera, role)
            if entry is not None:
                if "width" not in entry and "width" in camera:
                    entry["width"] = camera["width"]
                if "height" not in entry and "height" in camera:
                    entry["height"] = camera["height"]
                calibrations[role] = entry
    return calibrations


def _resolve_intrinsic_K(
    cal_entry: dict[str, Any] | None,
    usd_cam: dict[str, Any] | None,
    height: int,
    width: int,
) -> list[list[float]] | None:
    """Resolve 3x3 pinhole intrinsic_K from camera_calibration.json validated against UsdGeom.Camera."""
    fx_usd: float | None = None
    cx_usd = width * 0.5
    cy_usd = height * 0.5
    va_usd = 0.0
    if isinstance(usd_cam, dict):
        focal = float(usd_cam.get("focal") or 0.0)
        ha = float(usd_cam.get("ha") or 0.0)
        va_usd = float(usd_cam.get("va") or 0.0)
        hao = float(usd_cam.get("hao") or 0.0)
        vao = float(usd_cam.get("vao") or 0.0)
        if focal > 0.0 and ha > 0.0:
            fx_usd = width * focal / ha
            cx_usd = width * 0.5 - (hao * fx_usd / focal)
            cy_usd = height * 0.5 + (vao * fx_usd / focal)

    K: np.ndarray | None = None
    if isinstance(cal_entry, dict):
        raw_k = cal_entry.get("intrinsic_K") or cal_entry.get("K")
        if raw_k is not None:
            cand = np.asarray(raw_k, dtype=np.float64)
            if cand.shape == (3, 3) and np.isfinite(cand).all():
                K = cand.copy()
                cal_w = cal_entry.get("width")
                cal_h = cal_entry.get("height")
                res = (
                    cal_entry.get("resolution")
                    or cal_entry.get("dimensions")
                    or cal_entry.get("size")
                )
                if (
                    (cal_w is None or cal_h is None)
                    and isinstance(res, list)
                    and len(res) == 2
                ):
                    cal_w, cal_h = res[0], res[1]
                if cal_w and cal_h and (int(cal_w) != width or int(cal_h) != height):
                    K[0, :] *= width / float(cal_w)
                    K[1, :] *= height / float(cal_h)

    if K is not None:
        # Reconcile Omniverse horizontal-conform square pixels if verticalAperture was left at USD default 15.2908 mm.
        if (
            fx_usd is not None
            and abs(K[0, 0] - fx_usd) <= 1.0
            and abs(K[1, 1] - fx_usd) > 1.0
            and abs(va_usd - 15.2908) < 1e-2
        ):
            K[1, 1] = fx_usd
        return K.tolist()

    if fx_usd is not None:
        return [
            [float(fx_usd), 0.0, float(cx_usd)],
            [0.0, float(fx_usd), float(cy_usd)],
            [0.0, 0.0, 1.0],
        ]
    return None


def _public_observation(
    raw: dict[str, Any],
    camera_ids: dict[str, str],
    joint_count: int,
    step: int,
    joint_projection: tuple[int, list[int]] | None = None,
) -> dict[str, Any]:
    rgb = {}
    for role, camera_id in camera_ids.items():
        image = np.asarray(raw["rgb"][camera_id])
        if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
            raise ValueError(
                f"Expected an H×W×3 uint8 RGB image for camera {camera_id!r}"
            )
        rgb[role] = np.ascontiguousarray(image)
    joint_position = np.asarray(raw["proprio"]["joint_position"], dtype=np.float64)
    if joint_projection is not None:
        # Some backends already return just the action joints.
        observation_width, indices = joint_projection
        if joint_position.shape == (observation_width,):
            joint_position = joint_position[indices]
    if joint_position.shape != (joint_count,) or not np.all(
        np.isfinite(joint_position)
    ):
        raise ValueError(f"Expected {joint_count} finite measured joint positions")
    return {"rgb": rgb, "joint_position": joint_position, "step": step}


def _official_verdict(backend: Any, spec: dict[str, Any], work_dir: Path) -> str:
    with tempfile.TemporaryDirectory(prefix="evidence-", dir=work_dir) as path:
        evidence = Path(path)
        exported = backend.export_evidence(evidence)
        if not exported or not exported.get("files"):
            raise ValueError("RoboUniverse export_evidence returned no files")
        evaluate = _workspace_entrypoint(spec["evaluator_entrypoint"])
        verdict = evaluate(run_dir=evidence).get("verdict")
        if verdict not in _VERDICTS:
            raise ValueError(
                f"RoboUniverse verifier returned an invalid verdict {verdict!r}"
            )
        return verdict


def _load_upstream_data_module(directory: Path, name: str) -> ModuleType:
    # Execute the pinned data helper in this private interpreter. The enclosing
    # RLinf packages initialize the training stack, which Isaac does not need.
    qualified_name = f"{_RLINF_DATA_PACKAGE}.{name}"
    spec = importlib.util.spec_from_file_location(
        qualified_name, directory / f"{name}.py"
    )
    if spec is None or spec.loader is None:
        raise ImportError(
            f"Cannot load RLinf RoboUniverse data module {name!r} from {directory}"
        )
    module = importlib.util.module_from_spec(spec)
    sys.modules[qualified_name] = module
    spec.loader.exec_module(module)
    return module


def _episode_seed(spec: dict[str, Any], request: dict[str, Any]) -> int:
    seeds = spec["reset"]["supported_seeds"]
    seed = seeds[0] if request["seed"] is None else request["seed"]
    if seed not in seeds:
        raise ValueError(
            f"Case {request['case']!r} does not support seed {seed}. Supported seeds {seeds}"
        )
    return seed


def _copy_urdf(source: Path, dest: Path, digest: str) -> None:
    payload = source.read_bytes()
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError("Invalid cached robot model")
    dest.write_bytes(payload)


def _load_task(
    request: dict[str, Any],
) -> tuple[Any, dict[str, str], dict[str, Any], dict[str, Any]]:
    upstream = Path(request["rlinf_root"]).joinpath(*_RLINF_DATA_PACKAGE.split("."))
    catalog = _load_upstream_data_module(upstream, "catalog")
    materializer = _load_upstream_data_module(upstream, "materializer")

    work_dir = Path(request["work_dir"])
    data_root = request["data_root"]
    (record,) = catalog.RoboUniverseCatalog(data_root).select(cases=[request["case"]])
    if request["robot"] is not None and request["robot"] != record.robot:
        raise ValueError(
            f"Case {record.case!r} belongs to the {record.robot!r} robot family"
        )
    asset_cache_dir = os.environ.get("RPENT_ROBOUNIVERSE_ASSET_CACHE")
    task = materializer.TaskMaterializer(
        data_root,
        work_dir,
        asset_cache_dir=asset_cache_dir,
        max_cached_tasks=1,
        verify_sha256=True,
    ).materialize(record)
    spec = task.env_spec
    if spec.get("delivery_api") != "operable-env/0.1":
        raise ValueError(
            f"Unsupported RoboUniverse delivery API {spec.get('delivery_api')!r}"
        )
    os.environ["RPENT_R1_ROBOT"] = record.robot
    seed = _episode_seed(spec, request)

    action = spec["action"]
    if action["kind"] != "joint_position_target":
        raise ValueError(f"Expected joint position targets, found {action['kind']!r}")
    names, units = action["names"], action["units"]
    lower, upper = (
        np.asarray(action[bound], dtype=np.float64) for bound in ("lower", "upper")
    )
    shape = (len(names),)
    if (
        not names
        or len(units) != len(names)
        or lower.shape != shape
        or upper.shape != shape
        or not np.isfinite(lower).all()
        or not np.isfinite(upper).all()
        or np.any(lower > upper)
    ):
        raise ValueError("Invalid RoboUniverse action names, units, or bounds")
    cameras = {
        camera.get("role", camera["id"]): camera
        for camera in spec["observation"]["cameras"]
    }
    if not all(role in cameras for role in _CAMERA_ROLES):
        raise ValueError(
            "RoboUniverse task must provide external and wrist RGB cameras"
        )
    camera_ids = {role: cameras[role]["id"] for role in _CAMERA_ROLES}
    workspace = Path(task.workspace_dir).resolve()
    runtime = Path(task.runtime_dir).resolve()
    metadata = {
        "robot": record.robot,
        "case": record.case,
        "seed": seed,
        "max_episode_steps": request["max_episode_steps"],
        "control_space": request["control_space"],
        "archive_sha256": record.sha256,
        "joint_names": names,
        "joint_units": units,
        "action_lower": lower.tolist(),
        "action_upper": upper.tolist(),
        "control_dt_s": spec["timing"]["control_dt_s"],
        "camera_calibration": _camera_metadata(
            workspace, {role: cameras[role] for role in _CAMERA_ROLES}
        ),
    }
    if record.robot == "agilex":
        model_root = runtime / "models/agilex/piper_isaac_sim"
        for key, relative_path, digest in (
            (
                "piper_urdf",
                "piper_description/urdf/piper_description_v100_camera.urdf",
                _PIPER_URDF_SHA256,
            ),
            (
                "piper_x_urdf",
                "piper_x_description/urdf/piper_x_description.urdf",
                _PIPER_X_URDF_SHA256,
            ),
        ):
            path = model_root / relative_path
            if not path.is_file() and asset_cache_dir:
                cached = Path(asset_cache_dir) / digest
                if cached.is_file():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    _copy_urdf(cached, path, digest)
            if path.is_file():
                metadata[key] = str(path)
    bridge_dir = (workspace.parent / "bridge").resolve()
    if bridge_dir.is_dir():
        if str(bridge_dir) not in sys.path:
            sys.path.insert(0, str(bridge_dir))
        cur_pp = os.environ.get("PYTHONPATH", "")
        pp_parts = [p for p in cur_pp.split(os.pathsep) if p]
        if str(bridge_dir) not in pp_parts:
            pp_parts.append(str(bridge_dir))
            os.environ["PYTHONPATH"] = os.pathsep.join(pp_parts)
    sys.path.insert(0, str(workspace))
    os.chdir(workspace)
    (workspace / "output").mkdir(exist_ok=True)
    create_backend = _workspace_entrypoint(spec["backend_entrypoint"])
    backend = create_backend(
        workspace=workspace, runtime_root=runtime, device=request["device"]
    )
    return (
        backend,
        camera_ids,
        spec,
        {"metadata": metadata, "instruction": task.instruction},
    )


def _synchronized_depth(
    observation: dict[str, Any], calibration: dict[str, Any], folder: Path
) -> dict[str, dict[str, Any]]:
    """Match depth to the actual public RGB, never just a resolution or a timestamp."""
    result = {}
    images = observation["rgb"]
    digests = {
        name: hashlib.sha256(image.tobytes()).hexdigest()
        for name, image in images.items()
    }
    for path in folder.glob("*.npz"):
        name = path.stem.partition("-")[0]
        if name not in digests:
            continue
        try:
            packet = np.load(path, allow_pickle=False)
        except FileNotFoundError:
            continue  # Kit detached this product during the scan.
        with packet:
            if packet["rgb_digest"].item() != digests[name]:
                continue
            h, w = images[name].shape[:2]
            depth = packet["depth"]
            if depth.shape != (h, w):
                continue
            camera = json.loads(packet["camera"].item())
            k = _resolve_intrinsic_K(calibration.get(name), camera, h, w)
            if k is None:
                continue
            if name in result and result[name]["camera_prim_path"] != camera.get(
                "path", ""
            ):
                # Identical RGB from distinct cameras cannot identify a projection.
                del result[name], digests[name]
                continue
            result[name] = {
                "depth_m": depth,
                "camera_prim_path": camera.get("path", ""),
                "intrinsic_K": k,
                "camera_to_world": packet["camera_to_world"],
            }
    return result


def _serve(connection: Connection) -> None:
    backend = None
    try:
        operation, request = connection.recv()
        if operation != "open":
            raise ValueError("Expected a RoboUniverse open request")
        work_dir = Path(request["work_dir"])
        backend, cameras, spec, opened = _load_task(request)
        metadata = opened["metadata"]
        action_names = list(metadata["joint_names"])
        joint_count = len(action_names)
        obs_joint_names = list(spec.get("observation", {}).get("joint_names") or [])
        joint_projection = None
        if (
            obs_joint_names
            and obs_joint_names != action_names
            and all(name in obs_joint_names for name in action_names)
        ):
            joint_projection = (
                len(obs_joint_names),
                [obs_joint_names.index(name) for name in action_names],
            )

        latest_obs: dict[str, Any] = {}

        sensor_dir = work_dir / "sensors"

        def reset_episode(episode: dict[str, Any]) -> dict[str, Any]:
            nonlocal latest_obs
            for path in sensor_dir.glob("*.npz"):
                path.unlink(missing_ok=True)
            (sensor_dir / "mounts.json").unlink(missing_ok=True)
            current = {
                **metadata,
                "seed": _episode_seed(spec, episode),
                "max_episode_steps": episode["max_episode_steps"],
                "control_space": episode["control_space"],
            }
            state = backend.reset(seed=current["seed"])
            if current["control_space"] != "joints":
                mounts_path = sensor_dir / "mounts.json"
                if mounts_path.is_file():
                    current["robot_mounts"] = json.loads(mounts_path.read_text())[
                        "arms"
                    ]
            latest_obs = _public_observation(
                state, cameras, joint_count, 0, joint_projection
            )
            return {
                **opened,
                "metadata": current,
                "observation": latest_obs,
            }

        step = 0
        connection.send({"result": reset_episode(request)})
        confirmed_verdict: str | None = None
        while True:
            operation, value = connection.recv()
            if operation == "close":
                return
            if operation == "reset":
                result = reset_episode(value)
                step = 0
                confirmed_verdict = None
                connection.send({"result": result})
                continue
            if operation == "rgbd":
                result = _synchronized_depth(
                    latest_obs, metadata["camera_calibration"], sensor_dir
                )
                connection.send({"result": result})
                continue
            if operation in ("finish", "probe_success"):
                verdict = confirmed_verdict or _official_verdict(
                    backend, spec, work_dir
                )
                if operation == "finish" or verdict == "success":
                    confirmed_verdict = verdict
                result = (
                    verdict
                    if operation == "finish"
                    else {"confirmed_success": verdict == "success"}
                )
                connection.send({"result": result})
                continue
            if confirmed_verdict is not None:
                raise RuntimeError("RoboUniverse episode has finished")
            if operation != "step":
                raise ValueError(f"Unknown simulator operation {operation!r}")
            state = backend.step(np.asarray(value, dtype=np.float64))
            step += 1
            latest_obs = _public_observation(
                state, cameras, joint_count, step, joint_projection
            )
            connection.send({"result": latest_obs})
    except EOFError:
        pass
    except Exception as exc:
        connection.send({"error": (type(exc).__name__, str(exc))})
    finally:
        if backend is not None:
            backend.close()


if __name__ == "__main__":
    with Connection(int(os.environ.pop("RPENT_R1_CHANNEL"))) as channel:
        _serve(channel)
