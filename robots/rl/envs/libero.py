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

"""LIBERO single-arm Panda general-frame adapter and in-process warm host."""

from __future__ import annotations

import functools
import glob
import importlib
import importlib.util
import io
import itertools
import math
import os
import pickle
import re
import sys
import zipfile
from dataclasses import dataclass
from typing import Annotated, Any

import numpy as np
from pydantic import Field
from scipy.spatial.transform import Rotation

from robots.rl import geometry
from robots.rl.geometry import Coordinates, grasp_axes
from robots.rl.perception import RecordedPerception
from rpent.tools import ToolResult, tool

SIM_CAMERAS: dict[str, str] = {"agentview": "agentview", "wrist": "robot0_eye_in_hand"}
IMAGE_SIZE = 1024


@dataclass(frozen=True)
class ControlConfig:
    """Backend servo limits; planners never set these."""

    position_step_m: float = 0.03
    rotation_step_rad: float = 0.12
    position_tolerance_m: float = 0.004
    rotation_tolerance_rad: float = 0.02
    settle_speed_m: float = 0.001
    settle_speed_rad: float = 0.005
    max_motion_steps: int = 300
    stall_steps: int = 15
    stall_progress_m: float = 0.002
    stall_progress_rad: float = 0.01
    opening_tolerance: float = 0.08
    max_gripper_steps: int = 40
    settle_steps: int = 3
    settle_opening: float = 0.01
    segment_min_score: float = 0.2


@dataclass(frozen=True)
class Measurement:
    """Measured end-effector pose and normalized gripper opening."""

    xyz: np.ndarray
    rotation: np.ndarray
    opening: float

    def state(self) -> dict[str, Any]:
        return {
            "pose": {
                "xyz": [round(float(value), 4) for value in self.xyz],
                "orientation_rpy": geometry.rpy_of(self.rotation),
            },
            "opening": round(self.opening, 3),
        }


def _clip_norm(vector: np.ndarray, limit: float) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    return vector if norm <= limit else vector * (limit / norm)


def _stalled(errors: list[tuple[float, float]], config: ControlConfig) -> bool:
    if len(errors) <= config.stall_steps:
        return False
    (old_d, old_a), (d, a) = errors[-1 - config.stall_steps], errors[-1]
    return old_d - d < config.stall_progress_m and old_a - a < config.stall_progress_rad


_BDDL_LANG_RE = re.compile(r"\(:language\s+([^)]+)\)")


def _quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """Convert [x, y, z, w] quaternion to axis-angle (matches rlinf/robosuite)."""
    q = np.asarray(quat, dtype=np.float64)
    w = float(np.clip(q[3], -1.0, 1.0))
    den = math.sqrt(max(0.0, 1.0 - w * w))
    if math.isclose(den, 0.0):
        return np.zeros(3, dtype=np.float64)
    return (q[:3] * 2.0 * math.acos(w)) / den


def _grab_language_from_filename(bddl_file: str) -> str:
    if bddl_file and bddl_file[0].isupper():
        if "SCENE10" in bddl_file:
            language = " ".join(bddl_file[bddl_file.find("SCENE") + 8 :].split("_"))
        else:
            language = " ".join(bddl_file[bddl_file.find("SCENE") + 7 :].split("_"))
    else:
        language = " ".join(bddl_file.split("_"))
    end = language.find(".bddl")
    return language[:end] if end >= 0 else language


def _read_bddl_language(bddl_path: str) -> str | None:
    try:
        with open(bddl_path, encoding="utf-8") as fh:
            match = _BDDL_LANG_RE.search(fh.read())
        return match.group(1).strip() if match else None
    except OSError:
        return None


def _repoint_libero_config(libero_core: Any) -> str:
    installed_root = os.path.dirname(os.path.abspath(libero_core.__file__))
    try:
        configured_root = libero_core.get_libero_path("benchmark_root")
    except Exception:
        configured_root = None
    if configured_root != installed_root:
        libero_core.set_libero_default_path(installed_root)
    return installed_root


@functools.lru_cache(maxsize=4)
def _load_libero_package(variant: str) -> tuple[Any, Any, str]:
    """Import LIBERO core + envs without importing benchmark (avoids torch)."""
    if variant in ("pro", "plus"):
        sys.path[:] = [p for p in sys.path if "opt/libero" not in p]
        pkg_name = f"libero{variant}"
        core_name = f"{pkg_name}.{pkg_name}"
        real_pkg = importlib.import_module(pkg_name)
        real_core = importlib.import_module(core_name)
        try:
            real_envs = importlib.import_module(f"{core_name}.envs")
        except ImportError:
            real_envs = importlib.import_module(f"{pkg_name}.envs")
        sys.modules["libero"] = real_pkg
        sys.modules["libero.libero"] = real_core
        sys.modules["libero.libero.envs"] = real_envs
    else:
        real_core = importlib.import_module("libero.libero")
        real_envs = importlib.import_module("libero.libero.envs")
    installed_root = _repoint_libero_config(real_core)
    os.environ["LIBERO_ASSET_ROOT"] = os.path.join(installed_root, "assets")
    os.environ["LIBERO_BDDL_PATH"] = os.path.join(installed_root, "bddl_files")
    os.environ["LIBERO_INIT_STATES_PATH"] = os.path.join(installed_root, "init_files")
    return real_core, real_envs, installed_root


@functools.lru_cache(maxsize=4)
def _load_task_map(installed_root: str) -> dict[str, list[str]]:
    """Load libero_suite_task_map.py directly without executing benchmark/__init__.py (no torch)."""
    map_path = os.path.join(installed_root, "benchmark", "libero_suite_task_map.py")
    spec = importlib.util.spec_from_file_location("_rpent_libero_task_map", map_path)
    if spec is None or spec.loader is None:
        raise FileNotFoundError(f"Could not locate LIBERO task map at {map_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return dict(mod.libero_task_map)


@functools.lru_cache(maxsize=128)
def _load_init_states_no_torch(init_path: str) -> tuple[np.ndarray, ...]:
    """Load a LIBERO .pruned_init file with stdlib pickle/zipfile (zero torch import)."""
    with open(init_path, "rb") as fh:
        magic = fh.read(2)
    loaded: Any = None
    if magic != b"PK":
        with open(init_path, "rb") as fh:
            loaded = pickle.load(fh)
    else:
        with zipfile.ZipFile(init_path, "r") as zf:
            names = zf.namelist()
            data_pkl = next(n for n in names if n.endswith("data.pkl"))
            prefix = data_pkl[: -len("data.pkl")]
            raw = zf.read(data_pkl)
            try:
                loaded = pickle.loads(raw)
            except Exception:
                storage_dtypes = {
                    "DoubleStorage": np.float64,
                    "FloatStorage": np.float32,
                    "HalfStorage": np.float16,
                    "LongStorage": np.int64,
                    "IntStorage": np.int32,
                    "ShortStorage": np.int16,
                    "ByteStorage": np.uint8,
                    "CharStorage": np.int8,
                    "BoolStorage": np.bool_,
                }

                class _NoTorchUnpickler(pickle.Unpickler):
                    def persistent_load(self, pid: Any) -> np.ndarray:
                        _, stype, key, _, numel = pid
                        blob = zf.read(f"{prefix}data/{key}")
                        return np.frombuffer(blob, dtype=stype, count=numel).copy()

                    def find_class(self, module: str, name: str) -> Any:
                        if module == "torch" and name in storage_dtypes:
                            return storage_dtypes[name]
                        if module == "torch._utils" and name == "_rebuild_tensor_v2":
                            def _rebuild(
                                storage, offset, size, stride, req_grad, hooks
                            ):
                                count = int(np.prod(size)) if size else 1
                                return storage[offset : offset + count].reshape(size)

                            return _rebuild
                        return super().find_class(module, name)

                try:
                    loaded = _NoTorchUnpickler(io.BytesIO(raw)).load()
                except Exception:
                    import torch

                    loaded = torch.load(init_path, weights_only=False)
    arr = np.asarray(loaded)
    return tuple(np.asarray(state, dtype=np.float64) for state in arr)


def _resolve_libero_task(
    suite: str, task_id: int, variant: str, seed: int
) -> tuple[str, str, str, str]:
    """Resolve (bddl_path, init_path, language, pert_folder) identically to LiberoEnv."""
    core_mod, _, installed_root = _load_libero_package(variant)
    suite_lower = suite.lower()
    task_map = _load_task_map(installed_root)
    if suite_lower not in task_map:
        raise ValueError(f"Unknown LIBERO suite {suite!r} for variant {variant!r}")
    tasks = list(task_map[suite_lower])
    if not 0 <= task_id < len(tasks):
        raise ValueError(
            f"task_id must be in [0, {len(tasks)}) for suite {suite!r}; got {task_id}"
        )
    task_name = tasks[task_id]
    folder_name = suite_lower
    file_name = f"{task_name}.bddl"
    init_file_name = f"{task_name}.pruned_init"

    bddl_root = core_mod.get_libero_path("bddl_files")
    init_root = core_mod.get_libero_path("init_states")
    final_path = os.path.join(bddl_root, folder_name, file_name)
    raw_suffix = os.environ.get("LIBERO_SUFFIX", os.environ.get("LIBERO_PERTURBATION"))
    suite_keyword = suite_lower.replace("libero_", "").strip()

    if variant == "pro" and raw_suffix:
        pro_suffix = raw_suffix.replace(".bddl", "")
        valid_perts = ["_lan", "_object", "_swap", "_task"]
        if pro_suffix == "all":
            filter_perts = valid_perts
        else:
            norm = f"_{pro_suffix}" if not pro_suffix.startswith("_") else pro_suffix
            filter_perts = [norm] if norm in valid_perts else []
        if filter_perts:
            sub_dirs = [
                d
                for d in os.listdir(bddl_root)
                if os.path.isdir(os.path.join(bddl_root, d))
                and suite_keyword in d
                and any(d.endswith(p) for p in filter_perts)
            ]
            core_task_name = file_name.replace(".bddl", "")
            candidates: list[str] = []
            for sd in sub_dirs:
                tdir = os.path.join(bddl_root, sd)
                candidates.extend(
                    os.path.join(tdir, f)
                    for f in os.listdir(tdir)
                    if core_task_name in f and f.endswith(".bddl")
                )
            if candidates:
                candidates.sort()
                final_path = candidates[int(seed) % len(candidates)]
    elif variant == "plus" and raw_suffix:
        plus_suffix = raw_suffix.replace(".bddl", "")
        valid_perts = [
            "_light",
            "_language",
            "_table",
            "_add",
            "_tb",
            "_sample",
            "_level",
        ]
        if plus_suffix == "all":
            filter_perts = valid_perts
        else:
            norm = f"_{plus_suffix}" if not plus_suffix.startswith("_") else plus_suffix
            filter_perts = [norm] if norm in valid_perts else []
        if filter_perts:
            clean_name = file_name.replace(".bddl", "")
            for marker in valid_perts:
                if marker in clean_name:
                    clean_name = clean_name.split(marker)[0]
                    break
            suite_pattern = folder_name.replace("_", "").lower()
            candidates = []
            for d in os.listdir(bddl_root):
                full_d = os.path.join(bddl_root, d)
                if not os.path.isdir(full_d):
                    continue
                if suite_pattern not in d.replace("_", "").lower():
                    continue
                for f in glob.glob(os.path.join(full_d, "*.bddl")):
                    bn = os.path.basename(f)
                    if clean_name in bn and any(p in bn for p in filter_perts):
                        candidates.append(f)
            if candidates:
                candidates.sort()
                final_path = candidates[int(seed) % len(candidates)]

    pert_folder = os.path.basename(os.path.dirname(os.path.abspath(final_path)))
    bddl_lang = _read_bddl_language(final_path)
    language = bddl_lang if bddl_lang else _grab_language_from_filename(file_name)
    init_path = os.path.join(init_root, pert_folder, init_file_name)
    if not os.path.exists(init_path):
        init_path = os.path.join(init_root, folder_name, init_file_name)
    return final_path, init_path, language, pert_folder


class LocalLiberoEnv:
    """Direct in-process LIBERO host (zero SubprocVectorEnv, zero torch, single Renderer).

    Preserves 100% bit-exact 1024x1024 RGB-D rendering and physics equivalence with
    the legacy LiberoEnv path while eliminating redundant child processes, duplicate
    EGL offscreen contexts, and ~500 MiB/worker of unused torch memory.
    """

    def __init__(
        self,
        *,
        suite: str,
        task: int,
        seed: int,
        libero_type: str | None = None,
        max_episode_steps: int = 10000,
        record_artifacts: bool = False,
    ) -> None:
        from robots.libero.control import ControlObservation
        from robots.libero.suites import resolve_libero_type

        variant = resolve_libero_type(suite, libero_type)
        os.environ["LIBERO_TYPE"] = variant
        _, envs_mod, _ = _load_libero_package(variant)
        control_env_cls = getattr(envs_mod, "ControlEnv", None)
        if control_env_cls is None:
            env_wrapper_mod = importlib.import_module(
                f"{envs_mod.__name__}.env_wrapper"
            )
            control_env_cls = env_wrapper_mod.ControlEnv

        bddl_path, init_path, language, _ = _resolve_libero_task(
            suite, int(task), variant, int(seed)
        )
        self._suite = suite
        self._task_id = int(task)
        self._variant = variant
        self._bddl_path = bddl_path
        self._language = language
        self._record_artifacts = bool(record_artifacts)
        self._init_states = (
            _load_init_states_no_torch(init_path) if variant != "plus" else ()
        )
        if variant != "plus" and len(self._init_states) == 0:
            raise ValueError(
                f"Suite {suite!r}, task {task} has no initial states at {init_path}"
            )
        self.cache_key = (
            suite,
            int(task),
            variant,
            bddl_path,
            bool(record_artifacts),
        )

        env_kwargs: dict[str, Any] = {
            "bddl_file_name": bddl_path,
            "has_renderer": False,
            "has_offscreen_renderer": False,
            "use_camera_obs": False,
            "camera_depths": False,
            "horizon": int(max_episode_steps),
            "ignore_done": True,
            "hard_reset": False,
        }
        if os.environ.get("LIBERO_ROBOT_BASE"):
            env_kwargs["robots"] = [os.environ["LIBERO_ROBOT_BASE"]]

        self._raw = control_env_cls(**env_kwargs)
        self._wrapped = ControlObservation(self._raw)
        self._renderer: Any = None
        self._renderer_size: tuple[int, int] | None = None
        self._vopt: Any = None
        self._closed = False
        self._elapsed_steps = 0
        self._max_episode_steps = int(max_episode_steps)
        self._trial_id = 0
        self.last_obs: dict[str, Any] = {}
        self.last_info: dict[str, Any] = {}
        self.terminated = False
        self.truncated = False

        self.reset_episode(seed=int(seed), max_episode_steps=int(max_episode_steps))

    @staticmethod
    def resolve_cache_key(
        *,
        suite: str,
        task: int,
        seed: int,
        libero_type: str | None = None,
        record_artifacts: bool = False,
    ) -> tuple[str, int, str, str, bool]:
        from robots.libero.suites import resolve_libero_type

        variant = resolve_libero_type(suite, libero_type)
        os.environ["LIBERO_TYPE"] = variant
        bddl_path, _, _, _ = _resolve_libero_task(suite, int(task), variant, int(seed))
        return (suite, int(task), variant, bddl_path, bool(record_artifacts))

    def _build_obs_dict(self, raw_obs: dict[str, Any]) -> dict[str, Any]:
        states = np.concatenate(
            [
                np.asarray(raw_obs["robot0_eef_pos"], dtype=np.float64),
                _quat2axisangle(raw_obs["robot0_eef_quat"]),
                np.asarray(raw_obs["robot0_gripper_qpos"], dtype=np.float64),
            ]
        )
        obs: dict[str, Any] = {
            "states": states,
            "task_descriptions": self._language,
            "control_state": self._wrapped.rpent_control_state,
        }
        if self._record_artifacts:
            rgb, _ = self.render_camera_metric("agentview", height=256, width=256)
            obs["main_images"] = rgb
        return obs

    def reset_episode(self, *, seed: int, max_episode_steps: int = 10000) -> None:
        """Reset or warm-reuse this env for a new episode on the same task."""
        self._elapsed_steps = 0
        self._max_episode_steps = int(max_episode_steps)
        self._raw.env.horizon = int(max_episode_steps)
        self._raw.seed(int(seed))
        self._wrapped.reset()
        if self._variant != "plus":
            self._trial_id = int(seed) % len(self._init_states)
            self._wrapped.set_init_state(self._init_states[self._trial_id])
        else:
            self._trial_id = int(seed)
        dummy_action = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float64)
        raw_obs: dict[str, Any] = {}
        for _ in range(15):
            raw_obs, _rew, _done, _info = self._wrapped.step(dummy_action)
        self.last_obs = self._build_obs_dict(raw_obs)
        self.last_info = {
            "task_id": self._task_id,
            "init_state_id": self._trial_id,
        }
        self.terminated = False
        self.truncated = False

    def step(self, action: np.ndarray) -> None:
        self._elapsed_steps += 1
        raw_obs, _rew, done, info = self._wrapped.step(
            np.asarray(action, dtype=np.float64)
        )
        self.last_obs = self._build_obs_dict(raw_obs)
        self.last_info = dict(info) if isinstance(info, dict) else {}
        self.terminated = bool(done)
        self.truncated = self._elapsed_steps >= self._max_episode_steps

    def _ensure_renderer(self, height: int, width: int) -> tuple[Any, Any]:
        import mujoco

        size = (int(height), int(width))
        if self._renderer is None or self._renderer_size != size:
            if self._renderer is not None:
                self._renderer.close()
                self._renderer = None
            model = self._raw.env.sim.model._model
            model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), size[1])
            model.vis.global_.offheight = max(int(model.vis.global_.offheight), size[0])
            self._renderer = mujoco.Renderer(model, height=size[0], width=size[1])
            self._renderer_size = size
            vopt = mujoco.MjvOption()
            # Match robosuite OffScreenRenderEnv visual geom filtering (hide collision
            # group 0) and hide transparent sites (group 0..5) so wrist depth is exact.
            vopt.geomgroup[:] = [0, 1, 1, 0, 0, 0]
            vopt.sitegroup[:] = [0, 0, 0, 0, 0, 0]
            self._vopt = vopt
        return self._renderer, self._vopt

    def render_camera_metric(
        self,
        camera_name: str,
        height: int = IMAGE_SIZE,
        width: int = IMAGE_SIZE,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Render top-down RGB (uint8) and metric depth (float32 metres) with 1 EGL context."""
        renderer, vopt = self._ensure_renderer(height, width)
        data = self._raw.env.sim.data._data
        renderer.disable_depth_rendering()
        renderer.update_scene(data, camera=camera_name, scene_option=vopt)
        rgb = np.asarray(renderer.render(), dtype=np.uint8).copy()
        renderer.enable_depth_rendering()
        renderer.update_scene(data, camera=camera_name, scene_option=vopt)
        depth_m = np.asarray(renderer.render(), dtype=np.float32).copy()
        renderer.disable_depth_rendering()
        return rgb, depth_m

    def render_camera(
        self,
        camera_name: str,
        height: int = IMAGE_SIZE,
        width: int = IMAGE_SIZE,
        depth: bool = False,
    ) -> Any:
        """Legacy sim.render-compatible interface (OpenGL bottom-up, NDC depth in [0,1])."""
        renderer, vopt = self._ensure_renderer(height, width)
        sim = self._raw.env.sim
        data = sim.data._data
        renderer.disable_depth_rendering()
        renderer.update_scene(data, camera=camera_name, scene_option=vopt)
        rgb_gl = np.asarray(renderer.render(), dtype=np.uint8)[::-1].copy()
        if not depth:
            return rgb_gl
        renderer.enable_depth_rendering()
        renderer.update_scene(data, camera=camera_name, scene_option=vopt)
        depth_m = np.asarray(renderer.render(), dtype=np.float64)
        renderer.disable_depth_rendering()
        extent = float(sim.model.stat.extent)
        near = float(sim.model.vis.map.znear) * extent
        far = float(sim.model.vis.map.zfar) * extent
        denom = 1.0 - near / far
        ndc = np.where(
            np.isfinite(depth_m) & (depth_m > near),
            np.clip((1.0 - near / np.maximum(depth_m, near)) / denom, 0.0, 1.0),
            1.0,
        )
        return rgb_gl, ndc[::-1].astype(np.float32).copy()

    def get_camera_meta(
        self, camera_name: str, height: int = IMAGE_SIZE, width: int = IMAGE_SIZE
    ) -> dict[str, Any] | None:
        from robosuite.utils import camera_utils

        sim = self._raw.env.sim
        h, w = int(height), int(width)
        K = camera_utils.get_camera_intrinsic_matrix(sim, camera_name, h, w)
        E = camera_utils.get_camera_extrinsic_matrix(sim, camera_name)
        extent = float(sim.model.stat.extent)
        near = float(sim.model.vis.map.znear) * extent
        far = float(sim.model.vis.map.zfar) * extent
        return {
            "camera_name": camera_name,
            "height": h,
            "width": w,
            "intrinsic_K": K.tolist(),
            "extrinsic_cam2world": E.tolist(),
            "depth_near": near,
            "depth_far": far,
        }

    def get_task_language(self) -> str:
        return self._language

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._renderer is not None:
            try:
                self._renderer.close()
            finally:
                self._renderer = None
                self._renderer_size = None
                self._vopt = None
        if self._raw is not None:
            try:
                self._raw.close()
            finally:
                self._raw = None
                self._wrapped = None


class LiberoRLPrimitives(RecordedPerception):
    """Servo one LIBERO Franka Panda arm and query recorded RGB-D views."""

    cameras = tuple(SIM_CAMERAS)

    def __init__(
        self,
        *,
        env: Any,
        sam3_client: Any = None,
        state: Any = None,
        check_cancelled,
        config: ControlConfig = ControlConfig(),
        max_episode_steps: int = 10000,
        record_artifacts: bool = False,
    ) -> None:
        self._init_perception(
            env=env,
            sam3_client=sam3_client,
            state=state,
            check_cancelled=check_cancelled,
            max_episode_steps=max_episode_steps,
            record_artifacts=record_artifacts,
            segment_min_score=config.segment_min_score,
        )
        self._config = config
        control = env.last_obs["control_state"]
        self.coordinates = Coordinates.from_control(control)
        self.tool_rotation = grasp_axes(
            control["jaw_slide_axes_site"][0], control["wrist_to_site_in_site"]
        )
        self._save_artifact("coordinates.json", self.coordinates.metadata(), None)
        self._open_gap = self._finger_gap()
        if self.record_artifacts and "main_images" in env.last_obs:
            self.frames = [np.asarray(env.last_obs["main_images"])]

    @property
    def ended(self) -> bool:
        return self.env.terminated or self.env.truncated

    def native_success(self) -> bool:
        return bool(self.env.terminated)

    def _ended_reason(self) -> str:
        return "terminated" if self.env.terminated else "truncated"

    def _finger_gap(self) -> float:
        states = np.asarray(self.env.last_obs["states"], dtype=np.float64)
        return float(abs(states[6]) + abs(states[7]))

    def _measure_native(self) -> Measurement:
        control = self.env.last_obs["control_state"]
        return Measurement(
            xyz=np.asarray(control["xyz"], dtype=np.float64),
            rotation=np.asarray(control["rotation"], dtype=np.float64),
            opening=min(1.0, self._finger_gap() / self._open_gap),
        )

    def measure(self) -> Measurement:
        native = self._measure_native()
        return Measurement(
            self.coordinates.points(native.xyz),
            self.coordinates.orientation(native.rotation @ self.tool_rotation),
            native.opening,
        )

    def robot_state(self) -> dict[str, Any]:
        return {
            **self.measure().state(),
            "finger_gap_m": round(self._finger_gap(), 5),
        }

    def capture_depth(
        self, camera: str
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        sim_camera = SIM_CAMERAS[camera]
        meta = self.env.get_camera_meta(sim_camera, IMAGE_SIZE, IMAGE_SIZE)
        if meta is None:
            raise RuntimeError(f"{sim_camera} camera metadata is unavailable")
        if hasattr(self.env, "render_camera_metric"):
            rgb, metric = self.env.render_camera_metric(
                sim_camera, IMAGE_SIZE, IMAGE_SIZE
            )
            metric = np.asarray(metric, dtype=np.float32)
        else:
            rgb_gl, depth = self.env.render_camera(
                sim_camera, IMAGE_SIZE, IMAGE_SIZE, depth=True
            )
            rgb = np.asarray(rgb_gl)[::-1]
            metric = np.asarray(
                geometry.metric_depth(depth, meta)[::-1], dtype=np.float32
            )
        valid = (
            np.isfinite(metric)
            & (metric > meta["depth_near"] * (1 + 1e-4))
            & (metric < meta["depth_far"] * (1 - 1e-5))
        )
        depth_clean = np.where(valid, metric, np.nan).astype(np.float32, copy=False)
        calibration = {
            **meta,
            "coordinates": self.coordinates.metadata(),
            "tool_rotation_to_native": self.tool_rotation.tolist(),
        }
        return rgb, depth_clean, calibration

    def capture(self, camera: str) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        rgb, depth_clean, calibration = self.capture_depth(camera)
        world = geometry.world_from_depth(depth_clean, calibration)
        world[~np.isfinite(depth_clean)] = np.nan
        return rgb, world, calibration

    def _step(self, action: np.ndarray) -> None:
        self._check_cancelled()
        self.env.step(action)
        self.env_steps += 1
        if self.record_artifacts and "main_images" in self.env.last_obs:
            self.frames.append(np.asarray(self.env.last_obs["main_images"]))

    def _pose_action(
        self, current: Measurement, xyz: np.ndarray, rotation: np.ndarray
    ) -> tuple[np.ndarray, float, float]:
        position_error = xyz - current.xyz
        rotation_error = Rotation.from_matrix(rotation @ current.rotation.T).as_rotvec()
        action = np.zeros(7)
        control = self.env.last_obs["control_state"]
        frame = np.asarray(control["control_to_world_rotation"], dtype=np.float64)
        delta = np.concatenate(
            [
                frame.T @ _clip_norm(position_error, self._config.position_step_m),
                frame.T @ _clip_norm(rotation_error, self._config.rotation_step_rad),
            ]
        )
        low, high = np.asarray(control["output_min"]), np.asarray(control["output_max"])
        input_low, input_high = (
            np.asarray(control["input_min"]),
            np.asarray(control["input_max"]),
        )
        if np.any(high <= low):
            raise ValueError("native OSC controller has invalid output bounds")
        action[:6] = (delta - (high + low) / 2) * (input_high - input_low) / (
            high - low
        ) + (input_high + input_low) / 2
        if np.any(action[:6] < input_low - 1e-8) or np.any(
            action[:6] > input_high + 1e-8
        ):
            raise ValueError("servo step exceeds the native controller bounds")
        return (
            action,
            float(np.linalg.norm(position_error)),
            float(np.linalg.norm(rotation_error)),
        )

    @tool(
        json_schema_extra={
            "additionalProperties": False,
            "anyOf": [
                {"required": ["xyz"], "properties": {"xyz": {"type": "array"}}},
                {
                    "required": ["orientation_rpy"],
                    "properties": {"orientation_rpy": {"type": "array"}},
                },
            ],
        }
    )
    def move_to(
        self,
        xyz: Annotated[list[float], Field(min_length=3, max_length=3)] | None = None,
        orientation_rpy: Annotated[list[float], Field(min_length=3, max_length=3)]
        | None = None,
    ) -> ToolResult:
        """Servo the grip_site toward an absolute world pose, without collision avoidance. Supply xyz, orientation_rpy, or both; an omitted part keeps its measured value at the start of this action. The gripper keeps its previous opening target. Returns reached only within 4mm and 0.02rad; partial means the target was not reached and reports a reason. Use the returned measured pose, never assume the command succeeded. Example: {"xyz":[0.1,0,0.3],"orientation_rpy":[3.14159265,0,0]}.

        Args:
            xyz: Absolute grip-site position [x,y,z] in world metres; three finite numbers.
            orientation_rpy: Absolute grip-site [roll,pitch,yaw] in radians, fixed world-axis XYZ: R=Rz(yaw)@Ry(pitch)@Rx(roll). [pi,0,yaw] points the approach axis down. Omit to keep the complete measured rotation.
        """
        if self.ended:
            return ToolResult(data={"error": "episode_ended"})
        if xyz is None and orientation_rpy is None:
            return ToolResult(data={"error": "Supply xyz, orientation_rpy, or both."})
        start = self.measure()
        target = self.coordinates.world_position(
            start.xyz if xyz is None else np.asarray(xyz, dtype=np.float64)
        )
        goal = (
            self.coordinates.world_orientation(start.rotation)
            if orientation_rpy is None
            else self.coordinates.world_orientation(
                Rotation.from_euler("xyz", orientation_rpy).as_matrix()
            )
        ) @ self.tool_rotation.T
        config = self._config
        errors: list[tuple[float, float]] = []
        reason = None
        previous = self._measure_native()
        for steps in itertools.count():
            current = self._measure_native()
            action, distance, angle = self._pose_action(current, target, goal)
            errors.append((distance, angle))
            settled = (
                np.linalg.norm(current.xyz - previous.xyz) < config.settle_speed_m
                and Rotation.from_matrix(
                    current.rotation @ previous.rotation.T
                ).magnitude()
                < config.settle_speed_rad
            )
            previous = current
            within = (
                distance < config.position_tolerance_m
                and angle < config.rotation_tolerance_rad
            )
            stalled = _stalled(errors, config)
            if within and (settled or stalled or steps >= config.max_motion_steps):
                break
            if self.ended:
                reason = self._ended_reason()
            elif steps >= config.max_motion_steps:
                reason = "max_steps"
            elif stalled:
                reason = "stalled"
            if reason is not None:
                break
            self._step(action)
        return ToolResult(
            data={
                "status": "reached" if reason is None else "partial",
                **({} if reason is None else {"reason": reason}),
                "env_steps": steps,
                "position_error_m": round(distance, 4),
                "rotation_error_rad": round(angle, 3),
            }
        )

    @tool
    def set_gripper(
        self, opening: Annotated[float, Field(ge=0.0, le=1.0)]
    ) -> ToolResult:
        """Drive the gripper to a normalized opening while holding the end-effector pose. Closing on an object stops early and reports the measured opening; contact does not imply a stable grasp. The target stays in effect during later moves. Returns reached/partial/error, measured pose/opening, residual opening error and environment steps. Example: {"opening":1}.

        Args:
            opening: Target opening from 0 (closed) to 1 (fully open).
        """
        if self.ended:
            return ToolResult(data={"error": "episode_ended"})
        config = self._config
        hold = self._measure_native()
        hold_xyz = hold.xyz.copy()
        previous, still, reason = hold.opening, 0, None
        for steps in itertools.count():
            current = self._measure_native()
            error = opening - current.opening
            still = (
                still + 1
                if abs(current.opening - previous) < config.settle_opening
                else 0
            )
            previous = current.opening
            settled = still >= config.settle_steps
            within = abs(error) <= config.opening_tolerance
            if within and settled:
                break
            if self.ended:
                reason = self._ended_reason()
            elif steps >= config.max_gripper_steps:
                reason = "max_steps"
            elif settled and error < 0:
                reason = "blocked"
            if reason is not None:
                break
            action, _, _ = self._pose_action(current, hold_xyz, hold.rotation)
            action[6] = 0.0 if within else float(-np.sign(error))
            self._step(action)
        return ToolResult(
            data={
                "status": "reached" if reason is None else "partial",
                **({} if reason is None else {"reason": reason}),
                "env_steps": steps,
                "opening_error": round(error, 3),
            }
        )
