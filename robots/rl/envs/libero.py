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

import hashlib
import importlib
import importlib.util
import os
import pickle
import re
import tempfile
import zipfile
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from robots.rl import geometry
from robots.rl.envs.servo import (
    CartesianServoMixin,
    ControlConfig,
    Measurement,
    _clip_norm,
)
from robots.rl.geometry import Coordinates, grasp_axes
from robots.rl.perception import RecordedPerception
from rpent.tools import ToolResult

SIM_CAMERAS: dict[str, str] = {"agentview": "agentview", "wrist": "robot0_eye_in_hand"}
IMAGE_SIZE = 1024
FAST_IMAGE_SIZE = 512
_LIBERO_SETTLE_STEPS = 15
_TEXTURE_PATH_RE = re.compile(r'file="([^"]+\.(?:png|jpg|jpeg))"', re.IGNORECASE)
_BDDL_LANGUAGE_RE = re.compile(r"\(:language\s+([^\n\r)]+)\)")


def _resolve_render_quality(render_quality: str | None) -> str:
    value = (
        (render_quality or os.environ.get("RPENT_RENDER_QUALITY") or "fast")
        .strip()
        .lower()
    )
    if value not in ("high", "fast"):
        raise ValueError(
            f"Invalid LIBERO render_quality={value!r}; expected 'high' or 'fast'"
        )
    return value


def _grab_language_from_filename(filename: str) -> str:
    """Mirror LIBERO's benchmark task language extraction without importing torch."""
    if filename[0].isupper():
        if "SCENE10" in filename:
            language = " ".join(filename[filename.find("SCENE") + 8 :].split("_"))
        else:
            language = " ".join(filename[filename.find("SCENE") + 7 :].split("_"))
    else:
        language = " ".join(filename.split("_"))
    end = language.find(".bddl")
    return language[:end] if end >= 0 else language


@lru_cache(maxsize=8)
def _load_variant_task_map(variant: str) -> tuple[dict[str, list[str]], Any]:
    """Load ``libero_task_map`` and ``get_libero_path`` without triggering benchmark's torch import."""
    if variant == "pro":
        import liberopro.liberopro as pkg
        from liberopro.liberopro import get_libero_path
    elif variant == "plus":
        import liberoplus.liberoplus as pkg
        from liberoplus.liberoplus import get_libero_path
    else:
        import libero.libero as pkg
        from libero.libero import get_libero_path

    pkg_dir = Path(pkg.__file__).resolve().parent
    map_path = pkg_dir / "benchmark" / "libero_suite_task_map.py"
    spec = importlib.util.spec_from_file_location(
        f"_rpent_libero_task_map_{variant}", map_path
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load LIBERO ({variant}) task map from {map_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return dict(module.libero_task_map), get_libero_path


@lru_cache(maxsize=8)
def _load_standard_task_map() -> dict[str, list[str]]:
    """Backwards-compatible helper returning standard LIBERO task map."""
    task_map, _ = _load_variant_task_map("standard")
    return task_map


_TORCH_STORAGE_DTYPES: dict[str, Any] = {
    "DoubleStorage": np.float64,
    "FloatStorage": np.float32,
    "HalfStorage": np.float16,
    "LongStorage": np.int64,
    "IntStorage": np.int32,
    "ShortStorage": np.int16,
    "CharStorage": np.int8,
    "ByteStorage": np.uint8,
    "BoolStorage": np.bool_,
}


def _rebuild_numpy_from_storage(
    storage: np.ndarray,
    storage_offset: int,
    size: tuple[int, ...],
    stride: tuple[int, ...],
    *_ignored: Any,
) -> np.ndarray:
    shape = tuple(int(s) for s in size)
    if not shape:
        return np.asarray(storage[int(storage_offset)])
    if 0 in shape:
        return np.empty(shape, dtype=storage.dtype)
    itemsize = int(storage.dtype.itemsize)
    byte_strides = tuple(int(st) * itemsize for st in stride)
    view = np.lib.stride_tricks.as_strided(
        storage[int(storage_offset) :], shape=shape, strides=byte_strides
    )
    return np.array(view, copy=True)


class _NumpyStorageUnpickler(pickle.Unpickler):
    """Zero-``torch`` unpickler for PyTorch zip ``.pruned_init`` / ``.init`` archives."""

    def __init__(self, fp: Any, zf: zipfile.ZipFile, prefix: str) -> None:
        super().__init__(fp)
        self._zf = zf
        self._prefix = prefix
        self._storages: dict[str, np.ndarray] = {}

    def find_class(self, module: str, name: str) -> Any:
        if module.startswith("torch") and name in _TORCH_STORAGE_DTYPES:
            return _TORCH_STORAGE_DTYPES[name]
        if (module, name) in {
            ("torch._utils", "_rebuild_tensor_v2"),
            ("torch._utils", "_rebuild_tensor"),
        }:
            return _rebuild_numpy_from_storage
        if (module, name) == ("collections", "OrderedDict"):
            import collections

            return collections.OrderedDict
        return super().find_class(module, name)

    def persistent_load(self, saved_id: Any) -> Any:
        if (
            isinstance(saved_id, tuple)
            and len(saved_id) >= 5
            and saved_id[0] == "storage"
        ):
            _, dtype, key, _loc, numel = saved_id[:5]
            key_s = str(key)
            if key_s not in self._storages:
                member = f"{self._prefix}data/{key_s}"
                raw = self._zf.read(member)
                np_dtype = np.dtype(dtype)
                self._storages[key_s] = np.frombuffer(
                    raw, dtype=np_dtype, count=int(numel)
                ).copy()
            return self._storages[key_s]
        raise pickle.UnpicklingError(f"Unsupported persistent_id: {saved_id!r}")


@lru_cache(maxsize=256)
def _load_init_states_file(init_states_path: str) -> np.ndarray:
    """Load a LIBERO ``.pruned_init`` / ``.init`` archive using stdlib zipfile+pickle (zero torch)."""
    import io

    path = Path(init_states_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"LIBERO init states file not found: {init_states_path}"
        )
    try:
        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path, "r") as zf:
                pkl_name = next(
                    (name for name in zf.namelist() if name.endswith("data.pkl")),
                    None,
                )
                if pkl_name is not None:
                    prefix = pkl_name[: -len("data.pkl")]
                    raw_pkl = zf.read(pkl_name)
                    data = _NumpyStorageUnpickler(
                        io.BytesIO(raw_pkl), zf, prefix
                    ).load()
                    return np.asarray(data, dtype=np.float64)
        else:
            with path.open("rb") as fp:
                data = pickle.load(fp)
            return np.asarray(data, dtype=np.float64)
    except Exception:
        pass
    import torch

    data = torch.load(init_states_path, weights_only=False)
    return np.asarray(data, dtype=np.float64)


def _extract_bddl_language(bddl_path: str, default_language: str) -> str:
    """Read ``(:language ...)`` directly from a BDDL file (crucial for LIBERO-PRO ``_task``/``_lan``)."""
    try:
        text = Path(bddl_path).read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return default_language
    match = _BDDL_LANGUAGE_RE.search(text)
    if match is None:
        return default_language
    extracted = " ".join(match.group(1).strip().split())
    return extracted if extracted else default_language


def _resolve_task_descriptor(
    suite: str, task_id: int, variant: str
) -> tuple[str, np.ndarray, str]:
    """Return ``(bddl_file_path, init_states_array, language)`` with zero ``torch`` / zero ``rlinf``."""
    resolved_variant = (variant or "standard").strip().lower()
    if resolved_variant in ("standard", "pro", "plus"):
        task_map, get_libero_path = _load_variant_task_map(resolved_variant)
        if suite not in task_map and resolved_variant == "standard":
            # Auto-fallback to pro if a pro suite name was requested with standard variant
            try:
                pro_map, pro_get_path = _load_variant_task_map("pro")
            except ImportError:
                pro_map = {}
            if suite in pro_map:
                task_map, get_libero_path = pro_map, pro_get_path
                resolved_variant = "pro"
        if suite not in task_map:
            raise ValueError(
                f"Unknown LIBERO ({resolved_variant}) suite {suite!r}; available: {sorted(task_map)}"
            )
        names = task_map[suite]
        if not 0 <= task_id < len(names):
            raise ValueError(
                f"task_id must be in [0, {len(names)}) for suite {suite!r}; got {task_id}"
            )
        task_name = names[task_id]
        bddl_path = os.path.join(
            get_libero_path("bddl_files"), suite, f"{task_name}.bddl"
        )
        init_root = get_libero_path("init_states")
        init_path = os.path.join(init_root, suite, f"{task_name}.pruned_init")
        if not os.path.isfile(init_path):
            alt_init = os.path.join(init_root, suite, f"{task_name}.init")
            if os.path.isfile(alt_init):
                init_path = alt_init
        init_states = _load_init_states_file(init_path)
        language = _grab_language_from_filename(f"{task_name}.bddl")
        if resolved_variant in ("pro", "plus"):
            language = _extract_bddl_language(bddl_path, language)
        return bddl_path, init_states, language

    raise ValueError(
        f"Unsupported LIBERO variant {variant!r}; expected 'standard', 'pro', or 'plus'"
    )


def _downscale_texture_file(src_path: str, max_dim: int = 512) -> str:
    """Return a node-local cached ``<= max_dim`` copy of an oversized PNG/JPEG texture."""
    src = Path(src_path)
    if not src.is_file():
        return src_path
    try:
        from PIL import Image

        with Image.open(src) as img:
            w, h = img.size
            if max(w, h) <= max_dim:
                return src_path
            stat = src.stat()
            cache_dir = Path(tempfile.gettempdir()) / f"rpent_libero_tex{max_dim}"
            cache_dir.mkdir(parents=True, exist_ok=True)
            key = hashlib.sha256(
                f"{src.resolve()}:{stat.st_size}:{stat.st_mtime_ns}:{max_dim}".encode()
            ).hexdigest()[:16]
            ext = src.suffix.lower() or ".png"
            dst = cache_dir / f"{key}{ext}"
            if dst.is_file():
                return str(dst)
            scale = max_dim / float(max(w, h))
            resized = img.resize(
                (max(1, round(w * scale)), max(1, round(h * scale))),
                Image.Resampling.LANCZOS,
            )
            tmp = cache_dir / f".{key}.{os.getpid()}.tmp{ext}"
            try:
                resized.save(tmp)
                os.replace(tmp, dst)
            finally:
                if tmp.exists():
                    try:
                        tmp.unlink()
                    except OSError:
                        pass
            return str(dst)
    except Exception:
        return src_path


def _rewrite_xml_textures(xml_str: str, max_dim: int = 512) -> str:
    """Rewrite oversized texture paths in MuJoCo XML to node-local downscaled copies."""

    def _replace(match: re.Match[str]) -> str:
        raw_path = match.group(1)
        new_path = _downscale_texture_file(raw_path, max_dim=max_dim)
        return f'file="{new_path}"'

    return _TEXTURE_PATH_RE.sub(_replace, xml_str)


@contextmanager
def _patch_mujoco_texture_downscale(enabled: bool, max_dim: int = 512):
    """Temporarily downscale oversized textures during MuJoCo XML compilation."""
    if not enabled:
        yield
        return
    import mujoco

    orig_from_xml_string = mujoco.MjModel.from_xml_string

    def _wrapped_from_xml_string(xml, assets=None):
        if isinstance(xml, str) and "texture" in xml:
            xml = _rewrite_xml_textures(xml, max_dim=max_dim)
        if assets is None:
            return orig_from_xml_string(xml)
        return orig_from_xml_string(xml, assets)

    mujoco.MjModel.from_xml_string = staticmethod(_wrapped_from_xml_string)
    try:
        yield
    finally:
        mujoco.MjModel.from_xml_string = orig_from_xml_string


def _build_control_env_cls(variant: str):
    """Import ``ControlEnv`` for the requested LIBERO variant without importing torch."""
    if variant in ("pro", "plus"):
        pkg_name = f"libero{variant}"
        core_name = f"{pkg_name}.{pkg_name}"
        real_wrapper = importlib.import_module(f"{core_name}.envs.env_wrapper")
        return real_wrapper.ControlEnv
    from libero.libero.envs.env_wrapper import ControlEnv

    return ControlEnv


class LocalLiberoEnv:
    """Direct in-process LIBERO host with zero SubprocVectorEnv or PyTorch overhead.

    Uses ``ControlEnv(has_offscreen_renderer=False)`` plus a single lean
    ``mujoco.Renderer`` with ``sitegroup=0`` (preventing invisible robosuite grip
    sites from corrupting wrist depth) and ``geomgroup=[0,1,1,0,0,0]``.
    """

    uses_mujoco_renderer: bool = True

    def __init__(
        self,
        *,
        suite: str,
        task: int,
        seed: int,
        libero_type: str | None = None,
        max_episode_steps: int = 10000,
        record_artifacts: bool = False,
        render_quality: str | None = None,
    ) -> None:
        from components.sim.libero.control import ControlObservation
        from components.sim.libero.suites import resolve_libero_type

        os.environ.setdefault("MUJOCO_GL", "egl")
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
        os.environ.setdefault("ROBOT_PLATFORM", "LIBERO")

        self._suite = str(suite)
        self._task = int(task)
        self._variant = resolve_libero_type(self._suite, libero_type)
        self._render_quality = _resolve_render_quality(render_quality)
        self.image_size = (
            FAST_IMAGE_SIZE if self._render_quality == "fast" else IMAGE_SIZE
        )
        self._record_artifacts = bool(record_artifacts)
        self._max_episode_steps = int(max_episode_steps)
        if self._max_episode_steps < 1:
            raise ValueError("max_episode_steps must be positive")

        bddl_path, init_states, language = _resolve_task_descriptor(
            self._suite, self._task, self._variant
        )
        if len(init_states) == 0:
            raise ValueError(
                f"Suite {self._suite!r}, task {self._task} has no initial states"
            )
        self._init_states = init_states
        self._task_language = language

        control_env_cls = _build_control_env_cls(self._variant)
        env_kwargs: dict[str, Any] = {
            "bddl_file_name": bddl_path,
            "has_renderer": False,
            "has_offscreen_renderer": False,
            "use_camera_obs": False,
            "camera_depths": False,
            "camera_heights": self.image_size,
            "camera_widths": self.image_size,
            "ignore_done": True,
            "hard_reset": False,
            "horizon": self._max_episode_steps,
        }
        robot_base = os.environ.get("LIBERO_ROBOT_BASE")
        if robot_base:
            env_kwargs["robots"] = [robot_base]

        with _patch_mujoco_texture_downscale(
            self._render_quality == "fast", max_dim=512
        ):
            raw_env = control_env_cls(**env_kwargs)
        self._wrapped = ControlObservation(raw_env)
        self._renderer = None
        self._renderer_size: tuple[int, int] | None = None
        self._vopt = None
        self._rgb_buf: np.ndarray | None = None
        self._depth_buf: np.ndarray | None = None
        self._step_count = 0
        self.last_obs: dict[str, Any] = {}
        self.last_info: dict[str, Any] = {}
        self.terminated = False
        self.truncated = False

        try:
            self.reset_episode(
                seed=int(seed),
                max_episode_steps=self._max_episode_steps,
                record_artifacts=record_artifacts,
            )
        except BaseException:
            self.close()
            raise

    @property
    def _native_env(self):
        native = self._wrapped.env
        while hasattr(native, "env"):
            native = native.env
        return native

    @property
    def _sim(self):
        return self._native_env.sim

    def _build_obs(self, raw_obs: dict[str, Any]) -> dict[str, Any]:
        eef_pos = np.asarray(raw_obs["robot0_eef_pos"], dtype=np.float64)
        eef_quat = np.asarray(raw_obs["robot0_eef_quat"], dtype=np.float64)
        eef_rotvec = Rotation.from_quat(eef_quat).as_rotvec()
        gripper_qpos = np.asarray(raw_obs["robot0_gripper_qpos"], dtype=np.float64)
        states = np.concatenate([eef_pos, eef_rotvec, gripper_qpos])
        return {
            "states": states,
            "control_state": self._wrapped.rpent_control_state,
        }

    def reset_episode(
        self,
        *,
        seed: int,
        max_episode_steps: int = 10000,
        record_artifacts: bool = False,
    ) -> None:
        """Reset the cached LIBERO scene to a new initial state without rebuilding MuJoCo."""
        limit = int(max_episode_steps)
        if limit < 1:
            raise ValueError("max_episode_steps must be positive")
        self._max_episode_steps = limit
        self._record_artifacts = bool(record_artifacts)
        self._native_env.horizon = limit
        self._step_count = 0
        self.terminated = False
        self.truncated = False

        trial_id = int(seed) % len(self._init_states)
        self._wrapped.seed(int(seed))
        self._wrapped.reset()
        raw_obs = self._wrapped.set_init_state(self._init_states[trial_id])

        # Preserve LIBERO's standard 15-step settling period with open gripper.
        settle_action = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float64)
        for _ in range(_LIBERO_SETTLE_STEPS):
            raw_obs, _rew, _done, _info = self._wrapped.step(settle_action)

        self.last_obs = self._build_obs(raw_obs)
        self.last_info = {
            "task_id": self._task,
            "init_state_id": trial_id,
        }

    def _ensure_renderer(self, height: int, width: int):
        import mujoco

        target = (int(height), int(width))
        if self._renderer is not None and self._renderer_size == target:
            return self._renderer
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

        mj_model = self._sim.model._model
        mj_model.vis.global_.offwidth = max(
            int(mj_model.vis.global_.offwidth), target[1]
        )
        mj_model.vis.global_.offheight = max(
            int(mj_model.vis.global_.offheight), target[0]
        )
        if self._render_quality == "fast":
            mj_model.vis.quality.offsamples = 0
            mj_model.vis.quality.shadowsize = 512

        renderer = mujoco.Renderer(mj_model, height=target[0], width=target[1])
        vopt = mujoco.MjvOption()
        # Show visual geoms only (group 1 & 2); never collision geoms (group 0).
        vopt.geomgroup[:] = [0, 1, 1, 0, 0, 0]
        # CRITICAL: Hide robosuite sites (e.g. invisible alpha=0 grip_site cylinder)
        # so they never corrupt wrist camera depth buffers (~245mm artifact).
        vopt.sitegroup[:] = 0
        self._renderer = renderer
        self._renderer_size = target
        self._vopt = vopt
        self._rgb_buf = np.empty((target[0], target[1], 3), dtype=np.uint8)
        self._depth_buf = np.empty((target[0], target[1]), dtype=np.float32)
        return renderer

    def step(self, action: np.ndarray) -> None:
        raw_obs, _rew, _done, info = self._wrapped.step(
            np.asarray(action, dtype=np.float64)
        )
        self._step_count += 1
        term = bool(self._wrapped.check_success())
        trunc = (not term) and (self._step_count >= self._max_episode_steps)
        self.last_obs = self._build_obs(raw_obs)
        self.last_info = dict(info) if isinstance(info, dict) else {}
        self.terminated = term
        self.truncated = trunc

    def render_camera(
        self,
        camera_name: str,
        height: int | None = None,
        width: int | None = None,
        depth: bool = False,
    ) -> Any:
        import mujoco

        h = int(self.image_size if height is None else height)
        w = int(self.image_size if width is None else width)
        renderer = self._ensure_renderer(h, w)
        renderer.update_scene(
            self._sim.data._data, camera=camera_name, scene_option=self._vopt
        )
        if self._render_quality == "fast":
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
        rgb = renderer.render(out=self._rgb_buf).copy()
        if not depth:
            return rgb
        renderer.enable_depth_rendering()
        try:
            depth_m = renderer.render(out=self._depth_buf).copy()
        finally:
            renderer.disable_depth_rendering()
        return rgb, depth_m

    def get_camera_meta(
        self,
        camera_name: str,
        height: int | None = None,
        width: int | None = None,
    ) -> dict[str, Any] | None:
        from robosuite.utils import camera_utils

        h = int(self.image_size if height is None else height)
        w = int(self.image_size if width is None else width)
        sim = self._sim
        k_mat = camera_utils.get_camera_intrinsic_matrix(sim, camera_name, h, w)
        ext = camera_utils.get_camera_extrinsic_matrix(sim, camera_name)
        extent = float(sim.model.stat.extent)
        near = float(sim.model.vis.map.znear) * extent
        far = float(sim.model.vis.map.zfar) * extent
        return {
            "camera_name": camera_name,
            "height": h,
            "width": w,
            "intrinsic_K": np.asarray(k_mat, dtype=np.float64).tolist(),
            "extrinsic_cam2world": np.asarray(ext, dtype=np.float64).tolist(),
            "depth_near": near,
            "depth_far": far,
        }

    def get_task_language(self) -> str:
        return self._task_language

    def close(self) -> None:
        if self._renderer is not None:
            try:
                self._renderer.close()
            finally:
                self._renderer = None
                self._renderer_size = None
        if getattr(self, "_wrapped", None) is not None:
            try:
                self._wrapped.close()
            finally:
                self._wrapped = None


class LiberoRLPrimitives(CartesianServoMixin, RecordedPerception):
    """Servo one LIBERO Franka Panda arm and query recorded RGB-D views."""

    cameras = tuple(SIM_CAMERAS)
    defer_unrecorded_capture = True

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
        self._open_gap = max(self._finger_gap(), 1e-6)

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

    def jaw_mm(self) -> float:
        return round(max(0.0, self._finger_gap()) * 1000.0, 1)

    def terminal_flags(self, state: dict[str, Any]) -> dict[str, bool]:
        del state
        return {
            "terminated": bool(self.env.terminated),
            "truncated": bool(self.env.truncated),
        }

    def model_robot_state(self) -> dict[str, Any]:
        return {**self.measure().state(), "env_steps": self.env_steps}

    def robot_state(self) -> dict[str, Any]:
        return {
            **self.measure().state(),
            "finger_gap_m": round(self._finger_gap(), 5),
            "env_steps": self.env_steps,
        }

    def capture(self, camera: str) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        sim_camera = SIM_CAMERAS[camera]
        size = int(getattr(self.env, "image_size", IMAGE_SIZE))
        rgb, depth = self.env.render_camera(sim_camera, size, size, depth=True)
        meta = self.env.get_camera_meta(sim_camera, size, size)
        if meta is None:
            raise RuntimeError(f"{sim_camera} camera metadata is unavailable")
        if getattr(self.env, "uses_mujoco_renderer", False):
            # mujoco.Renderer already returns top-down RGB and metric depth in metres.
            rgb_out = np.asarray(rgb)
            metric = np.asarray(depth, dtype=np.float32)
            if metric.ndim == 3:
                metric = metric[..., 0]
        else:
            # Legacy robosuite/RLinf sim.render() returns bottom-up OpenGL RGB + NDC depth.
            rgb_out = np.asarray(rgb)[::-1]
            metric = geometry.metric_depth(depth, meta)[::-1].astype(np.float32)
        valid = (
            np.isfinite(metric)
            & (metric > meta["depth_near"] * (1 + 1e-4))
            & (metric < meta["depth_far"] * (1 - 1e-5))
        )
        depth_m = np.where(valid, metric, np.nan).astype(np.float32)
        calibration = {
            **meta,
            "coordinates": self.coordinates.metadata(),
            "tool_rotation_to_native": self.tool_rotation.tolist(),
        }
        return rgb_out, depth_m, calibration

    def _step(self, action: np.ndarray) -> None:
        self._check_cancelled()
        self.env.step(action)
        self.env_steps += 1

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

    def move_to(
        self,
        xyz: list[float] | None = None,
        orientation_rpy: list[float] | None = None,
    ) -> ToolResult:
        """Servo the grip_site toward an absolute world pose, without collision avoidance."""
        return self._run_move_to(xyz=xyz, orientation_rpy=orientation_rpy)

    def set_gripper(self, opening: float) -> ToolResult:
        """Drive the gripper to a normalized opening while holding the end-effector pose."""

        def _apply(
            action: np.ndarray, target_opening: float, error: float, within: bool
        ) -> None:
            # Keep full closing/opening effort at the endpoints (0.0 / 1.0) so thin
            # objects (< 6.4 mm) are firmly clamped instead of freezing at partial force.
            if target_opening <= 0.01:
                action[6] = 1.0
            elif target_opening >= 0.99:
                action[6] = -1.0
            else:
                action[6] = 0.0 if within else float(-np.sign(error))

        return self._run_set_gripper(opening, apply_gripper=_apply)
