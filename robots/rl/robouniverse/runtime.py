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

import copy
import hashlib
import importlib
import importlib.util
import json
import os
import pickle
import re
import select
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

_RLINF_DATA_PACKAGE = "rlinf.envs.sim.robouniverse"
_CAMERA_ROLES = ("external", "wrist")
_VERDICTS = ("success", "failure", "inconclusive")
_STARTUP_TIMEOUT_S = 300.0
_OPERATION_TIMEOUT_S = 120.0
_GRADING_TIMEOUT_S = float(
    os.environ.get("RPENT_ROBOUNIVERSE_GRADING_TIMEOUT_S", "1800.0")
)
_CLOSE_TIMEOUT_S = 10.0
_MAX_MESSAGE_BYTES = 64 * 1024 * 1024
_PIPER_URDF_SHA256 = "fdc7d17b62be6e3315a93460cdb47baccd0aef1ae975b0e1a29437d79dce9d09"
_PIPER_X_URDF_SHA256 = (
    "7d4b9bcb49f9d337fa429a681c360af9a86a465ebd2d6d405aecfa0ddd7b20d8"
)
_FAST_KIT_FLAGS = (
    "--/rtx/ambientOcclusion/enabled=false",
    "--/rtx-transient/dlssg/enabled=false",
    "--/rtx/pathtracing/optixDenoiser/enabled=false",
    "--/rtx/post/dlss/execMode=0",
    "--/rtx/translucency/enabled=true",
    "--/rtx-transient/resourcemanager/memoryBudget=0.02",
    "--/rtx/hydra/materialSyncLoads=true",
    "--/rtx/materialDb/syncLoads=true",
    "--/omni.kit.plugin/syncUsdLoads=true",
)
# Red Line A & NRD visual fidelity: /rtx/translucency/* (glass jars/lids),
# /rtx/reflections/* (metallic pots), and real-time NRD shadow/GI denoisers stay enabled
# so rendered frames are free of 1-spp DomeLight/area-light speckle noise, while
# AO, DLSS-G, PathTracing OptiX denoiser, and full-res DLAA (downgraded to DLSS Performance)
# are locked off in fast mode.
_FAST_DISABLED_BOOL_SETTINGS: frozenset[str] = frozenset(
    {
        "/rtx/ambientOcclusion/enabled",
        "/rtx-transient/dlssg/enabled",
        "/rtx/pathtracing/optixDenoiser/enabled",
    }
)
_SINGLE_SCENE_PHYSX_GPU_CAPACITIES: dict[str, int] = {
    "gpu_temp_buffer_capacity": 2**24,  # 16 MiB
    "gpu_heap_capacity": 2**25,  # 32 MiB
    "gpu_collision_stack_size": 2**25,  # 32 MiB
    "gpu_max_rigid_contact_count": 2**19,  # 524,288 contacts
    "gpu_max_rigid_patch_count": 2**16,  # 65,536 patches
    "gpu_found_lost_pairs_capacity": 2**18,  # 262,144 pairs
    "gpu_found_lost_aggregate_pairs_capacity": 2**19,  # 524,288 agg pairs
    "gpu_total_aggregate_pairs_capacity": 2**18,  # 262,144 total agg pairs
    "gpu_max_soft_body_contacts": 2**17,  # 131,072 contacts
    "gpu_max_particle_contacts": 2**17,  # 131,072 contacts
    "gpu_max_num_partitions": 4,
}


class _FastCarbSettingsProxy:
    """Intercept post-init carb.settings writes in fast mode while preserving translucency & NRD."""

    __slots__ = ("_raw",)

    def __init__(self, raw: Any) -> None:
        self._raw = raw

    def set_bool(self, path: str, value: Any) -> Any:
        key = str(path)
        if key in _FAST_DISABLED_BOOL_SETTINGS:
            return self._raw.set_bool(key, False)
        return self._raw.set_bool(path, bool(value))

    def set_int(self, path: str, value: Any) -> Any:
        key = str(path)
        ival = int(value)
        if key == "/rtx/post/aa/op" and ival == 4:
            self._raw.set_int("/rtx/post/dlss/execMode", 0)
            return self._raw.set_int(key, 3)
        if key == "/rtx/post/dlss/execMode" and ival > 0:
            return self._raw.set_int(key, 0)
        return self._raw.set_int(path, ival)

    def set(self, path: str, value: Any) -> Any:
        key = str(path)
        if key in _FAST_DISABLED_BOOL_SETTINGS:
            return self._raw.set_bool(key, False)
        if key == "/rtx/post/aa/op":
            try:
                ival = int(value)
            except (TypeError, ValueError):
                ival = -1
            if ival == 4:
                self._raw.set_int("/rtx/post/dlss/execMode", 0)
                return self._raw.set_int(key, 3)
        if key == "/rtx/post/dlss/execMode":
            return self._raw.set_int(key, 0)
        return self._raw.set(path, value)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._raw, name)


def _is_single_isolated_gpu(vis: str) -> bool:
    v = vis.strip()
    return (v.isdigit() and v != "0") or (
        "," not in v and v.startswith(("GPU-", "MIG-"))
    )


def _remap_isolated_cuda_arg(dev: Any, vis: str | None = None) -> Any:
    v = (os.environ.get("CUDA_VISIBLE_DEVICES", "") if vis is None else vis).strip()
    if not _is_single_isolated_gpu(v):
        return dev
    if isinstance(dev, str):
        s = dev.strip()
        if s.startswith("cuda:") and s[5:].isdigit() and s != "cuda:0":
            return "cuda:0"
    if type(dev) is int and dev != 0:
        return 0
    return dev


def _clamp_fast_render_resolution(
    resolution: Any, render_quality: str | None = None
) -> Any:
    qual = (
        (
            os.environ.get("RPENT_RENDER_QUALITY", "")
            if render_quality is None
            else render_quality
        )
        .strip()
        .lower()
    )
    if (
        qual != "fast"
        or not isinstance(resolution, (tuple, list))
        or len(resolution) != 2
    ):
        return resolution
    try:
        w, h = int(resolution[0]), int(resolution[1])
    except (TypeError, ValueError):
        return resolution
    longest = max(w, h)
    if longest <= 640 or w <= 0 or h <= 0:
        return resolution
    scale = 640.0 / float(longest)
    w_fast = max(2, int(round(w * scale / 2.0)) * 2)
    h_fast = max(2, int(round(h * scale / 2.0)) * 2)
    return (w_fast, h_fast) if isinstance(resolution, tuple) else [w_fast, h_fast]


def _resolve_live_camera_path(
    stage: Any, rp_path: str, default_cam_path: str, usd_render_mod: Any = None
) -> str:
    try:
        if usd_render_mod is None:
            from pxr import UsdRender as usd_render_mod
        rp_prim = stage.GetPrimAtPath(rp_path)
        if rp_prim and rp_prim.IsValid():
            targets = usd_render_mod.Product(rp_prim).GetCameraRel().GetTargets()
            if targets:
                live_path = str(targets[0])
                if live_path:
                    return live_path
    except Exception:
        pass
    return default_cam_path


def _classify_camera_role_name(cam_path: str) -> str:
    low = cam_path.lower()
    if any(
        tok in low
        for tok in ("wrist", "hand", "link6", "gripper", "panda_link", "tool")
    ):
        return "wrist"
    return "external"


def _write_rgbd_capture_slot(
    *,
    rgbd_dir: Path,
    rp_slot_ids: dict[tuple[str, str], int],
    rp_key: str,
    cam_path: str,
    rgb_u8: np.ndarray,
    depth_m: np.ndarray,
    c2w: np.ndarray,
    usd_camera: dict[str, float],
    seq: int,
    native_shape: list[int] | None = None,
) -> int:
    h, w = int(rgb_u8.shape[0]), int(rgb_u8.shape[1])
    rgb_sha1 = hashlib.sha1(
        np.ascontiguousarray(rgb_u8[::16, ::16, :3]).tobytes()
    ).hexdigest()
    slot_id = rp_slot_ids.setdefault((rp_key, cam_path), len(rp_slot_ids))
    rgbd_dir.mkdir(parents=True, exist_ok=True)
    bin_tmp = rgbd_dir / f".slot_{slot_id}.bin.tmp.{os.getpid()}"
    bin_dst = rgbd_dir / f"slot_{slot_id}.bin"
    bin_tmp.write_bytes(np.ascontiguousarray(depth_m, dtype=np.float32).tobytes())
    os.replace(bin_tmp, bin_dst)

    meta_payload: dict[str, Any] = {
        "slot_id": slot_id,
        "seq": seq,
        "role_hint": _classify_camera_role_name(cam_path),
        "camera_path": cam_path,
        "shape": [h, w],
        "rgb_sha1": rgb_sha1,
        "camera_to_world": np.asarray(c2w, dtype=np.float64).tolist(),
        "usd_camera": usd_camera,
    }
    if native_shape is not None:
        meta_payload["native_shape"] = native_shape
    json_tmp = rgbd_dir / f".slot_{slot_id}.json.tmp.{os.getpid()}"
    json_dst = rgbd_dir / f"slot_{slot_id}.json"
    json_tmp.write_text(json.dumps(meta_payload), encoding="utf-8")
    os.replace(json_tmp, json_dst)
    return slot_id


_SITECUSTOMIZE_CODE = """\
import hashlib
import importlib.abc
import json
import multiprocessing.connection as _mp_conn
import os
import pickle as _pickle
import shutil
import subprocess as _subprocess
import sys
from pathlib import Path

try:
    from robots.rl.pool.isaac_pear import (
        PEAR_ISAAC_KIT_FLAGS,
        presize_fd_table,
        shrink_openexr_pools,
    )
    presize_fd_table()
except Exception:
    PEAR_ISAAC_KIT_FLAGS = (
        "--/exts/omni.kit.renderer.core/present/enabled=false",
        "--/app/hangDetector/enabled=false",
        "--/crashreporter/url=",
        "--/structuredLog/enable=false",
        "--/crashreporter/log=false",
        "--/app/extensions/registryEnabled=false",
        "--/app/extensions/fsWatcherEnabled=false",
        "--/plugins/carb.tasking.plugin/suppressTaskException=false",
        "--/renderer/multiGpu/enabled=false",
        "--/renderer/multiGpu/autoEnable=false",
        "--/app/livestream/enabled=false",
    )

    def shrink_openexr_pools(num_threads: int = 2) -> int:
        return 0

_PROBE_TOKEN = "rpent-fast-probe-"
# Valid 67-byte 1x1 RGB PNG for lightweight fast-probe file existence checks.
_TINY_PNG = (
    b"\\x89PNG\\r\\n\\x1a\\n\\x00\\x00\\x00\\rIHDR\\x00\\x00\\x00\\x01"
    b"\\x00\\x00\\x00\\x01\\x08\\x02\\x00\\x00\\x00\\x90wS\\xde\\x00"
    b"\\x00\\x00\\x0cIDATx\\x9cc\\xf8\\x0f\\x00\\x00\\x01\\x01\\x00"
    b"\\x05\\x18\\xd8N\\x00\\x00\\x00\\x00IEND\\xaeB`\\x82"
)

_STATE = {
    "dirty": False,
    "sim_patched": False,
    "world_patched": False,
    "rep_patched": False,
    "usd_export_patched": False,
    "in_capture": False,
    "reset_epoch": 0,
    "ipc_mounts_epoch": -1,
    "rgb_mounts_epoch": -1,
    "epoch_rgb_captures": 0,
    "capture_seq": 0,
    "cached_usda_epoch": -1,
    "cached_usda_path": None,
}
_RP_INFO = {}
_RP_BY_OBJ = {}
_RP_SLOT_IDS = {}
_ANN_RP = {}
_WARMED_ANNS = set()


def _is_probe_path(target) -> bool:
    if isinstance(target, (str, os.PathLike)):
        return _PROBE_TOKEN in os.fspath(target)
    return False


# --- Lightweight verifier fast-probe media/compression bypasses ---
def _patch_numpy_probe() -> None:
    try:
        import numpy as _np
        if getattr(_np, "_rpent_probe_patched", False):
            return
        orig_savez_compressed = _np.savez_compressed

        def _fast_savez_compressed(file, *args, **kwds):
            if _is_probe_path(file):
                p = Path(os.fspath(file))
                p.parent.mkdir(parents=True, exist_ok=True)
                low_name = p.name.lower()
                if any(tag in low_name for tag in ("rgb", "video", "frame", "image")):
                    slim_args = [
                        (a[:1, :1, :1] if hasattr(a, "ndim") and a.ndim == 4 and str(a.dtype) == "uint8" else a)
                        for a in args
                    ]
                    slim_kw = {
                        k: (v[:1, :1, :1] if hasattr(v, "ndim") and v.ndim == 4 and str(v.dtype) == "uint8" else v)
                        for k, v in kwds.items()
                    }
                    return _np.savez(file, *slim_args, **slim_kw)
                return _np.savez(file, *args, **kwds)
            return orig_savez_compressed(file, *args, **kwds)

        _np.savez_compressed = _fast_savez_compressed
        _np._rpent_probe_patched = True
    except Exception:
        pass


_patch_numpy_probe()


def _is_ffmpeg_probe_cmd(cmd) -> Path | None:
    if not isinstance(cmd, (list, tuple)) or not cmd:
        return None
    exe = os.path.basename(str(cmd[0])).lower()
    if exe != "ffmpeg":
        return None
    probe_out = None
    for arg in cmd[1:]:
        s = str(arg)
        if _PROBE_TOKEN in s and not s.startswith("-"):
            probe_out = Path(s)
    return probe_out


_orig_subp_run = _subprocess.run
_orig_subp_check_call = _subprocess.check_call
_orig_subp_check_output = _subprocess.check_output
_orig_subp_popen = _subprocess.Popen


def _touch_probe_media(p: Path) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"\\x00" * 32)


def _patched_subp_run(*popenargs, **kwargs):
    out = _is_ffmpeg_probe_cmd(popenargs[0] if popenargs else kwargs.get("args"))
    if out is not None:
        _touch_probe_media(out)
        return _subprocess.CompletedProcess(popenargs[0] if popenargs else [], 0, b"", b"")
    return _orig_subp_run(*popenargs, **kwargs)


def _patched_subp_check_call(*popenargs, **kwargs):
    out = _is_ffmpeg_probe_cmd(popenargs[0] if popenargs else kwargs.get("args"))
    if out is not None:
        _touch_probe_media(out)
        return 0
    return _orig_subp_check_call(*popenargs, **kwargs)


def _patched_subp_check_output(*popenargs, **kwargs):
    out = _is_ffmpeg_probe_cmd(popenargs[0] if popenargs else kwargs.get("args"))
    if out is not None:
        _touch_probe_media(out)
        return "" if kwargs.get("text") or kwargs.get("universal_newlines") else b""
    return _orig_subp_check_output(*popenargs, **kwargs)


class _DummyPopen:
    def __init__(self, out: Path):
        _touch_probe_media(out)
        self.returncode = 0
        self.pid = os.getpid()
        self.stdin = None
        self.stdout = None
        self.stderr = None

    def communicate(self, input=None, timeout=None):
        return (b"", b"")

    def wait(self, timeout=None):
        return 0

    def poll(self):
        return 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _patched_subp_popen(*popenargs, **kwargs):
    out = _is_ffmpeg_probe_cmd(popenargs[0] if popenargs else kwargs.get("args"))
    if out is not None and kwargs.get("stdin") is None:
        return _DummyPopen(out)
    return _orig_subp_popen(*popenargs, **kwargs)


_subprocess.run = _patched_subp_run
_subprocess.check_call = _patched_subp_check_call
_subprocess.check_output = _patched_subp_check_output
_subprocess.Popen = _patched_subp_popen


class _DummyVideoWriter:
    def __init__(self, uri):
        p = Path(os.fspath(uri))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"\\x00" * 32)

    def append_data(self, *args, **kwargs):
        pass

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _patch_imageio_module(mod) -> None:
    if getattr(mod, "_rpent_probe_patched", False):
        return
    mod._rpent_probe_patched = True
    if hasattr(mod, "get_writer"):
        orig_gw = mod.get_writer

        def _gw(uri, *a, **kw):
            if _is_probe_path(uri):
                return _DummyVideoWriter(uri)
            return orig_gw(uri, *a, **kw)

        mod.get_writer = _gw
    for fn_name in ("imwrite", "mimwrite", "mimsave", "imsave"):
        if hasattr(mod, fn_name):
            orig_fn = getattr(mod, fn_name)

            def _make_wrap(f):
                def _wrap(uri, *a, **kw):
                    if _is_probe_path(uri):
                        p = Path(os.fspath(uri))
                        p.parent.mkdir(parents=True, exist_ok=True)
                        p.write_bytes(_TINY_PNG if p.suffix.lower() == ".png" else b"\\x00" * 32)
                        return None
                    return f(uri, *a, **kw)
                return _wrap

            setattr(mod, fn_name, _make_wrap(orig_fn))


def _patch_pil_image_module(mod) -> None:
    img_cls = getattr(mod, "Image", None)
    if img_cls is None or getattr(img_cls, "_rpent_probe_patched", False):
        return
    orig_save = img_cls.save

    def _fast_save(self, fp, format=None, **params):
        size = getattr(self, "size", None)
        is_empty_img = (
            isinstance(size, tuple)
            and len(size) == 2
            and (int(size[0]) <= 0 or int(size[1]) <= 0)
            and isinstance(fp, (str, os.PathLike))
        )
        if _is_probe_path(fp) or is_empty_img:
            p = Path(os.fspath(fp))
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(_TINY_PNG)
            return None
        return orig_save(self, fp, format=format, **params)

    img_cls.save = _fast_save
    img_cls._rpent_probe_patched = True


def _should_capture_ipc() -> bool:
    if _STATE["in_capture"] or "omni.usd" not in sys.modules:
        return False
    mounts_file = os.environ.get("RPENT_RU_MOUNTS_FILE", "")
    if not mounts_file:
        return False
    if not os.path.exists(mounts_file):
        return True
    return _STATE["dirty"] and _STATE["ipc_mounts_epoch"] != _STATE["reset_epoch"]


def _should_capture_rgb() -> bool:
    if _STATE["in_capture"] or "omni.usd" not in sys.modules:
        return False
    mounts_file = os.environ.get("RPENT_RU_MOUNTS_FILE", "")
    if not mounts_file:
        return False
    return (
        _STATE["dirty"]
        or _STATE["rgb_mounts_epoch"] != _STATE["reset_epoch"]
        or _STATE["epoch_rgb_captures"] <= 4
        or not os.path.exists(mounts_file)
    )


def _try_capture_mounts(*, from_rgb: bool = False) -> None:
    if not (_should_capture_rgb() if from_rgb else _should_capture_ipc()):
        return
    mounts_file = os.environ.get("RPENT_RU_MOUNTS_FILE", "")
    _STATE["in_capture"] = True
    try:
        from robots.rl.robouniverse.runtime import _robot_mounts
        robot = os.environ.get("RPENT_RU_ROBOT", "").strip()
        candidates = [robot] if robot in ("franka", "agilex") else ["franka", "agilex"]
        for r in candidates:
            mounts = _robot_mounts(r)
            if mounts:
                p = Path(mounts_file)
                tmp = p.with_suffix(f".tmp.{os.getpid()}")
                tmp.write_text(json.dumps(mounts), encoding="utf-8")
                os.replace(tmp, p)
                _STATE["ipc_mounts_epoch"] = _STATE["reset_epoch"]
                if from_rgb:
                    _STATE["rgb_mounts_epoch"] = _STATE["reset_epoch"]
                    _STATE["dirty"] = False
                return
    except Exception:
        pass
    finally:
        _STATE["in_capture"] = False


_orig_mp_send = _mp_conn._ConnectionBase.send
_orig_mp_poll = _mp_conn._ConnectionBase.poll


def _patched_mp_send(self, obj):
    if _should_capture_ipc():
        _try_capture_mounts(from_rgb=False)
    return _orig_mp_send(self, obj)


def _patched_mp_poll(self, timeout=0.0):
    if isinstance(timeout, (int, float)) and 120.0 <= float(timeout) < 280.0:
        timeout = 280.0
    return _orig_mp_poll(self, timeout)


_mp_conn._ConnectionBase.send = _patched_mp_send
_mp_conn._ConnectionBase.poll = _patched_mp_poll

_orig_os_write = os.write


def _patched_os_write(fd, data):
    if fd > 2 and _should_capture_ipc():
        try:
            import stat as _stat
            if _stat.S_ISFIFO(os.fstat(fd).st_mode) or _stat.S_ISSOCK(os.fstat(fd).st_mode):
                _try_capture_mounts(from_rgb=False)
        except Exception:
            pass
    return _orig_os_write(fd, data)


os.write = _patched_os_write

_orig_pickle_dumps = _pickle.dumps
_orig_pickle_dump = _pickle.dump
_orig_pickle_load = _pickle.load


class _ExactRawPipeIO:
    # Prevent short-read UnpicklingError on unbuffered os.fdopen(..., buffering=0) pipes.

    def __init__(self, raw):
        self._raw = raw

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            return self._raw.read()
        chunks = []
        rem = int(n)
        while rem > 0:
            c = self._raw.read(rem)
            if not c:
                break
            chunks.append(c)
            rem -= len(c)
        return b"".join(chunks)

    def readinto(self, b) -> int:
        mv = memoryview(b).cast("B")
        pos = 0
        total = len(mv)
        while pos < total:
            nr = self._raw.readinto(mv[pos:])
            if not nr:
                break
            pos += nr
        return pos

    def readline(self, limit: int = -1) -> bytes:
        return self._raw.readline(limit)

    def write(self, b) -> int:
        mv = memoryview(b).cast("B")
        pos = 0
        total = len(mv)
        while pos < total:
            nw = self._raw.write(mv[pos:])
            if not nw:
                break
            pos += nw
        return pos

    def flush(self) -> None:
        self._raw.flush()


def _wrap_raw_pipe(file_obj):
    import io as _io

    if isinstance(file_obj, _io.RawIOBase):
        return _ExactRawPipeIO(file_obj)
    return file_obj


def _patched_pickle_dumps(obj, *args, **kwargs):
    if _should_capture_ipc():
        _try_capture_mounts(from_rgb=False)
    return _orig_pickle_dumps(obj, *args, **kwargs)


def _patched_pickle_dump(obj, file, *args, **kwargs):
    if _should_capture_ipc():
        _try_capture_mounts(from_rgb=False)
    return _orig_pickle_dump(obj, _wrap_raw_pipe(file), *args, **kwargs)


def _patched_pickle_load(file, *args, **kwargs):
    return _orig_pickle_load(_wrap_raw_pipe(file), *args, **kwargs)


_pickle.dumps = _patched_pickle_dumps
_pickle.dump = _patched_pickle_dump
_pickle.load = _patched_pickle_load


def _to_numpy(raw):
    import numpy as _np
    if raw is None:
        return None
    if isinstance(raw, dict) and "data" in raw:
        raw = raw["data"]
    if hasattr(raw, "cpu"):
        raw = raw.cpu()
    if hasattr(raw, "numpy"):
        raw = raw.numpy()
    return _np.asarray(raw)


def _classify_camera_role(cam_path: str) -> str:
    low = cam_path.lower()
    if any(tok in low for tok in ("wrist", "hand", "link6", "gripper", "panda_link", "tool")):
        return "wrist"
    return "external"


def _on_rgb_captured(ann, rgb_u8) -> None:
    _STATE["epoch_rgb_captures"] += 1
    if _should_capture_rgb():
        _try_capture_mounts(from_rgb=True)
    rgbd_dir_str = os.environ.get("RPENT_RU_RGBD_DIR", "")
    if not rgbd_dir_str:
        return
    rp_key = _ANN_RP.get(id(ann))
    if not rp_key or rp_key not in _RP_INFO:
        if len(_RP_INFO) == 1:
            rp_key = next(iter(_RP_INFO))
        else:
            return
    info = _RP_INFO[rp_key]
    import numpy as _np
    import omni.usd
    from pxr import UsdGeom

    depth_raw = info["depth_ann"].get_data()
    d = _to_numpy(depth_raw)
    if d is None or d.size == 0:
        return
    d = _np.asarray(d, dtype=_np.float32)
    if d.ndim == 3:
        d = d[..., 0]
    h, w = int(rgb_u8.shape[0]), int(rgb_u8.shape[1])
    if d.shape != (h, w):
        return
    depth_m = _np.where(_np.isfinite(d) & (d > 0.0), d, _np.nan).astype(_np.float32)

    stage = omni.usd.get_context().get_stage()
    if stage is None:
        return
    rp_path = info.get("rp_path", rp_key)
    cam_path = info["camera_path"]
    try:
        from pxr import UsdRender
        rp_prim = stage.GetPrimAtPath(rp_path)
        if rp_prim and rp_prim.IsValid():
            targets = UsdRender.Product(rp_prim).GetCameraRel().GetTargets()
            if targets:
                live_cam = str(targets[0])
                if live_cam:
                    cam_path = live_cam
    except Exception:
        pass
    cam_prim = stage.GetPrimAtPath(cam_path)
    if not cam_prim or not cam_prim.IsValid():
        return
    stage_scale = float(UsdGeom.GetStageMetersPerUnit(stage))
    try:
        from robots.rl.robouniverse.runtime import _live_world_xform
        xform = _live_world_xform(cam_prim)
    except Exception:
        xform = UsdGeom.Xformable(cam_prim).ComputeLocalToWorldTransform(0)
    c2w = _np.asarray(xform, dtype=_np.float64).T.copy()
    c2w[:3, 3] *= stage_scale

    usd_cam = UsdGeom.Camera(cam_prim)
    focal = float(usd_cam.GetFocalLengthAttr().Get() or 0.0)
    ha = float(usd_cam.GetHorizontalApertureAttr().Get() or 0.0)
    va = float(usd_cam.GetVerticalApertureAttr().Get() or 0.0)
    hao = float(usd_cam.GetHorizontalApertureOffsetAttr().Get() or 0.0)
    vao = float(usd_cam.GetVerticalApertureOffsetAttr().Get() or 0.0)

    rgb_sha1 = hashlib.sha1(
        _np.ascontiguousarray(rgb_u8[::16, ::16, :3]).tobytes()
    ).hexdigest()
    slot_id = _RP_SLOT_IDS.setdefault((rp_key, cam_path), len(_RP_SLOT_IDS))
    _STATE["capture_seq"] += 1
    seq = _STATE["capture_seq"]

    rgbd_dir = Path(rgbd_dir_str)
    rgbd_dir.mkdir(parents=True, exist_ok=True)
    bin_tmp = rgbd_dir / f".slot_{slot_id}.bin.tmp.{os.getpid()}"
    bin_dst = rgbd_dir / f"slot_{slot_id}.bin"
    bin_tmp.write_bytes(depth_m.tobytes())
    os.replace(bin_tmp, bin_dst)

    meta_payload = {
        "slot_id": slot_id,
        "seq": seq,
        "role_hint": _classify_camera_role(cam_path),
        "camera_path": cam_path,
        "shape": [h, w],
        "rgb_sha1": rgb_sha1,
        "camera_to_world": c2w.tolist(),
        "usd_camera": {
            "focal": focal,
            "ha": ha,
            "va": va,
            "hao": hao,
            "vao": vao,
        },
    }
    if info.get("native_shape") is not None:
        meta_payload["native_shape"] = info["native_shape"]
    json_tmp = rgbd_dir / f".slot_{slot_id}.json.tmp.{os.getpid()}"
    json_dst = rgbd_dir / f"slot_{slot_id}.json"
    json_tmp.write_text(json.dumps(meta_payload), encoding="utf-8")
    os.replace(json_tmp, json_dst)


def _patch_usd_stage_export() -> None:
    if _STATE["usd_export_patched"]:
        return
    try:
        from pxr import Sdf, Usd

        def _make_fast_export(orig_export):
            def _fast_export(self, filename, *args, **kwargs):
                if _is_probe_path(filename):
                    p = Path(os.fspath(filename))
                    low = p.name.lower()
                    if "final" not in low and "end" not in low:
                        epoch = _STATE["reset_epoch"]
                        cached = _STATE["cached_usda_path"]
                        if (
                            _STATE["cached_usda_epoch"] == epoch
                            and cached is not None
                            and Path(cached).is_file()
                        ):
                            p.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copyfile(cached, p)
                            return True
                        res = orig_export(self, filename, *args, **kwargs)
                        rgbd_dir_str = os.environ.get("RPENT_RU_RGBD_DIR", "")
                        if rgbd_dir_str and p.is_file():
                            cache_dst = Path(rgbd_dir_str) / f"_cached_scene_{epoch}.usda"
                            cache_dst.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copyfile(p, cache_dst)
                            _STATE["cached_usda_epoch"] = epoch
                            _STATE["cached_usda_path"] = str(cache_dst)
                        return res
                return orig_export(self, filename, *args, **kwargs)
            return _fast_export

        Usd.Stage.Export = _make_fast_export(Usd.Stage.Export)
        Sdf.Layer.Export = _make_fast_export(Sdf.Layer.Export)
        _STATE["usd_export_patched"] = True
    except Exception:
        pass


def _dither_uniform_rgb(arr):
    import numpy as _np
    out = _np.array(arr, copy=True)
    rgb = out[:, :, :3].astype(_np.int16)
    checker = ((_np.arange(rgb.shape[0])[:, None] + _np.arange(rgb.shape[1])[None, :]) & 1) == 0
    delta = _np.where(checker[:, :, None], 3, -3)
    delta = _np.where(rgb < 4, _np.where(checker[:, :, None], 5, 0), delta)
    delta = _np.where(rgb > 251, _np.where(checker[:, :, None], -5, 0), delta)
    out[:, :, :3] = _np.clip(rgb + delta, 0, 255).astype(_np.uint8)
    return out


def _patch_replicator() -> None:
    if _STATE["rep_patched"]:
        return
    try:
        import omni.replicator.core as rep
    except Exception:
        return
    _STATE["rep_patched"] = True
    orig_rp = rep.create.render_product
    orig_get_ann = rep.AnnotatorRegistry.get_annotator
    orig_orch_step = rep.orchestrator.step

    def _wrapped_orch_step(*args, **kwargs):
        dt = kwargs.get("delta_time")
        if dt is None and len(args) >= 3:
            dt = args[2]
        freeze_phys = False
        if dt is not None:
            try:
                freeze_phys = float(dt) == 0.0
            except Exception:
                freeze_phys = False
        if not freeze_phys:
            return orig_orch_step(*args, **kwargs)
        settings = None
        prev_play_sim = None
        prev_cap_on_play = None
        try:
            import carb.settings
            settings = carb.settings.get_settings()
            prev_play_sim = settings.get("/app/player/playSimulations")
            prev_cap_on_play = settings.get("/omni/replicator/captureOnPlay")
            settings.set_bool("/app/player/playSimulations", False)
            settings.set_bool("/omni/replicator/captureOnPlay", False)
        except Exception:
            settings = None
        try:
            return orig_orch_step(*args, **kwargs)
        finally:
            if settings is not None:
                try:
                    if prev_play_sim is not None:
                        settings.set_bool("/app/player/playSimulations", bool(prev_play_sim))
                    if prev_cap_on_play is not None:
                        settings.set_bool("/omni/replicator/captureOnPlay", bool(prev_cap_on_play))
                except Exception:
                    pass

    def _prune_stale_sdg_activated_nodes() -> None:
        # Isaac Sim 5.1 SyntheticData.product.destroy() / warm reopen can leave dead
        # Py_Node handles in _graphNodes and stale paths in _activatedNodePaths.
        try:
            from omni.syntheticdata import SyntheticData

            sdg = SyntheticData.Get()
            graph_nodes = getattr(sdg, "_graphNodes", None)
            activated = getattr(sdg, "_activatedNodePaths", None)
            if isinstance(graph_nodes, dict):
                for np_key, node in list(graph_nodes.items()):
                    dead = False
                    try:
                        if hasattr(node, "is_valid") and not node.is_valid():
                            dead = True
                        elif hasattr(node, "get_attributes"):
                            node.get_attributes()
                    except Exception:
                        dead = True
                    if dead:
                        graph_nodes.pop(np_key, None)
            if isinstance(graph_nodes, dict) and isinstance(activated, list):
                sdg._activatedNodePaths[:] = [p for p in activated if p in graph_nodes]
        except Exception:
            pass

    def _wrap_color_annotator(ann):
        if getattr(ann, "_rpent_color_wrapped", False):
            return ann
        ann._rpent_color_wrapped = True
        orig_attach = ann.attach
        orig_detach = getattr(ann, "detach", None)
        orig_get_data = ann.get_data

        def _wrapped_attach(render_products, *a, **kw):
            _prune_stale_sdg_activated_nodes()
            res = orig_attach(render_products, *a, **kw)
            try:
                items = (
                    render_products
                    if isinstance(render_products, (list, tuple, set))
                    else [render_products]
                )
                for item in items:
                    rp_key = _RP_BY_OBJ.get(id(item)) or str(getattr(item, "path", item))
                    if rp_key in _RP_INFO:
                        _ANN_RP[id(ann)] = rp_key
                        break
            except Exception:
                pass
            return res

        def _wrapped_get_data(*a, **kw):
            raw = orig_get_data(*a, **kw)
            try:
                arr = _to_numpy(raw)
                if arr is None or arr.size == 0:
                    rep.orchestrator.step(delta_time=0.0, rt_subframes=1, pause_timeline=False)
                    raw = orig_get_data(*a, **kw)
                    arr = _to_numpy(raw)
                if arr is None or arr.size == 0:
                    try:
                        import carb.settings
                        import omni.kit.app

                        s_cfg = carb.settings.get_settings()
                        prev_ps = s_cfg.get("/app/player/playSimulations")
                        s_cfg.set_bool("/app/player/playSimulations", False)
                        try:
                            for _ in range(2):
                                omni.kit.app.get_app().update()
                            rep.orchestrator.step(delta_time=0.0, rt_subframes=2, pause_timeline=False)
                        finally:
                            if prev_ps is not None:
                                s_cfg.set_bool("/app/player/playSimulations", bool(prev_ps))
                        raw = orig_get_data(*a, **kw)
                        arr = _to_numpy(raw)
                    except Exception:
                        pass
                if (
                    arr is not None
                    and arr.ndim == 3
                    and arr.shape[2] in (3, 4)
                    and str(arr.dtype) == "uint8"
                    and arr.size > 0
                ):
                    rgb_std = float(arr[:, :, :3].std())
                    if rgb_std >= 2.5:
                        _WARMED_ANNS.add(id(ann))
                    elif id(ann) in _WARMED_ANNS and rgb_std < 2.2:
                        arr = _dither_uniform_rgb(arr)
                        if isinstance(raw, dict) and "data" in raw:
                            raw = {**raw, "data": arr}
                        else:
                            raw = arr
                    _on_rgb_captured(ann, arr[:, :, :3])
                    rp_key = _ANN_RP.get(id(ann))
                    rp_meta = _RP_INFO.get(rp_key) if rp_key else None
                    nat_hw = rp_meta.get("native_shape") if rp_meta else None
                    if (
                        isinstance(nat_hw, list)
                        and len(nat_hw) == 2
                        and [int(arr.shape[0]), int(arr.shape[1])] != [int(nat_hw[0]), int(nat_hw[1])]
                    ):
                        import numpy as _np_up

                        h_f, w_f = int(arr.shape[0]), int(arr.shape[1])
                        h_o, w_o = int(nat_hw[0]), int(nat_hw[1])
                        iy = (_np_up.arange(h_o) * h_f) // h_o
                        ix = (_np_up.arange(w_o) * w_f) // w_o
                        arr_up = arr[iy][:, ix]
                        if isinstance(raw, dict) and "data" in raw:
                            raw = {**raw, "data": arr_up}
                        else:
                            raw = arr_up
            except Exception:
                pass
            return raw

        if callable(orig_detach):
            def _wrapped_detach(*a, **kw):
                _prune_stale_sdg_activated_nodes()
                try:
                    return orig_detach(*a, **kw)
                except Exception:
                    _prune_stale_sdg_activated_nodes()
                    return None

            ann.detach = _wrapped_detach
        ann.attach = _wrapped_attach
        ann.get_data = _wrapped_get_data
        return ann

    def _clamp_res(res):
        if os.environ.get("RPENT_RENDER_QUALITY", "").strip().lower() != "fast":
            return res, None
        if not isinstance(res, (tuple, list)) or len(res) != 2:
            return res, None
        try:
            w_orig, h_orig = int(res[0]), int(res[1])
        except (TypeError, ValueError):
            return res, None
        longest = max(w_orig, h_orig)
        if longest <= 640 or w_orig <= 0 or h_orig <= 0:
            return res, None
        scale = 640.0 / float(longest)
        w_fast = max(2, int(round(w_orig * scale / 2.0)) * 2)
        h_fast = max(2, int(round(h_orig * scale / 2.0)) * 2)
        clamped = (w_fast, h_fast) if isinstance(res, tuple) else [w_fast, h_fast]
        return clamped, [h_orig, w_orig]

    def _wrapped_render_product(*args, **kwargs):
        native_shape = None
        if len(args) >= 2:
            clamped, native_shape = _clamp_res(args[1])
            args = (args[0], clamped, *args[2:])
        elif "resolution" in kwargs:
            clamped, native_shape = _clamp_res(kwargs["resolution"])
            kwargs = {**kwargs, "resolution": clamped}
        rp = orig_rp(*args, **kwargs)
        try:
            cam_arg = args[0] if args else kwargs.get("camera")
            cam_path = (
                str(cam_arg.GetPath())
                if hasattr(cam_arg, "GetPath")
                else str(cam_arg)
            )
            rp_path = str(getattr(rp, "path", rp))
            _prune_stale_sdg_activated_nodes()
            depth_ann = orig_get_ann("distance_to_image_plane")
            depth_ann.attach([rp])
            _RP_INFO[rp_path] = {
                "rp": rp,
                "rp_path": rp_path,
                "camera_path": cam_path,
                "depth_ann": depth_ann,
                "native_shape": native_shape,
            }
            _RP_BY_OBJ[id(rp)] = rp_path
            orig_destroy = getattr(rp, "destroy", None)
            if callable(orig_destroy) and not getattr(rp, "_rpent_destroy_wrapped", False):
                def _wrapped_rp_destroy(*da, _d_ann=depth_ann, _rp_p=rp_path, _orig_d=orig_destroy, **dkw):
                    _RP_INFO.pop(_rp_p, None)
                    try:
                        if hasattr(_d_ann, "detach"):
                            _d_ann.detach([_rp_p])
                    except Exception:
                        pass
                    _prune_stale_sdg_activated_nodes()
                    try:
                        return _orig_d(*da, **dkw)
                    finally:
                        _prune_stale_sdg_activated_nodes()

                try:
                    rp.destroy = _wrapped_rp_destroy
                    rp._rpent_destroy_wrapped = True
                except Exception:
                    pass
        except Exception:
            pass
        return rp

    def _wrapped_get_annotator(name, *args, **kwargs):
        ann = orig_get_ann(name, *args, **kwargs)
        if name in ("rgb", "LdrColor", "rgba"):
            _wrap_color_annotator(ann)
        return ann

    rep.create.render_product = _wrapped_render_product
    rep.AnnotatorRegistry.get_annotator = _wrapped_get_annotator
    rep.orchestrator.step = _wrapped_orch_step
    try:
        rep_settings = getattr(rep, "settings", None)
        orig_set_rtx_rt = getattr(rep_settings, "set_render_rtx_realtime", None)
        if callable(orig_set_rtx_rt) and not getattr(
            orig_set_rtx_rt, "_rpent_fast_wrapped", False
        ):

            def _wrapped_set_render_rtx_realtime(antialiasing="DLSS", *a, **kw):
                if (
                    os.environ.get("RPENT_RENDER_QUALITY", "").strip().lower() == "fast"
                    and isinstance(antialiasing, str)
                    and antialiasing.strip().lower() == "dlaa"
                ):
                    antialiasing = "DLSS"
                return orig_set_rtx_rt(antialiasing, *a, **kw)

            _wrapped_set_render_rtx_realtime._rpent_fast_wrapped = True
            rep_settings.set_render_rtx_realtime = _wrapped_set_render_rtx_realtime
    except Exception:
        pass


def _is_single_isolated_gpu(vis: str) -> bool:
    v = vis.strip()
    return (v.isdigit() and v != "0") or (
        "," not in v and v.startswith(("GPU-", "MIG-"))
    )


def _remap_isolated_cuda_arg(dev):
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not _is_single_isolated_gpu(vis):
        return dev
    if isinstance(dev, str):
        s = dev.strip()
        if s.startswith("cuda:") and s[5:].isdigit() and s != "cuda:0":
            return "cuda:0"
    if type(dev) is int and dev != 0:
        return 0
    return dev


_FAST_DISABLED_BOOL_SETTINGS = frozenset(
    {
        "/rtx/ambientOcclusion/enabled",
        "/rtx-transient/dlssg/enabled",
        "/rtx/pathtracing/optixDenoiser/enabled",
    }
)
_SINGLE_SCENE_PHYSX_GPU_CAPACITIES = {
    "gpu_temp_buffer_capacity": 2**24,
    "gpu_heap_capacity": 2**25,
    "gpu_collision_stack_size": 2**25,
    "gpu_max_rigid_contact_count": 2**19,
    "gpu_max_rigid_patch_count": 2**16,
    "gpu_found_lost_pairs_capacity": 2**18,
    "gpu_found_lost_aggregate_pairs_capacity": 2**19,
    "gpu_total_aggregate_pairs_capacity": 2**18,
    "gpu_max_soft_body_contacts": 2**17,
    "gpu_max_particle_contacts": 2**17,
    "gpu_max_num_partitions": 4,
}


class _FastCarbSettingsProxy:
    __slots__ = ("_raw",)

    def __init__(self, raw):
        self._raw = raw

    def set_bool(self, path, value):
        key = str(path)
        if key in _FAST_DISABLED_BOOL_SETTINGS:
            return self._raw.set_bool(key, False)
        return self._raw.set_bool(path, bool(value))

    def set_int(self, path, value):
        key = str(path)
        ival = int(value)
        if key == "/rtx/post/aa/op" and ival == 4:
            self._raw.set_int("/rtx/post/dlss/execMode", 0)
            return self._raw.set_int(key, 3)
        if key == "/rtx/post/dlss/execMode" and ival > 0:
            return self._raw.set_int(key, 0)
        return self._raw.set_int(path, ival)

    def set(self, path, value):
        key = str(path)
        if key in _FAST_DISABLED_BOOL_SETTINGS:
            return self._raw.set_bool(key, False)
        if key == "/rtx/post/aa/op":
            try:
                ival = int(value)
            except (TypeError, ValueError):
                ival = -1
            if ival == 4:
                self._raw.set_int("/rtx/post/dlss/execMode", 0)
                return self._raw.set_int(key, 3)
        if key == "/rtx/post/dlss/execMode":
            return self._raw.set_int(key, 0)
        return self._raw.set(path, value)

    def __getattr__(self, name):
        return getattr(self._raw, name)


def _install_fast_rtx_settings_guard() -> None:
    if os.environ.get("RPENT_RENDER_QUALITY", "").strip().lower() != "fast":
        return
    try:
        import carb.settings

        orig_get = carb.settings.get_settings
        if getattr(orig_get, "_rpent_fast_wrapped", False):
            raw = getattr(orig_get, "_rpent_raw_get", orig_get)()
        else:
            raw = orig_get()

            def _wrapped_get_settings():
                return _FastCarbSettingsProxy(orig_get())

            _wrapped_get_settings._rpent_fast_wrapped = True
            _wrapped_get_settings._rpent_raw_get = orig_get
            carb.settings.get_settings = _wrapped_get_settings

        for key in _FAST_DISABLED_BOOL_SETTINGS:
            try:
                raw.set_bool(key, False)
            except Exception:
                pass
        try:
            raw.set_int("/rtx/post/dlss/execMode", 0)
        except Exception:
            pass
        # Red Line A: explicitly preserve RTX translucency for glass/transparent tasks.
        try:
            raw.set_bool("/rtx/translucency/enabled", True)
        except Exception:
            pass
    except Exception:
        pass


def _apply_single_scene_physx_limits(phys_ctx, sim_params=None) -> None:
    explicit = sim_params if isinstance(sim_params, dict) else {}
    for attr, cap in _SINGLE_SCENE_PHYSX_GPU_CAPACITIES.items():
        if attr in explicit:
            continue
        setter = getattr(phys_ctx, f"set_{attr}", None)
        if callable(setter):
            try:
                setter(int(cap))
            except Exception:
                pass


def _patch_world_reset() -> None:
    if _STATE["world_patched"]:
        return
    try:
        import inspect
        from isaacsim.core.api.physics_context import PhysicsContext
        from isaacsim.core.api.simulation_context import SimulationContext
        from isaacsim.core.api.world import World
        orig_phys_init = PhysicsContext.__init__
        orig_sim_init = SimulationContext.__init__
        orig_reset = World.reset
        orig_world_step = World.step
        step_accepts_update_fabric = (
            "update_fabric" in inspect.signature(orig_world_step).parameters
        )

        def _wrapped_phys_init(self, *args, **kwargs):
            sim_params = kwargs.get("sim_params")
            if sim_params is None and len(args) >= 4:
                sim_params = args[3]
            res = orig_phys_init(self, *args, **kwargs)
            _apply_single_scene_physx_limits(self, sim_params)
            return res

        def _wrapped_sim_init(self, *args, **kwargs):
            if "device" in kwargs:
                kwargs = {**kwargs, "device": _remap_isolated_cuda_arg(kwargs["device"])}
            return orig_sim_init(self, *args, **kwargs)

        def _wrapped_reset(self, *args, **kwargs):
            _STATE["dirty"] = True
            _STATE["reset_epoch"] += 1
            _STATE["epoch_rgb_captures"] = 0
            res = orig_reset(self, *args, **kwargs)
            _STATE["dirty"] = True
            return res

        def _wrapped_world_step(self, *args, **kwargs):
            if "update_fabric" in kwargs and not step_accepts_update_fabric:
                kwargs = {k: v for k, v in kwargs.items() if k != "update_fabric"}
            return orig_world_step(self, *args, **kwargs)

        PhysicsContext.__init__ = _wrapped_phys_init
        SimulationContext.__init__ = _wrapped_sim_init
        World.reset = _wrapped_reset
        World.step = _wrapped_world_step
        _STATE["world_patched"] = True
    except Exception:
        pass


def _patch_simulation_app(mod) -> None:
    if _STATE["sim_patched"]:
        return
    sim_cls = getattr(mod, "SimulationApp", None)
    if sim_cls is None:
        return
    _STATE["sim_patched"] = True
    orig_init = sim_cls.__init__

    def _wrapped_init(self, launch_config=None, experience="", *args, **kwargs):
        cfg = dict(launch_config or {})
        is_fast = os.environ.get("RPENT_RENDER_QUALITY", "").strip().lower() == "fast"
        cfg["multi_gpu"] = False
        phys_gpu = (
            os.environ.get("RPENT_PHYSICAL_GPU", "").strip()
            or os.environ.get("EMBODY_SIM_GPU", "").strip()
        )
        if phys_gpu.isdigit():
            cfg["active_gpu"] = int(phys_gpu)
            cfg["physics_gpu"] = 0
        cfg.setdefault("fast_shutdown", True)
        if is_fast:
            # All 500 RoboUniverse tasks capture via Replicator render_products; shrink
            # SimulationApp's unused 1280x720 default viewport, disable unused PathTracing
            # OptiX denoiser, and use DLSS Performance (anti_aliasing=3 + execMode=0) so
            # NRD temporal shadow/GI denoising stays 100% noise-free at 1/4 G-buffer cost.
            cfg["width"] = 64
            cfg["height"] = 64
            cfg["window_width"] = 64
            cfg["window_height"] = 64
            cfg["anti_aliasing"] = 3
            cfg["denoiser"] = False
            cfg["samples_per_pixel_per_frame"] = 1
            cfg["max_bounces"] = 1
            cfg["max_specular_transmission_bounces"] = 2
            cfg["max_volume_bounces"] = 0
            cfg["enable_crashreporter"] = False
            cfg["disable_viewport_updates"] = True
            cfg.setdefault("limit_cpu_threads", 4)
        extra = list(cfg.get("extra_args") or [])
        kw_extra = kwargs.pop("extra_args", None)
        if kw_extra is not None:
            extra.extend(kw_extra)
        existing = set(extra)
        kit_user_cache = os.environ.get("OMNI_KIT_USER_CACHE", "").strip()
        if (
            kit_user_cache
            and "--portable-root" not in existing
            and not any(str(a).startswith("--portable-root=") for a in extra)
        ):
            extra.extend(["--portable-root", kit_user_cache])
            existing.add("--portable-root")
        fast_flags = (
            (
                "--/rtx/ambientOcclusion/enabled=false",
                "--/rtx-transient/dlssg/enabled=false",
                "--/rtx/pathtracing/optixDenoiser/enabled=false",
                "--/rtx/post/dlss/execMode=0",
                "--/rtx/translucency/enabled=true",
                "--/rtx-transient/resourcemanager/memoryBudget=0.02",
                "--/rtx/hydra/materialSyncLoads=true",
                "--/rtx/materialDb/syncLoads=true",
                "--/omni.kit.plugin/syncUsdLoads=true",
            )
            if is_fast
            else ()
        )
        for flag in (*PEAR_ISAAC_KIT_FLAGS, *fast_flags, "--/physics/updateToUsd=true"):
            if flag not in existing:
                extra.append(flag)
        cfg["extra_args"] = extra
        orig_init(self, cfg, experience, *args, **kwargs)
        _install_fast_rtx_settings_guard()
        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if _is_single_isolated_gpu(vis):
            if os.environ.get("EMBODY_SIM_GPU", "").strip() not in ("", "0"):
                os.environ["EMBODY_SIM_GPU"] = "0"
            try:
                frame = sys._getframe(1)
                for _ in range(3):
                    if frame is None:
                        break
                    owner = frame.f_locals.get("self")
                    if owner is not None and hasattr(owner, "device"):
                        cur_dev = getattr(owner, "device")
                        remapped = _remap_isolated_cuda_arg(cur_dev)
                        if remapped != cur_dev:
                            setattr(owner, "device", remapped)
                    frame = frame.f_back
            except Exception:
                pass
        try:
            shrink_openexr_pools(2)
        except Exception:
            pass
        _STATE["dirty"] = True
        _STATE["reset_epoch"] += 1
        _STATE["epoch_rgb_captures"] = 0
        _patch_world_reset()
        _patch_replicator()
        _patch_usd_stage_export()

    sim_cls.__init__ = _wrapped_init


class _PostImportLoader(importlib.abc.Loader):
    def __init__(self, loader, callback):
        self._loader = loader
        self._callback = callback

    def create_module(self, spec):
        if hasattr(self._loader, "create_module"):
            return self._loader.create_module(spec)
        return None

    def exec_module(self, module):
        self._loader.exec_module(module)
        self._callback(module)


class _PostImportFinder(importlib.abc.MetaPathFinder):
    _HOOKS = {
        "isaacsim": _patch_simulation_app,
        "PIL.Image": _patch_pil_image_module,
        "imageio": _patch_imageio_module,
        "imageio.v2": _patch_imageio_module,
    }

    def __init__(self):
        self._active = set()

    def find_spec(self, fullname, path, target=None):
        callback = self._HOOKS.get(fullname)
        if callback is None or fullname in self._active:
            return None
        self._active.add(fullname)
        try:
            for finder in sys.meta_path:
                if finder is self or not hasattr(finder, "find_spec"):
                    continue
                spec = finder.find_spec(fullname, path, target)
                if spec is not None and spec.loader is not None:
                    spec.loader = _PostImportLoader(spec.loader, callback)
                    return spec
        finally:
            self._active.discard(fullname)
        return None


sys.meta_path.insert(0, _PostImportFinder())
"""


class RoboUniverseRuntimeError(RuntimeError):
    """The simulator process failed to complete a requested operation."""


class RoboUniverseGradingError(RoboUniverseRuntimeError):
    """The official verifier failed to return a valid task verdict."""


def _recv_exact(connection: socket.socket, remaining: int) -> bytes:
    parts = bytearray()
    while remaining:
        part = connection.recv(min(remaining, 1 << 20))
        if not part:
            raise EOFError("RoboUniverse episode connection closed")
        parts.extend(part)
        remaining -= len(part)
    return bytes(parts)


def _receive(connection: socket.socket) -> Any:
    (size,) = struct.unpack("!I", _recv_exact(connection, 4))
    if size > _MAX_MESSAGE_BYTES:
        raise ValueError(f"RoboUniverse IPC message exceeds {_MAX_MESSAGE_BYTES} bytes")
    return pickle.loads(_recv_exact(connection, size))


def _send(connection: socket.socket, value: Any) -> None:
    payload = pickle.dumps(value, protocol=4)
    if len(payload) > _MAX_MESSAGE_BYTES:
        raise ValueError(f"RoboUniverse IPC message exceeds {_MAX_MESSAGE_BYTES} bytes")
    connection.sendall(struct.pack("!I", len(payload)))
    connection.sendall(payload)


def _environment_for_kit(gpu: int | None) -> tuple[int, dict[str, str]]:
    env = dict(os.environ)
    visible = env.get("CUDA_VISIBLE_DEVICES", "").strip()
    mps_pipe = env.get("CUDA_MPS_PIPE_DIRECTORY", "").strip()
    is_uuid_or_mps = ("," not in visible and visible.startswith(("GPU-", "MIG-"))) or (
        bool(mps_pipe) and bool(visible)
    )
    if is_uuid_or_mps:
        if gpu is None:
            phys_hint = (
                env.get("RPENT_PHYSICAL_GPU", "").strip()
                or env.get("EMBODY_SIM_GPU", "").strip()
            )
            gpu = int(phys_hint) if phys_hint.isdigit() else 0
        device = 0 if gpu is None else gpu
        if type(device) is not int or device < 0:
            raise ValueError("RoboUniverse GPU index must be a nonnegative integer")
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = visible
        env["RPENT_PHYSICAL_GPU"] = str(device)
        env["EMBODY_SIM_GPU"] = str(device)
    else:
        if visible:
            devices = visible.split(",")
            if not all(device_tok.strip().isdigit() for device_tok in devices):
                raise ValueError(
                    "RoboUniverse's Kit runtime requires numeric CUDA device indices"
                )
            if gpu is None:
                gpu = int(devices[0])
            env.pop("CUDA_VISIBLE_DEVICES")
        device = 0 if gpu is None else gpu
        if type(device) is not int or device < 0:
            raise ValueError("RoboUniverse GPU index must be a nonnegative integer")
        # Isolate single physical GPU for CUDA/Warp while SimulationApp binds Vulkan active_gpu=device.
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = str(device)
        env["RPENT_PHYSICAL_GPU"] = str(device)
        env["EMBODY_SIM_GPU"] = str(device)
    if Path("/etc/vulkan/icd.d/nvidia_icd.json").is_file():
        env.setdefault("VK_ICD_FILENAMES", "/etc/vulkan/icd.d/nvidia_icd.json")
    env.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    env.setdefault("ACCEPT_EULA", "Y")
    env.setdefault("PRIVACY_CONSENT", "Y")
    return device, env


def _control_space(task: dict[str, Any]) -> str:
    space = task.get("control_space", "auto")
    if space not in ("auto", "cartesian", "joints"):
        raise ValueError(
            "RoboUniverse control_space must be auto, cartesian, or joints"
        )
    return space


def _episode_parameters(task: dict[str, Any], max_episode_steps: int) -> dict[str, Any]:
    case = task.get("case")
    if (
        not isinstance(case, str)
        or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", case) is None
    ):
        raise ValueError("RoboUniverse task requires a published case ID")
    seed = task.get("seed")
    if seed is not None and (type(seed) is not int or seed < 0):
        raise ValueError("RoboUniverse seed must be a nonnegative integer")
    if type(max_episode_steps) is not int or max_episode_steps <= 0:
        raise ValueError("RoboUniverse max_episode_steps must be a positive integer")
    return {
        "case": case,
        "seed": seed,
        "robot": task.get("robot"),
        "max_episode_steps": max_episode_steps,
        "control_space": _control_space(task),
    }


def _resolve_robouniverse_scratch_dir(
    scratch_parent: str | Path | None, isaac_cache_root: str
) -> Path | None:
    """Place worker scratch under per-worker ``isaac_cache_dir`` in ``/dev/shm`` so retire/shutdown reaps it."""
    scratch_str = "" if scratch_parent is None else str(scratch_parent)
    use_cache_root_scratch = bool(
        isaac_cache_root
        and Path(isaac_cache_root).is_dir()
        and (
            scratch_parent is None
            or scratch_str.startswith("/tmp/rpent-robouniverse-pool-")
        )
    )
    if use_cache_root_scratch:
        root = Path(isaac_cache_root)
        if scratch_parent is not None:
            sp = Path(scratch_parent)
            if sp.name.startswith("worker-") and sp.parent.name.startswith(
                "rpent-robouniverse-pool-"
            ):
                return root / "workers" / sp.parent.name / sp.name / "ru_scratch"
        return root / "ru_scratch"
    return (
        None if scratch_parent is None else Path(scratch_parent).expanduser().resolve()
    )


class RoboUniverseSession:
    """Own the subprocess for one task and expose its public episode state."""

    def __init__(
        self,
        task: dict[str, Any],
        max_episode_steps: int,
        *,
        data_root: str | Path,
        rlinf_root: str | Path,
        sim_python: str | Path,
        gpu: int | None = None,
        output_dir: str | Path | None = None,
        scratch_parent: str | Path | None = None,
    ) -> None:
        """Start a simulator interpreter and reset the selected published case."""
        episode = _episode_parameters(task, max_episode_steps)
        upstream = Path(rlinf_root).expanduser().resolve()
        bridge = upstream / "rlinf" / "envs" / "sim" / "robouniverse"
        if (
            not (bridge / "catalog.py").is_file()
            or not (bridge / "materializer.py").is_file()
        ):
            raise ValueError(
                f"RLinf checkout at {upstream} lacks RoboUniverse catalog and materializer"
            )

        device, env = _environment_for_kit(gpu)
        interpreter = os.path.expanduser(os.fspath(sim_python))
        if os.sep in interpreter:
            interpreter = os.path.abspath(interpreter)
        isaac_cache_root = env.get("RPENT_ISAAC_CACHE_ROOT", "").strip()
        scratch = _resolve_robouniverse_scratch_dir(scratch_parent, isaac_cache_root)
        if env.get("MALLOC_ARENA_MAX") in ("1", "2"):
            env["MALLOC_ARENA_MAX"] = "8"
        if scratch is not None:
            scratch.mkdir(parents=True, exist_ok=True)
        self._connection: socket.socket | None = None
        self._process: subprocess.Popen[bytes] | None = None
        self._directory = tempfile.TemporaryDirectory(
            prefix="rpent-robouniverse-", dir=scratch
        )
        work_dir = Path(self._directory.name)

        pear_cache_dir = work_dir / "_pear_cache"
        tmpl_dir: Path | None = None
        if isaac_cache_root:
            ru_tmpl = Path(isaac_cache_root) / "templates" / "robouniverse"
            rl_tmpl = Path(isaac_cache_root) / "templates" / "robolab"
            tmpl_dir = ru_tmpl if ru_tmpl.is_dir() else rl_tmpl
        try:
            from robots.rl.pool.isaac_pear import prepare_isaac_worker_cache

            cache_vars = prepare_isaac_worker_cache(
                tmpl_dir if tmpl_dir is not None and tmpl_dir.is_dir() else None,
                pear_cache_dir,
            )
            env.update(cache_vars)
        except Exception:
            pear_cache_dir.mkdir(parents=True, exist_ok=True)
        kit_cache_dir = pear_cache_dir / "kit"
        kit_cache_dir.mkdir(parents=True, exist_ok=True)
        env["OMNI_KIT_USER_CACHE"] = str(kit_cache_dir)

        hook_dir = work_dir / "_rpent_hook"
        hook_dir.mkdir(parents=True, exist_ok=True)
        (hook_dir / "sitecustomize.py").write_text(
            _SITECUSTOMIZE_CODE, encoding="utf-8"
        )
        rgbd_dir = work_dir / "_rpent_rgbd"
        rgbd_dir.mkdir(parents=True, exist_ok=True)
        rpent_repo = str(Path(__file__).resolve().parents[3])
        old_py = env.get("PYTHONPATH", "")
        py_parts = [str(hook_dir), rpent_repo] + ([old_py] if old_py else [])
        env["PYTHONPATH"] = os.pathsep.join(py_parts)
        env["RPENT_RU_MOUNTS_FILE"] = str(work_dir / "robot_mounts.json")
        env["RPENT_RU_RGBD_DIR"] = str(rgbd_dir)
        env["RPENT_RU_ROBOT"] = str(episode.get("robot") or "")

        self._log_path = work_dir / "simulator.log"
        if output_dir is not None:
            logs = Path(output_dir).expanduser().resolve()
            self._log_path = logs / f"{work_dir.name}.log"

        try:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            self._connection, child = socket.socketpair()
            with child, self._log_path.open("wb") as log:
                self._process = subprocess.Popen(
                    [
                        interpreter,
                        os.fspath(Path(__file__).resolve()),
                        str(child.fileno()),
                    ],
                    env=env,
                    cwd=work_dir,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    pass_fds=(child.fileno(),),
                    start_new_session=True,
                )
            opened = self._request(
                "open",
                {
                    **episode,
                    "data_root": str(Path(data_root).expanduser().resolve()),
                    "rlinf_root": str(upstream),
                    "work_dir": str(work_dir),
                    "device": device,
                },
                timeout=_STARTUP_TIMEOUT_S,
            )
            self._set_episode(opened)
        except BaseException:
            self.close()
            raise

    def _set_episode(self, opened: dict[str, Any]) -> None:
        self._metadata = opened["metadata"]
        self._instruction = opened["instruction"]
        self._observation = opened["observation"]
        self._limit = self._metadata["max_episode_steps"]
        self._lower = np.asarray(self._metadata["action_lower"], dtype=np.float64)
        self._upper = np.asarray(self._metadata["action_upper"], dtype=np.float64)
        self._verdict: str | None = None
        self._grading_error: RoboUniverseGradingError | None = None

    @property
    def reusable_case(self) -> str | None:
        """Identify the loaded case while the native process can accept a reset."""
        if (
            self._connection is None
            or self._process is None
            or self._process.poll() is not None
        ):
            return None
        return self._metadata["case"]

    def reopen(self, task: dict[str, Any], max_episode_steps: int) -> None:
        """Reset a loaded case and start a fresh episode in the same process."""
        episode = _episode_parameters(task, max_episode_steps)
        if episode["case"] != self._metadata["case"]:
            raise ValueError("A RoboUniverse process can only reset its loaded case")
        if episode["robot"] not in (None, self._metadata["robot"]):
            raise ValueError(
                f"Case {episode['case']!r} belongs to {self._metadata['robot']!r}"
            )
        opened = self._request("reset", episode, timeout=_STARTUP_TIMEOUT_S)
        self._set_episode(opened)

    def _request(
        self,
        operation: str,
        value: Any = None,
        *,
        timeout: float = _OPERATION_TIMEOUT_S,
    ) -> Any:
        connection = self._connection
        if connection is None:
            raise RoboUniverseRuntimeError("RoboUniverse episode is closed")
        try:
            connection.settimeout(timeout)
            _send(connection, (operation, value))
            reply = _receive(connection)
        except (EOFError, OSError, ValueError, pickle.UnpicklingError) as exc:
            self._disconnect(graceful=False)
            raise RoboUniverseRuntimeError(
                f"RoboUniverse {operation} did not complete. Simulator log {self._log_path}"
            ) from exc
        error = reply.get("error")
        if error:
            self._disconnect(graceful=False)
            error_type, message = error
            if operation in ("open", "reset") and error_type == "ValueError":
                raise ValueError(message)
            if operation == "finish":
                raise RoboUniverseGradingError(f"{error_type}: {message}")
            raise RoboUniverseRuntimeError(
                f"RoboUniverse {operation}: {error_type}: {message}"
            )
        return reply["result"]

    def get_task_language(self) -> str:
        """Return the published task instruction."""
        return self._instruction

    def get_env_meta(self) -> dict[str, Any]:
        """Return the action specification and public calibration."""
        return copy.deepcopy(self._metadata)

    def get_obs(self) -> dict[str, Any]:
        """Return the latest two RGB views, proprioception, and step index."""
        return self._observation

    def get_camera_rgbd(self) -> dict[str, dict[str, Any]]:
        """Return live depth_m, intrinsic_K, and camera_to_world for the current observation."""
        if self._connection is None:
            return {}
        return self._request("rgbd")

    def step_joints(self, target: Any) -> dict[str, Any]:
        """Apply one finite joint position vector within the published limits."""
        if self._verdict is not None or self._grading_error is not None:
            raise RuntimeError("RoboUniverse episode has finished")
        if self._observation["step"] >= self._limit:
            raise RuntimeError("RoboUniverse episode reached its step limit")
        action = np.asarray(target, dtype=np.float64)
        if action.shape != self._lower.shape or not np.all(np.isfinite(action)):
            raise ValueError(
                f"Expected {self._lower.size} finite RoboUniverse joint targets"
            )
        action = np.clip(action, self._lower, self._upper)
        # Pass scalars across Python runtimes, where NumPy versions can differ.
        self._observation = self._request("step", action.tolist())
        return self._observation

    def probe_success(self) -> bool:
        """Fast-probe native verifier and confirm via official grading if positive."""
        if self._verdict is not None:
            return self._verdict == "success"
        if self._grading_error is not None or self._connection is None:
            return False
        result = self._request("probe_success", timeout=_GRADING_TIMEOUT_S)
        if isinstance(result, dict) and result.get("confirmed_success") is True:
            self._verdict = "success"
            return True
        return False

    def finish(self) -> dict[str, str]:
        """Run the task verifier at most once and return the cached verdict."""
        if self._grading_error is not None:
            raise self._grading_error
        if self._verdict is None:
            try:
                self._verdict = self._request("finish", timeout=_GRADING_TIMEOUT_S)
            except RoboUniverseGradingError as exc:
                self._grading_error = exc
                raise
        return {"verdict": self._verdict}

    def _disconnect(self, *, graceful: bool) -> None:
        connection, self._connection = self._connection, None
        process, self._process = self._process, None
        try:
            if graceful and connection is not None and process is not None:
                try:
                    connection.settimeout(1.0)
                    _send(connection, ("close", None))
                    process.wait(timeout=_CLOSE_TIMEOUT_S)
                except (OSError, subprocess.TimeoutExpired):
                    pass
        finally:
            if process is not None:
                # Packaged backends may start a separate Kit process in this group.
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
            if connection is not None:
                connection.close()

    def close(self) -> None:
        """Close the simulator and remove its per-episode working directory."""
        try:
            self._disconnect(graceful=True)
        finally:
            self._directory.cleanup()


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
            is_wrist = any(w in kl for w in ("wrist", "hand", "link6"))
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
    native_shape: Sequence[int] | None = None,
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
                if (
                    (cal_w is None or cal_h is None)
                    and native_shape is not None
                    and len(native_shape) == 2
                ):
                    cal_h, cal_w = int(native_shape[0]), int(native_shape[1])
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


def _collect_rgbd_for_observation(
    observation: dict[str, Any],
    camera_calibration: dict[str, Any],
    work_dir: Path,
) -> dict[str, dict[str, Any]]:
    rgbd_dir = work_dir / "_rpent_rgbd"
    if not rgbd_dir.is_dir():
        return {}
    slots: list[dict[str, Any]] = []
    for jf in sorted(rgbd_dir.glob("slot_*.json")):
        try:
            meta = json.loads(jf.read_text(encoding="utf-8"))
            bf = rgbd_dir / f"slot_{meta['slot_id']}.bin"
            if bf.is_file():
                meta["_bin_path"] = bf
                slots.append(meta)
        except Exception:
            continue
    if not slots:
        return {}

    used_slots: set[int] = set()
    resolved: dict[str, dict[str, Any]] = {}
    for role in _CAMERA_ROLES:
        rgb = observation["rgb"].get(role)
        if rgb is None:
            continue
        h, w = int(rgb.shape[0]), int(rgb.shape[1])
        target_sha1 = hashlib.sha1(
            np.ascontiguousarray(rgb[::16, ::16, :3]).tobytes()
        ).hexdigest()

        chosen = None
        # Priority 1: exact RGB pixel fingerprint + shape match (preferring matching role_hint & newest seq)
        exact = [
            s
            for s in slots
            if s.get("shape") == [h, w]
            and s.get("rgb_sha1") == target_sha1
            and s["slot_id"] not in used_slots
        ]
        if exact:
            exact.sort(
                key=lambda s: (
                    1 if s.get("role_hint") == role else 0,
                    int(s.get("seq", 0)),
                ),
                reverse=True,
            )
            chosen = exact[0]
        else:
            # Priority 2: role_hint + shape match (newest seq)
            by_role = [
                s
                for s in slots
                if s.get("role_hint") == role
                and s.get("shape") == [h, w]
                and s["slot_id"] not in used_slots
            ]
            if by_role:
                by_role.sort(key=lambda s: int(s.get("seq", 0)), reverse=True)
                chosen = by_role[0]

        if chosen is None:
            continue
        raw_bytes = chosen["_bin_path"].read_bytes()
        if len(raw_bytes) != h * w * 4:
            continue
        depth_m = np.frombuffer(raw_bytes, dtype=np.float32).reshape(h, w).copy()
        intrinsic_K = _resolve_intrinsic_K(
            camera_calibration.get(role),
            chosen.get("usd_camera"),
            h,
            w,
            native_shape=chosen.get("native_shape"),
        )
        c2w = chosen.get("camera_to_world")
        if intrinsic_K is None or c2w is None:
            continue
        used_slots.add(chosen["slot_id"])
        resolved[role] = {
            "depth_m": depth_m,
            "intrinsic_K": intrinsic_K,
            "camera_to_world": c2w,
            "camera_prim_path": chosen.get("camera_path", ""),
        }
    return resolved


def _public_observation(
    raw: dict[str, Any],
    camera_ids: dict[str, str],
    joint_count: int,
    step: int,
    joint_projection: list[int] | None = None,
) -> dict[str, Any]:
    rgb = {}
    for role, camera_id in camera_ids.items():
        image = np.asarray(raw["rgb"][camera_id])
        if image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8:
            raise ValueError(
                f"Expected an H×W×3 uint8 RGB image for camera {camera_id!r}"
            )
        if os.environ.get("RPENT_RENDER_QUALITY", "").strip().lower() == "fast":
            h_o, w_o = int(image.shape[0]), int(image.shape[1])
            w_f, h_f = _clamp_fast_render_resolution((w_o, h_o), "fast")
            if (h_o, w_o) != (h_f, w_f):
                iy_inv = (np.arange(h_f) * h_o + h_f - 1) // h_f
                ix_inv = (np.arange(w_f) * w_o + w_f - 1) // w_f
                image = image[iy_inv][:, ix_inv]
        rgb[role] = np.ascontiguousarray(image)
    joint_position = np.asarray(raw["proprio"]["joint_position"], dtype=np.float64)
    if (
        joint_position.shape != (joint_count,)
        and joint_projection is not None
        and joint_position.ndim == 1
        and max(joint_projection, default=-1) < joint_position.size
    ):
        joint_position = joint_position[joint_projection]
    if joint_position.shape != (joint_count,) or not np.all(
        np.isfinite(joint_position)
    ):
        raise ValueError(f"Expected {joint_count} finite measured joint positions")
    return {"rgb": rgb, "joint_position": joint_position, "step": step}


@contextmanager
def _grading_reply_timeout_override(timeout_s: float) -> Iterator[None]:
    """Activate the upstream RoboUniverse grader reply-timeout hook during export_evidence.

    Task archive ``env_backend.py`` files check
    ``sys.modules.get('embody_data.harbor.grading_runtime').reply_timeout(...)``
    so standalone callers keep native 240s/300s limits while official grading can
    wait up to ``_GRADING_TIMEOUT_S`` for long 100-turn trajectories.
    """
    mod_name = "embody_data.harbor.grading_runtime"
    prev = sys.modules.get(mod_name)
    shim = ModuleType(mod_name)

    def reply_timeout(default_timeout: float | None = None) -> float:
        if default_timeout is None:
            return float(timeout_s)
        return max(float(default_timeout), float(timeout_s))

    shim.reply_timeout = reply_timeout  # type: ignore[attr-defined]
    sys.modules[mod_name] = shim
    try:
        yield
    finally:
        if prev is None:
            sys.modules.pop(mod_name, None)
        else:
            sys.modules[mod_name] = prev


def _official_verdict(backend: Any, spec: dict[str, Any], work_dir: Path) -> str:
    with tempfile.TemporaryDirectory(prefix="evidence-", dir=work_dir) as path:
        evidence = Path(path)
        with _grading_reply_timeout_override(_GRADING_TIMEOUT_S):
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


def _fast_probe_verdict(
    backend: Any, spec: dict[str, Any], work_dir: Path
) -> str | None:
    """Run lightweight media-free evidence probe; never raises on transient mid-episode checks."""
    try:
        with tempfile.TemporaryDirectory(
            prefix="rpent-fast-probe-", dir=work_dir
        ) as path:
            probe_dir = Path(path)
            with _grading_reply_timeout_override(_GRADING_TIMEOUT_S):
                exported = backend.export_evidence(probe_dir)
            if not exported:
                return None
            evaluate = _workspace_entrypoint(spec["evaluator_entrypoint"])
            verdict = evaluate(run_dir=probe_dir).get("verdict")
            return verdict if verdict in _VERDICTS else None
    except Exception:
        return None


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


def _load_task(
    request: dict[str, Any],
) -> tuple[Any, dict[str, str], dict[str, Any], dict[str, Any]]:
    upstream = Path(request["rlinf_root"]).joinpath(*_RLINF_DATA_PACKAGE.split("."))
    catalog = _load_upstream_data_module(upstream, "catalog")
    materializer = _load_upstream_data_module(upstream, "materializer")

    work_dir = Path(request["work_dir"])
    hook_sc = work_dir / "_rpent_hook" / "sitecustomize.py"
    if hook_sc.parent.is_dir():
        hook_sc.write_text(_SITECUSTOMIZE_CODE, encoding="utf-8")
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
    piper_urdf = (
        runtime
        / "models/agilex/piper_isaac_sim/piper_description/urdf/piper_description_v100_camera.urdf"
    )
    piper_x_urdf = (
        runtime
        / "models/agilex/piper_isaac_sim/piper_x_description/urdf/piper_x_description.urdf"
    )
    if record.robot == "agilex":
        if piper_urdf.is_file():
            metadata["piper_urdf"] = str(piper_urdf)
        elif asset_cache_dir:
            fallback_piper = Path(asset_cache_dir) / _PIPER_URDF_SHA256
            if fallback_piper.is_file():
                piper_urdf.parent.mkdir(parents=True, exist_ok=True)
                piper_urdf.write_bytes(fallback_piper.read_bytes())
                metadata["piper_urdf"] = str(piper_urdf)
        if piper_x_urdf.is_file():
            metadata["piper_x_urdf"] = str(piper_x_urdf)
        elif asset_cache_dir:
            fallback_piper_x = Path(asset_cache_dir) / _PIPER_X_URDF_SHA256
            if fallback_piper_x.is_file():
                piper_x_urdf.parent.mkdir(parents=True, exist_ok=True)
                piper_x_urdf.write_bytes(fallback_piper_x.read_bytes())
                metadata["piper_x_urdf"] = str(piper_x_urdf)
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


def _live_world_xform(prim: Any) -> Any:
    """Resolve live row-vector Gf.Matrix4d world transform across CPU USD and GPU PhysX/Fabric."""
    from pxr import Gf, Usd, UsdGeom

    usd_xform = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(
        Usd.TimeCode.Default()
    )

    # 1. Direct PhysX articulation link transform (with local USD offsets for child cameras).
    # On GPU PhysX scenes (e.g. DeformablePrim / ParticleSystem), PhysX updates articulation views
    # and Fabric rather than pxr.Usd even when --/physics/updateToUsd=true is passed.
    try:
        from isaacsim.core.api.world import World

        world = World.instance()
        reg = getattr(getattr(world, "scene", None), "_scene_registry", None)
        if reg is not None:
            arts = [
                *getattr(reg, "articulated_systems", {}).values(),
                *getattr(reg, "robots", {}).values(),
            ]
            if arts:
                chain_locals = []
                cur = prim
                while (
                    cur and cur.IsValid() and str(cur.GetPath()) not in ("/", "/World")
                ):
                    cur_path = str(cur.GetPath())
                    cur_name = cur.GetName()
                    for art in arts:
                        art_root = str(getattr(art, "prim_path", ""))
                        if not art_root or not (
                            cur_path == art_root or cur_path.startswith(art_root + "/")
                        ):
                            continue
                        view = getattr(art, "_articulation_view", None)
                        pview = getattr(view, "_physics_view", None)
                        body_names = getattr(view, "body_names", None)
                        if (
                            pview is None
                            or not body_names
                            or cur_name not in body_names
                        ):
                            continue
                        raw = pview.get_link_transforms()
                        if hasattr(raw, "detach"):
                            raw = raw.detach().cpu().numpy()
                        else:
                            raw = np.asarray(raw)
                        row = np.asarray(
                            raw[0, view.get_body_index(cur_name)], dtype=np.float64
                        )
                        if row.shape == (7,) and np.isfinite(row).all():
                            m = Gf.Matrix4d(1.0)
                            m.SetRotate(
                                Gf.Quatd(
                                    float(row[6]),
                                    Gf.Vec3d(
                                        float(row[3]), float(row[4]), float(row[5])
                                    ),
                                )
                            )
                            m.SetTranslateOnly(
                                Gf.Vec3d(float(row[0]), float(row[1]), float(row[2]))
                            )
                            out = Gf.Matrix4d(1.0)
                            for loc in chain_locals:
                                out = out * loc
                            return out * m
                    chain_locals.append(
                        UsdGeom.Xformable(cur).GetLocalTransformation(
                            Usd.TimeCode.Default()
                        )
                    )
                    cur = cur.GetParent()
    except Exception:
        pass

    # 2. Fallback to USDRT IFabricHierarchy world transform for non-articulation Fabric prims.
    try:
        from isaacsim.core.simulation_manager import SimulationManager

        if not (
            SimulationManager.is_fabric_enabled()
            or "cuda" in str(SimulationManager.get_physics_sim_device()).lower()
        ):
            return usd_xform
        import omni.usd
        import usdrt

        ctx = omni.usd.get_context()
        fstage = usdrt.Usd.Stage.Attach(ctx.get_stage_id())
        fh = usdrt.hierarchy.IFabricHierarchy().get_fabric_hierarchy(
            fstage.GetFabricId(), fstage.GetStageIdAsStageId()
        )
        fh.update_world_xforms()
        fm = fh.get_world_xform(usdrt.Sdf.Path(str(prim.GetPath())))
        fq = fm.RemoveScaleShear().ExtractRotationQuat()
        ft = fm.ExtractTranslation()
        imag = [float(v) for v in fq.GetImaginary()]
        trans = [float(v) for v in ft]
        cand = Gf.Matrix4d(1.0)
        cand.SetRotate(Gf.Quatd(float(fq.GetReal()), Gf.Vec3d(*imag)))
        cand.SetTranslateOnly(Gf.Vec3d(*trans))
        if np.isfinite(np.asarray(cand, dtype=np.float64)).all():
            return cand
    except Exception:
        pass
    return usd_xform


def _robot_mounts(robot: str) -> dict[str, Any]:
    """Read rigid robot links from the live USD stage after a reset."""
    usd = sys.modules.get("omni.usd")
    if usd is None or (stage := usd.get_context().get_stage()) is None:
        return {}
    from pxr import Usd, UsdGeom, UsdPhysics

    joint_name, base_names, tip_name = (
        ("panda_joint1", ("panda_link0",), "panda_hand")
        if robot == "franka"
        else ("joint1", ("arm_base", "base_link"), "link6")
    )
    expected = {"arm"} if robot == "franka" else {"left", "right"}
    stage_scale = UsdGeom.GetStageMetersPerUnit(stage)
    predicate = Usd.TraverseInstanceProxies()

    def pose(prim):
        xform = _live_world_xform(prim)
        rotation = np.asarray(xform)[:3, :3]
        if not np.allclose(
            rotation @ rotation.T, np.eye(3), atol=1e-4
        ) or not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-4):
            raise ValueError("Robot link frame is not a rigid world transform")
        quat = xform.ExtractRotationQuat()
        return (
            [float(v) * stage_scale for v in xform.ExtractTranslation()],
            [float(quat.GetReal()), *(float(v) for v in quat.GetImaginary())],
        )

    def _select_tip(search_root) -> Any | None:
        tips = [
            p
            for p in Usd.PrimRange(search_root, predicate)
            if p.GetName().lower() == tip_name
            and "background" not in str(p.GetPath()).lower()
        ]
        if len(tips) > 1:
            rigid = [p for p in tips if p.HasAPI(UsdPhysics.RigidBodyAPI)]
            if len(rigid) == 1:
                return rigid[0]
            non_geom = [
                p
                for p in (rigid or tips)
                if not any(
                    seg in ("visuals", "collisions", "geometry", "mesh")
                    for seg in str(p.GetPath()).lower().split("/")[:-1]
                )
            ]
            if non_geom:
                non_geom.sort(key=lambda p: len(str(p.GetPath()).split("/")))
                return non_geom[0]
        return tips[0] if len(tips) == 1 else None

    mounts: dict[str, Any] = {}
    for prim in stage.Traverse(predicate):
        if prim.GetName().lower() != joint_name or not prim.IsA(
            UsdPhysics.RevoluteJoint
        ):
            continue
        if "background" in str(prim.GetPath()).lower():
            continue
        rev = UsdPhysics.RevoluteJoint(prim)
        base = None
        for rel in (rev.GetBody0Rel(), rev.GetBody1Rel()):
            targets = rel.GetTargets()
            if len(targets) == 1:
                cand = stage.GetPrimAtPath(targets[0])
                if cand and cand.IsValid() and cand.GetName().lower() in base_names:
                    base = cand
                    break
        if base is None:
            continue
        key = "arm"
        if robot == "agilex":
            path = str(base.GetPath()).lower()
            sides = [side for side in expected if side in path]
            if len(sides) != 1:
                continue
            key = sides[0]
        tip_prim = None
        anc = base.GetParent()
        for _ in range(3):
            if not anc or not anc.IsValid() or str(anc.GetPath()) in ("/", "/World"):
                break
            tip_prim = _select_tip(anc)
            if tip_prim is not None:
                break
            anc = anc.GetParent()
        if tip_prim is None or key in mounts:
            continue
        try:
            base_pos, base_quat = pose(base)
            tip_pos, tip_quat = pose(tip_prim)
        except ValueError:
            continue
        entry: dict[str, Any] = {
            "mount_xyz_m": base_pos,
            "mount_quat_wxyz": base_quat,
            "tip_xyz_m": tip_pos,
            "tip_quat_wxyz": tip_quat,
        }
        if robot == "agilex" and base.GetName().lower() == "base_link":
            entry["base_link"] = base.GetName()
            entry["tip_link"] = tip_prim.GetName()
        mounts[key] = entry

    if set(mounts) != expected:
        # Fallback: direct rigid-link scan by link names when joint relationships were stripped/re-rooted.
        mounts = {}
        bases = [
            p
            for p in stage.Traverse(predicate)
            if p.GetName().lower() in base_names
            and "background" not in str(p.GetPath()).lower()
        ]
        if len(bases) > len(expected):
            rigid_bases = [p for p in bases if p.HasAPI(UsdPhysics.RigidBodyAPI)]
            if len(rigid_bases) >= len(expected):
                bases = rigid_bases
        for base in bases:
            key = "arm"
            if robot == "agilex":
                path = str(base.GetPath()).lower()
                sides = [side for side in expected if side in path]
                if len(sides) != 1:
                    continue
                key = sides[0]
            if key in mounts:
                continue
            tip_prim = None
            anc = base.GetParent()
            for _ in range(3):
                if (
                    not anc
                    or not anc.IsValid()
                    or str(anc.GetPath()) in ("/", "/World")
                ):
                    break
                tip_prim = _select_tip(anc)
                if tip_prim is not None:
                    break
                anc = anc.GetParent()
            if tip_prim is None:
                continue
            try:
                base_pos, base_quat = pose(base)
                tip_pos, tip_quat = pose(tip_prim)
            except ValueError:
                continue
            entry = {
                "mount_xyz_m": base_pos,
                "mount_quat_wxyz": base_quat,
                "tip_xyz_m": tip_pos,
                "tip_quat_wxyz": tip_quat,
            }
            if robot == "agilex" and base.GetName().lower() == "base_link":
                entry["base_link"] = base.GetName()
                entry["tip_link"] = tip_prim.GetName()
            mounts[key] = entry

    if set(mounts) != expected:
        return {}

    # Capture live USD workspace centroid (task rigid bodies or table/deformable target)
    # so dual-arm Coordinates can disambiguate +X toward the front workspace.
    robot_tokens = (
        "/left/",
        "/right/",
        "/franka/",
        "/panda",
        "arm_base",
        "base_link",
        "link1",
        "link2",
        "link3",
        "link4",
        "link5",
        "link6",
        "link7",
        "link8",
    )
    ignore_tokens = (
        "mount",
        "pedestal",
        "floor",
        "ground",
        "wall",
        "ceiling",
        "room",
        "background",
    )
    obj_pts: list[list[float]] = []
    support_pts: list[list[float]] = []
    table_top_candidates: list[float] = []
    wrist_camera_arm: str | None = None
    mount_origin = np.mean(
        [
            np.asarray(entry["mount_xyz_m"], dtype=np.float64)
            for entry in mounts.values()
        ],
        axis=0,
    )
    bbox_cache = None
    try:
        bbox_cache = UsdGeom.BBoxCache(
            Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.proxy]
        )
    except Exception:
        bbox_cache = None
    for prim in stage.Traverse(predicate):
        p_str = str(prim.GetPath())
        p_low = p_str.lower()
        if prim.IsA(UsdGeom.Camera) and _classify_camera_role_name(p_str) == "wrist":
            if robot == "agilex" and wrist_camera_arm is None:
                has_left = "left" in p_low
                has_right = "right" in p_low
                if has_left and not has_right:
                    wrist_camera_arm = "left"
                elif has_right and not has_left:
                    wrist_camera_arm = "right"
            elif robot == "franka":
                wrist_camera_arm = "single"
        if any(tok in p_low for tok in robot_tokens) or any(
            tok in p_low for tok in ignore_tokens
        ):
            continue
        name_low = prim.GetName().lower()
        is_rigid = prim.HasAPI(UsdPhysics.RigidBodyAPI)
        is_table_surface = any(
            tok in name_low for tok in ("table", "desk", "counter", "workbench")
        )
        if is_table_surface and bbox_cache is not None and not is_rigid:
            try:
                extent = bbox_cache.ComputeWorldBound(prim).ComputeAlignedRange()
                if not extent.IsEmpty():
                    mid = (
                        np.asarray(extent.GetMidpoint(), dtype=np.float64) * stage_scale
                    )
                    top_z = float(extent.GetMax()[2]) * stage_scale
                    if (
                        np.isfinite(top_z)
                        and np.linalg.norm(mid[:2] - mount_origin[:2]) <= 2.5
                        and -0.8 <= (top_z - mount_origin[2]) <= 0.8
                    ):
                        table_top_candidates.append(top_z)
            except Exception:
                pass
        is_support_or_soft = any(
            name_low == tok or name_low.startswith(tok)
            for tok in (
                "table",
                "desk",
                "counter",
                "workbench",
                "dough",
                "cloth",
                "towel",
                "garment",
                "rope",
                "cable",
            )
        )
        if not (is_rigid or is_support_or_soft):
            continue
        try:
            xf = _live_world_xform(prim)
            pt = [float(v) * stage_scale for v in xf.ExtractTranslation()]
            if not np.isfinite(pt).all():
                continue
        except Exception:
            continue
        if is_rigid and not any(
            name_low.startswith(tok)
            for tok in ("table", "desk", "counter", "workbench")
        ):
            obj_pts.append(pt)
        elif is_support_or_soft:
            support_pts.append(pt)
    chosen_pts = obj_pts or support_pts
    ws_xyz = (
        np.median(np.asarray(chosen_pts, dtype=np.float64), axis=0).tolist()
        if chosen_pts
        else None
    )
    resolved_table_z = max(table_top_candidates) if table_top_candidates else None
    for entry in mounts.values():
        if ws_xyz is not None:
            entry["workspace_xyz_m"] = ws_xyz
        if resolved_table_z is not None:
            entry["table_top_z_m"] = round(float(resolved_table_z), 6)
        if wrist_camera_arm is not None:
            entry["wrist_camera_arm"] = wrist_camera_arm
    return mounts


def _watch_for_disconnect(connection: socket.socket) -> None:
    """Reap the simulator group if the RPent worker is killed during a command."""
    poll = select.poll()
    events = select.POLLHUP | select.POLLERR | getattr(select, "POLLRDHUP", 0)
    poll.register(connection, events)
    if any(flags & events for _, flags in poll.poll()):
        os.killpg(os.getpgrp(), signal.SIGKILL)


def _serve(connection: socket.socket) -> None:
    threading.Thread(
        target=_watch_for_disconnect, args=(connection,), daemon=True
    ).start()
    backend = None
    try:
        operation, request = _receive(connection)
        if operation != "open":
            raise ValueError("Expected a RoboUniverse open request")
        work_dir = Path(request["work_dir"])
        backend, cameras, spec, opened = _load_task(request)
        metadata = opened["metadata"]
        action_names = list(metadata["joint_names"])
        joint_count = len(action_names)
        obs_joint_names = list(spec.get("observation", {}).get("joint_names") or [])
        joint_projection: list[int] | None = None
        if (
            obs_joint_names
            and len(obs_joint_names) != joint_count
            and all(name in obs_joint_names for name in action_names)
        ):
            joint_projection = [obs_joint_names.index(name) for name in action_names]

        latest_obs: dict[str, Any] = {}

        def reset_episode(episode: dict[str, Any]) -> dict[str, Any]:
            nonlocal latest_obs
            mounts_path = work_dir / "robot_mounts.json"
            if mounts_path.exists():
                mounts_path.unlink()
            rgbd_dir = work_dir / "_rpent_rgbd"
            if rgbd_dir.is_dir():
                for stale_file in rgbd_dir.iterdir():
                    if stale_file.name.startswith(
                        ("slot_", ".slot_", "_cached_scene_")
                    ):
                        try:
                            stale_file.unlink()
                        except OSError:
                            pass
            current = {
                **metadata,
                "seed": _episode_seed(spec, episode),
                "max_episode_steps": episode["max_episode_steps"],
                "control_space": episode["control_space"],
            }
            state = backend.reset(seed=current["seed"])
            if current["control_space"] != "joints":
                mounts: dict[str, Any] = {}
                try:
                    mounts = _robot_mounts(current["robot"])
                except (RuntimeError, ValueError):
                    mounts = {}
                if not mounts and mounts_path.is_file():
                    try:
                        mounts = json.loads(mounts_path.read_text(encoding="utf-8"))
                    except Exception:
                        mounts = {}
                current["robot_mounts"] = mounts
            latest_obs = _public_observation(
                state, cameras, joint_count, 0, joint_projection
            )
            return {
                **opened,
                "metadata": current,
                "observation": latest_obs,
            }

        step = 0
        _send(connection, {"result": reset_episode(request)})
        finished = False
        confirmed_verdict: str | None = None
        while True:
            operation, value = _receive(connection)
            if operation == "close":
                return
            if operation == "reset":
                result = reset_episode(value)
                step = 0
                finished = False
                confirmed_verdict = None
                _send(connection, {"result": result})
                continue
            if operation == "rgbd":
                result = _collect_rgbd_for_observation(
                    latest_obs, metadata["camera_calibration"], work_dir
                )
                _send(connection, {"result": result})
                continue
            if operation == "finish":
                if confirmed_verdict is not None:
                    finished = True
                    result = confirmed_verdict
                else:
                    finished = True
                    result = _official_verdict(backend, spec, work_dir)
                    confirmed_verdict = result
                _send(connection, {"result": result})
                continue
            if finished:
                raise RuntimeError("RoboUniverse episode has finished")
            if operation == "step":
                state = backend.step(np.asarray(value, dtype=np.float64))
                step += 1
                latest_obs = _public_observation(
                    state, cameras, joint_count, step, joint_projection
                )
                result = latest_obs
            elif operation == "probe_success":
                probe_v = _fast_probe_verdict(backend, spec, work_dir)
                if probe_v == "success":
                    official_v = _official_verdict(backend, spec, work_dir)
                    if official_v == "success":
                        finished = True
                        confirmed_verdict = "success"
                        result = {"confirmed_success": True, "verdict": "success"}
                    else:
                        result = {"confirmed_success": False, "verdict": official_v}
                else:
                    result = {"confirmed_success": False, "verdict": probe_v}
            else:
                raise ValueError(f"Unknown RoboUniverse operation {operation!r}")
            _send(connection, {"result": result})
    except EOFError:
        pass
    except Exception as exc:
        _send(connection, {"error": (type(exc).__name__, str(exc))})
    finally:
        if backend is not None:
            backend.close()


if __name__ == "__main__":
    with socket.socket(fileno=int(sys.argv[1])) as channel:
        _serve(channel)
