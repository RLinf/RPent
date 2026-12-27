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

"""Five-primitive VLABench Toolkit backed by RPent EnvState and shared Lento helpers."""

from __future__ import annotations

import math
import threading
import time
import uuid
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated, Any, Literal

import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field
from scipy.spatial.transform import Rotation

from components.sim.vlabench.contracts import VLABENCH_CAMERA_NAMES
from components.tools.lento import state_format as sf
from components.tools.lento.semantic_map import SemanticMap, format_semantic_map_view
from rpent.dashboard.events import DashboardEventSink
from rpent.session import EnvState, StepRecord
from rpent.stateless.contracts import DEFAULT_MAX_DATA_BYTES
from rpent.tools import Toolkit, ToolResult, tool
from rpent.tools.move_to.gripper_symmetry import (
    canonicalize_parallel_jaw_goal,
    min_parallel_jaw_orientation_error_rad,
)
from rpent.tools.toolkit import ToolCancelled, ToolLimitExceeded
from rpent.utils.logging import get_logger, get_output_dir

_FRANKA_WRIST_JOINT_INDEX = 6
_FRANKA_WRIST_LIMITS_RAD = (-2.8973, 2.8973)
_VLABENCH_OPEN_FINGER_M = 0.032

logger = get_logger("vlabench_toolkit")
LENTO_AVAILABLE_PRIMITIVES = [
    "move_pose",
    "move_delta",
    "set_gripper",
    "ground",
    "finish",
]
LENTO_NO_GROUND_PRIMITIVES = ["move_pose", "move_delta", "set_gripper", "finish"]
_NON_CLEAN = frozenset({"execution_state_unknown", "cancelled"})
_UNK_MSG = "Previous infrastructure error left physical state unknown."
_UNK_ERR = (
    "previous infrastructure error left physical state unknown; no action executed"
)
DEFAULT_MOVE_POSE_MAX_STEPS, DEFAULT_MOVE_POSE_STEP_CLIP = 180, 0.025
DEFAULT_MOVE_POSE_TOL, DEFAULT_ORI_TOL, DEFAULT_IMAGE_SIZE = 0.012, 0.05, 960
DEFAULT_MOVE_DELTA_MAX_STEPS, DEFAULT_MOVE_DELTA_STEP_CLIP = 150, 0.008
DEFAULT_MOVE_DELTA_TOL = 0.008
DEFAULT_SET_GRIPPER_STEPS = 20
DEFAULT_PLANNER_CAMERA_SIZES: dict[str, int] = {
    "agentview": 960,
    "wrist": 768,
    "left": 512,
    "right": 512,
}

PosFloat = Annotated[float, Field(gt=0, allow_inf_nan=False)]
Vec3 = Annotated[list[sf.FiniteFloat], Field(min_length=3, max_length=3)]
Quat4 = Annotated[list[sf.FiniteFloat], Field(min_length=4, max_length=4)]
CameraName = Literal["agentview", "left", "right", "wrist"]
ArmName = Literal["right"]
MaxSteps = Annotated[int, Field(gt=0, le=1000, strict=True)]
GripFloat = Annotated[float, Field(ge=-1, le=1, allow_inf_nan=False)]
GripCommand = GripFloat | Literal["hold"]


class VLABenchMolmoTarget(BaseModel):
    """Molmo-grounded visible surface target."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    query: Annotated[str, Field(min_length=1)] = Field(
        description="Precise visual description of the visible target surface point."
    )
    camera: CameraName = "agentview"
    offset_xyz: Vec3 = Field(default_factory=lambda: [0.0, 0.0, 0.0])


def _unk(summary: str = _UNK_MSG) -> dict[str, Any]:
    return sf.format_terminal_record(
        stop_reason="execution_state_unknown", status="failure", summary=summary
    )


def _backproject_grid(depth: np.ndarray, k: np.ndarray, wfc: np.ndarray) -> np.ndarray:
    h, w = depth.shape
    uu, vv = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    ok = np.isfinite(depth) & (depth > 0)
    z = np.where(ok, depth.astype(float), np.nan)
    x, y = (uu - k[0, 2]) * z / k[0, 0], (vv - k[1, 2]) * z / k[1, 1]
    world = np.stack([x, y, z], -1) @ wfc[:3, :3].T + wfc[:3, 3]
    world[~ok] = np.nan
    return world


def _prepare_cameras(raw: Any, cams: tuple[str, ...], sz: int) -> tuple[dict, dict]:
    by_name = {e["camera"]: e for e in raw}
    arrays, rgbs = {}, {}
    bi, nn = Image.Resampling.BILINEAR, Image.Resampling.NEAREST
    for c in cams:
        e = by_name.get(c)
        if not e or e.get("depth_encoding") != "metric_top_down":
            raise RuntimeError(f"invalid or missing VLABench camera {c!r}")
        cal = e["calibration"]
        rgb = np.ascontiguousarray(np.asarray(e["rgb_top_down"], np.uint8))
        depth = np.ascontiguousarray(np.asarray(e["depth_meters"], np.float32))
        k = np.ascontiguousarray(np.asarray(cal["intrinsic_K"], float))
        wfc = np.ascontiguousarray(np.asarray(cal["extrinsic_cam2world"], float))
        if not (np.isfinite(k).all() and min(k[0, 0], k[1, 1]) > 0):
            raise RuntimeError(f"invalid calibration for camera {c!r}")
        if not np.isfinite(wfc).all():
            raise RuntimeError(f"invalid calibration for camera {c!r}")
        h, w = rgb.shape[:2]
        if (h, w) != (sz, sz):
            rgb = np.ascontiguousarray(Image.fromarray(rgb).resize((sz, sz), bi))
            depth = np.ascontiguousarray(Image.fromarray(depth).resize((sz, sz), nn))
            k = k.copy()
            k[0, [0, 2]] *= sz / float(w)
            k[1, [1, 2]] *= sz / float(h)
        arrays[c] = {
            "rgb": rgb,
            "depth": depth,
            "intrinsics": k,
            "world_from_camera": wfc,
        }
        rgbs[c] = rgb
    return arrays, rgbs


def format_robot_state(
    model: dict[str, Any], *, control_steps: int | None = None
) -> dict[str, Any]:
    """Format raw VLABench Franka model state into the model-visible robot dict."""
    pose = np.asarray(model["world_from_eef"], float)
    if pose.shape != (4, 4) or not np.isfinite(pose).all():
        raise ValueError(f"invalid world_from_eef matrix shape {pose.shape}")
    rc = model.get("contacts")
    if isinstance(rc, dict) and isinstance(rc.get("contacts"), dict):
        contact: dict[str, Any] = {
            "available": True,
            "schema_version": str(rc.get("schema_version") or "rpent.pad_contacts.v1"),
            "contacts": rc["contacts"],
            "control_steps": rc.get("control_steps"),
            "arm_contacts": rc.get("arm_contacts", []),
            "scope": (
                "anonymized finger-pad force contacts and non-finger arm obstacles; "
                "opaque per-episode tokens, not a holding certificate"
            ),
        }
    elif isinstance(rc, dict):
        contact = {
            "available": True,
            "finger_contacts": rc.get("finger_contacts", []),
            "arm_contacts": rc.get("arm_contacts", []),
            "scope": "raw MuJoCo robot-environment contacts; not a holding certificate",
        }
    else:
        contact = {
            "available": False,
            "reason": "VLABench finger-pad contact telemetry unavailable",
        }
    st = int(control_steps) if control_steps is not None else model.get("control_steps")
    out: dict[str, Any] = {
        "eef_position_world_m": pose[:3, 3].tolist(),
        "eef_quaternion_xyzw": Rotation.from_matrix(pose[:3, :3]).as_quat().tolist(),
        "gripper_qpos_m": np.asarray(model["gripper_qpos"], float).tolist(),
        "contact": contact,
        "control_steps": st,
        "arm_qpos": np.asarray(model["arm_qpos"], float).tolist(),
    }
    if model.get("gripper_target") is not None:
        out["gripper_target_m"] = np.asarray(model["gripper_target"], float).tolist()
    return out


class VLABenchToolkit(Toolkit):
    """VLABench Toolkit exposing 5 primitives + data.* + observe over RPent EnvState."""

    _act_tool_names = frozenset(LENTO_AVAILABLE_PRIMITIVES)

    def __init__(
        self,
        *,
        runtime_kwargs: dict[str, Any],
        dashboard_events: DashboardEventSink,
        pointing_mode: Literal["molmo", "none"] = "molmo",
        image_size: int = DEFAULT_IMAGE_SIZE,
        planner_camera_sizes: dict[str, int] | None = None,
        max_data_bytes: int | None = None,
        state_output_dir: Path | str | None = None,
        mode: str = "evaluation",
    ) -> None:
        if mode != "evaluation":
            raise ValueError(f"VLABench supports evaluation only, got mode={mode!r}")
        if pointing_mode not in {"molmo", "none"}:
            raise ValueError(f"unsupported pointing_mode: {pointing_mode!r}")
        if pointing_mode == "molmo" and runtime_kwargs.get("molmo_client") is None:
            raise ValueError("pointing_mode='molmo' requires a molmo_client")

        self._lock = threading.RLock()
        self._mode, self._size = pointing_mode, image_size
        self._planner_sizes = dict(
            DEFAULT_PLANNER_CAMERA_SIZES
            if planner_camera_sizes is None
            else planner_camera_sizes
        )
        self._cams, self._env = VLABENCH_CAMERA_NAMES, runtime_kwargs["env"]
        self._molmo = runtime_kwargs.get("molmo_client")
        fn = getattr(self._env, "get_task_language", None)
        self._lang = str(fn() or "") if callable(fn) else ""
        self._ep_id = f"sim_{uuid.uuid4().hex}"
        eff_max_bytes = (
            max_data_bytes
            if max_data_bytes is not None
            else (1024 * 1024 * 1024 if image_size > 512 else DEFAULT_MAX_DATA_BYTES)
        )
        self._refs = sf.StepArtifactRefs(max_bytes=eff_max_bytes)
        self._meas: list[dict[str, Any]] = []
        self._acts = self._native_acts = 0
        self._closed = self._solved = self._dirty = self._map_pending = False
        self._stop = self._unclean = self._int_err = None
        self._map_err: str | None = None
        self._term: dict[str, Any] | None = None
        self._last_ts: dict[str, Any] | None = None
        self._frame_pngs: list[bytes] | None = None
        self._frame_metas: list[dict[str, Any]] = []
        sfe = runtime_kwargs.get("semantic_map_frontend")
        self._smap = SemanticMap(sfe) if sfe else None
        es = EnvState(Path(state_output_dir or get_output_dir()))
        super().__init__(
            dashboard_events=dashboard_events,
            state=es,
            memory=None,
            action_model_available=False,
        )
        init = self._commit(self._fetch(), {"action": "init"}, {})
        self._pub_step, self._obs_id = init.step_idx, init.state["observation_id"]
        self._refs.refs_for_step(init, self._cams)
        if self._smap is not None:
            self._refresh_map(init)
        molmo = pointing_mode == "molmo"
        pose = self._move_pose_molmo if molmo else self._move_pose_direct
        tools = [pose, self.move_delta, self.set_gripper]
        if molmo:
            tools.append(self._ground_molmo)
        for t in (*tools, self.finish, self.data_state, self.data_read, self.observe):
            self.add_tool(t)

    def _register_common_tools(self) -> None:
        return

    @property
    def max_data_bytes(self) -> int:
        return self._refs.max_bytes

    @property
    def is_state_unknown(self) -> bool:
        return self._stop == "execution_state_unknown"

    def _publish_step(self, record: StepRecord) -> None:
        if record.step_idx > self._pub_step:
            super()._publish_step(record)
            self._pub_step = record.step_idx

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> ToolResult:
        """Intercept forbidden args, delegate to ``Toolkit.execute_tool``, and lock on uncertainty."""
        is_act = name in self._act_tool_names and name in self._tools
        if is_act and self._closed:
            return sf.cancelled_result(RuntimeError("Toolkit is closed."))
        bad = None
        if is_act and name == "move_pose":
            if self._mode == "molmo" and "xyz" in input_dict:
                bad = sf.MOLMO_DIRECT_XYZ_ERROR
            elif self._mode == "none" and "target" in input_dict:
                bad = "grounding is disabled; move_pose.target is not available"
        if bad is None:
            try:
                res = super().execute_tool(name, input_dict)
            except BaseException as exc:
                if is_act:
                    self._lock_unknown(str(exc))
                raise
            err_k = f"bad arguments for {name}"
            d = res.data
            if (
                is_act
                and not res.execution_uncertain
                and d.get("error") == err_k
                and "errors" in d
            ):
                bad = f"{err_k}: {d['errors']}"
        if bad is not None:
            try:
                with self.tool_operation(readonly=True), self._lock:
                    res = self._arg_error(bad)
            except ToolLimitExceeded as exc:
                res = ToolResult(data={"error": str(exc), "code": "tool_limit"})
            except ToolCancelled as exc:
                res = sf.cancelled_result(exc)
        if res.execution_uncertain:
            r = res.data.get("result") or {}
            msg = res.data.get("summary") or r.get("error") or res.data.get("error")
            self._lock_unknown(str(msg or "Execution left physical state unknown."))
        return res

    def refresh_observation_for_replan(self) -> bool:
        try:
            return not self.refresh_observation().data.get("_skipped")
        except ToolCancelled:
            return False

    def _fetch(self) -> dict[str, Any]:
        snap = self._env.sensor_snapshot(
            cameras=list(self._cams), height=self._size, width=self._size
        )
        self._ep_id = ep = str(snap.get("episode_id") or self._ep_id)
        oid = str(snap.get("observation_id") or f"sensor_{uuid.uuid4().hex}")
        arrays, rgbs = _prepare_cameras(snap["cameras"], self._cams, self._size)
        raw_ep = snap.get("episode_status")
        ep_st = dict(raw_ep) if isinstance(raw_ep, dict) else None
        model = dict(snap["robot"]["model"])
        steps = model.get("control_steps")
        steps = (
            int(steps)
            if steps is not None
            else (int(ep_st["step"]) if ep_st and "step" in ep_st else None)
        )
        st = {
            "episode_id": ep,
            "observation_id": oid,
            "robot": format_robot_state(model, control_steps=steps),
            "episode_status": ep_st,
        }
        return {"state": st, "arrays": arrays, "rgbs": rgbs}

    def _commit(
        self,
        fetched: dict[str, Any],
        cmd: dict[str, Any],
        res: dict[str, Any],
        dt: float | None = None,
    ) -> StepRecord:
        with self._lock:
            term = bool(getattr(self._env, "terminated", False) or self._solved)
            trunc = bool(getattr(self._env, "truncated", False))
            el = None if dt is None else round(dt, 4)
            with self.state.record_step(
                state=fetched["state"],
                command=cmd,
                result=res,
                elapsed_s=el,
                terminated=term,
                truncated=trunc,
                extras={"task_language": self._lang},
            ) as step:
                for c, rgb in fetched["rgbs"].items():
                    if self.state.save(f"{c}_rgb.png", rgb) is None:
                        raise OSError(f"failed to save {c}_rgb.png")
            rec = self.state.get(step)
            self._refs.put_step(step, fetched["arrays"])
            self._frame_rec, self._frame_rgbs = rec, fetched["rgbs"]
            self._frame_pngs: list[bytes] | None = None
            return rec

    def snapshot_observation_images(self) -> tuple[list[dict[str, Any]], list[bytes]]:
        with self._lock:
            oid = self._frame_rec.state["observation_id"]
            if self._frame_pngs is None:
                pngs: list[bytes] = []
                metas: list[dict[str, Any]] = []
                for c, img in self._frame_rgbs.items():
                    h, w = img.shape[:2]
                    tgt = self._planner_sizes.get(c)
                    if tgt is not None and 0 < int(tgt) < max(h, w):
                        sz = int(tgt)
                        if h == w:
                            new_w = new_h = sz
                        elif w >= h:
                            new_w, new_h = sz, max(1, round(h * sz / w))
                        else:
                            new_w, new_h = max(1, round(w * sz / h)), sz
                        out_img = np.ascontiguousarray(
                            Image.fromarray(img).resize(
                                (new_w, new_h), Image.Resampling.LANCZOS
                            )
                        )
                    else:
                        out_img = img
                    pngs.append(sf.encode_png_bytes(out_img))
                    metas.append(
                        {
                            "camera": c,
                            "observation_id": oid,
                            "width": int(out_img.shape[1]),
                            "height": int(out_img.shape[0]),
                            "label": f"Current camera: {c}",
                        }
                    )
                self._frame_pngs = pngs
                self._frame_metas = metas
            return deepcopy(self._frame_metas), list(self._frame_pngs)

    def _refresh_map(self, rec: StepRecord, res: dict[str, Any] | None = None) -> None:
        if self._smap is None:
            return
        self._map_pending = False
        try:
            st, s, ref = rec.state, rec.step_idx, self._refs.get_array
            oid, eid = st["observation_id"], st["episode_id"]
            frames = []
            for c in self._cams:
                d, k, w, rgb = (
                    ref(s, c, m)
                    for m in ("depth", "intrinsics", "world_from_camera", "rgb")
                )
                frames.append(
                    SimpleNamespace(
                        camera=c,
                        observation_id=oid,
                        episode_id=eid,
                        rgb=rgb,
                        depth_meters=d,
                        intrinsics=k,
                        world_from_camera=w,
                        world_xyz=_backproject_grid(d, k, w),
                    )
                )
            batch = SimpleNamespace(
                observation_id=oid, episode_id=eid, frames=frames, capture_s=0.0
            )
            self._smap.refresh(batch)
            self._map_err = None
            if res is not None:
                res["semantic_refresh_s"] = self._smap.last_timing["refresh_s"]
        except Exception as exc:
            self._map_err = f"{type(exc).__name__}: {exc}"
            if res is not None:
                res["map_error"] = self._map_err
            logger.warning("semantic map refresh failed: %s", exc)

    def _query_ts(self) -> dict[str, Any]:
        self._last_ts = ts = dict(self._env.task_status())
        self._solved = self._solved or ts.get("task_success") is True
        return ts

    def _flags(
        self, ts: dict[str, Any] | None, *, vis: bool = False
    ) -> tuple[bool, bool, bool]:
        if ts is None:
            e = self._env
            return (
                bool(getattr(e, "terminated", False)),
                bool(getattr(e, "truncated", False)),
                False,
            )
        k = "episode_terminated" if vis and "episode_terminated" in ts else "terminated"
        term, trunc, b = (
            bool(ts.get(k)),
            bool(ts.get("truncated")),
            ts.get("episode_status"),
        )
        exh = bool(trunc and isinstance(b, dict) and b.get("remaining_steps") == 0)
        return term, trunc, exh

    def _build_state(
        self,
        rec: StepRecord | None = None,
        *,
        check_ts: bool = True,
        ts: dict[str, Any] | None = None,
        fb_id: str | None = None,
        safe: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            r = rec if rec is not None else self._frame_rec
            if ts is None and check_ts and not self.is_state_unknown:
                ts = self._query_ts()
            term, trunc, _ = self._flags(ts or self._last_ts, vis=True)
            try:
                refs = self._refs.refs_for_step(r, self._cams)
                oid, rob = r.state["observation_id"], deepcopy(r.state["robot"])
                ep_raw = r.state.get("episode_status")
                if ep_raw is None and ts:
                    ep_raw = ts.get("episode_status")
                ep_st = dict(ep_raw) if isinstance(ep_raw, dict) else None
                smap = format_semantic_map_view(self._smap, oid, self._map_err)
            except Exception as exc:
                if not safe:
                    raise
                logger.warning("fallback state snapshot failed: %s", exc)
                oid, rob, ep_st, smap, refs = fb_id, None, None, None, []
                term = trunc = False
            prims = (
                LENTO_NO_GROUND_PRIMITIVES
                if self._mode == "none"
                else LENTO_AVAILABLE_PRIMITIVES
            )
            return {
                "schema": sf.STATE_SCHEMA,
                "task": self._lang,
                "available_primitives": list(prims),
                "pointing_mode": self._mode,
                "observation_id": oid,
                "robot": rob,
                "episode_status": ep_st,
                "semantic_map": smap,
                "measurements": deepcopy(self._meas),
                "actions_executed": self._acts,
                "task_success": bool(term and not trunc),
                "observation_refs": refs,
                "environment_terminal": bool(term or trunc),
            }

    def solved(self) -> bool | None:
        with self._lock:
            if self._unclean is not None or self._stop in _NON_CLEAN:
                return None
            return self._solved or self._query_ts().get("task_success") is True

    def evaluation_metrics(self, *, success: bool | None = None) -> dict[str, Any]:
        """Collect native action count, episode budget, and interruption diagnostics."""
        del success
        unc = self._unclean is not None or self._stop in _NON_CLEAN
        out: dict[str, Any] = {
            "native_actions": self._native_acts,
            "actions_executed": self._acts,
            "execution_interrupted": unc,
        }
        if self._stop is not None:
            out["stop_reason"] = self._stop
        if unc:
            out["unclean_stop_reason"] = self._unclean or self._stop
            if self._int_err is not None:
                out["interruption_error"] = self._int_err
        try:
            native = dict(self._env.task_status())
            out["episode_status"] = native
            if unc:
                out["diagnostic_native_task_success"] = (
                    native.get("task_success") is True
                )
        except Exception as exc:
            out["status_error"] = f"{type(exc).__name__}: {exc}"
        return out

    def _set_term(self, reason: str, status: str, summary: str) -> dict[str, Any]:
        self._stop = reason
        if reason in _NON_CLEAN:
            self._unclean = self._unclean or reason
            self._int_err = self._int_err or summary
        rec = sf.format_terminal_record(
            stop_reason=reason, status=status, summary=summary
        )
        self._term = dict(rec)
        return rec

    def _lock_unknown(self, summary: str) -> dict[str, Any]:
        with self._lock:
            if self.is_state_unknown and self._term is not None:
                return dict(self._term)
            return self._set_term("execution_state_unknown", "failure", summary)

    def _recapture(self, *, motion: bool = False) -> bool:
        with self._lock:
            if self.is_state_unknown or self._closed:
                return False
            try:
                self._commit(self._fetch(), {"action": "post_cancel"}, {})
                self._map_pending = self._smap is not None
            except Exception as exc:
                logger.warning("failed to capture post-cancel observation: %s", exc)
                phase = "post-motion" if motion else "post-cancel"
                self._lock_unknown(
                    f"{phase} observation capture failed: {type(exc).__name__}: {exc}"
                )
                return False
            return not self._closed

    def _receipt(
        self,
        status: str,
        err: str,
        oid: str | None,
        st: dict[str, Any],
        t0: float | None = None,
        term: dict[str, Any] | None = None,
        unc: bool = False,
    ) -> ToolResult:
        res = sf.format_non_motion_receipt(
            status, err, oid, st, started=t0, terminal=term, uncertain=unc
        )
        res.data["result"]["episode_status"] = st.get("episode_status")
        return res

    def _infra(
        self, err: str, oid: str | None, t0: float, *, count: bool = True
    ) -> ToolResult:
        self._acts += int(count)
        term = self._lock_unknown(err)
        st = self._build_state(check_ts=False, safe=True, fb_id=oid)
        return self._receipt("infrastructure_error", err, oid, st, t0, term, True)

    def _arg_error(self, msg: str) -> ToolResult:
        t0, oid = time.perf_counter(), self._frame_rec.state["observation_id"]
        if self.is_state_unknown:
            st = self._build_state(check_ts=False, safe=True, fb_id=oid)
            t = dict(self._term or _unk())
            return self._receipt("infrastructure_error", _UNK_ERR, oid, st, t0, t, True)
        try:
            st = self._build_state(self._frame_rec)
            return self._receipt("argument_error", msg, oid, st)
        except ToolCancelled as exc:
            return sf.cancelled_result(exc, state_certain=self._recapture())
        except Exception as exc:
            return self._infra(f"{type(exc).__name__}: {exc}", None, t0)

    def _term_from_ts(
        self, ts: dict[str, Any], *, allow_ok: bool = False
    ) -> dict[str, Any] | None:
        if ts.get("task_success") is True:
            if allow_ok:
                return None
            msg = "Native environment reported task success."
            return self._set_term("native_task_success", "success", msg)
        term, trunc, exh = self._flags(ts)
        if not (term or trunc):
            return None
        if exh:
            msg = "Episode step budget exhausted without native task success."
            return self._set_term("budget_exhausted", "failure", msg)
        msg = "Environment reached terminal state without native task success."
        return self._set_term("environment_terminal", "failure", msg)

    def _check_term(self, t0: float, *, allow_ok: bool = False) -> ToolResult | None:
        oid, ts = self._frame_rec.state["observation_id"], None
        try:
            if self._term is not None:
                term: dict[str, Any] | None = dict(self._term)
            else:
                ts = self._query_ts()
                term = self._term_from_ts(ts, allow_ok=allow_ok)
            if term is None:
                return None
            st = self._build_state(check_ts=False, ts=ts)
        except ToolCancelled:
            raise
        except Exception as exc:
            return self._infra(f"{type(exc).__name__}: {exc}", oid, t0)
        reason = str(term.get("stop_reason") or "environment_terminal")
        unk = reason == "execution_state_unknown"
        err = (
            _UNK_ERR
            if unk
            else f"episode already stopped ({reason}); no action executed"
        )
        kind = "infrastructure_error" if unk else "execution_failed"
        return self._receipt(kind, err, oid, st, t0, term, unk)

    @staticmethod
    def _pose_tol(
        act: dict[str, Any], rob: dict[str, Any], chk: dict[str, Any]
    ) -> None:
        if "execution" not in act:
            return
        cur = np.asarray(rob["eef_position_world_m"], float)
        dist = float(np.linalg.norm(cur - chk["xyz"]))
        rot = Rotation.from_matrix(chk["rot"])
        measured_rot = Rotation.from_quat(rob["eef_quaternion_xyzw"])
        ex = act.get("execution")
        # Only allow R_z(pi) equivalence against chk["rot"] when the server itself
        # applied an IK-fallback symmetry flip; surface-level flips are already
        # folded into chk["rot"].
        server_flipped = bool(
            isinstance(ex, dict) and ex.get("orientation_symmetry_flip_z_pi")
        )
        geo = min_parallel_jaw_orientation_error_rad(
            measured_rot,
            rot,
            symmetry_flipped=server_flipped,
            approach_axis=(0.0, 0.0, 1.0),
        )
        if not (math.isfinite(dist) and math.isfinite(geo)):
            raise ValueError(f"non-finite pose error: dist={dist!r}, geodesic={geo!r}")
        act["final_dist_m"], act["orientation_error_rad"] = dist, geo
        nat = isinstance(ex, dict) and (
            ex.get("stop_reason") == "native_success"
            or (ex.get("terminated") is True and ex.get("truncated") is not True)
        )
        within = dist <= chk["tol"] and geo <= chk["ori_tol"]
        if isinstance(ex, dict):
            ex["final_dist_m"], ex["final_orientation_error_rad"] = dist, geo
            ex["orientation_error_rad"] = geo
            ex["ok"] = bool(ex.get("ok") and within)
            within = ex["ok"]
        if not within and not nat:
            act["status"] = "execution_failed"

    def get_env_state(
        self, *, command: dict[str, Any], result: dict[str, Any], elapsed_s: float
    ) -> ToolResult:
        """Native ``Toolkit`` post-action hook: capture RGB-D, update map, build receipt."""
        del elapsed_s
        if result.get("code") == "tool_cancelled":
            return ToolResult(data=dict(result))
        if "_motion" not in result:
            if command.get("action") != "refresh_observation":
                return ToolResult(data=result)
            with self._lock:
                if self._closed or self.is_state_unknown:
                    return ToolResult(data={"_skipped": True})
                self._refresh_map(self._commit(self._fetch(), command, {}, 0.0))
                return ToolResult(data={})
        m = result["_motion"]
        t0, fb, act, chk = m["t0"], m["fb"], dict(m["act"]), m.get("chk")
        act["motion_attempted"] = True
        interrupted = act["status"] == "interrupted"
        with self._lock:
            if not self._closed:
                try:
                    fetched = self._fetch()
                    st = fetched["state"]
                    act["observation_id"] = st["observation_id"]
                    act["episode_status"] = st["episode_status"]
                    if not interrupted and chk is not None:
                        self._pose_tol(act, st["robot"], chk)
                    cmd = {"action": command.get("action", "motion")}
                    rec = self._commit(fetched, cmd, act, time.perf_counter() - t0)
                    if interrupted:
                        self._map_pending = self._smap is not None
                    else:
                        self._refresh_map(rec, act)
                except Exception as exc:
                    logger.warning("failed to capture post-motion observation: %s", exc)
                    if act.get("error") is not None:
                        act.setdefault("execution_error", act["error"])
                    fs = self._frame_rec.state
                    err = f"post-motion observation capture failed: {type(exc).__name__}: {exc}"
                    act.update(
                        status="infrastructure_error",
                        error=err,
                        observation_id=fs.get("observation_id") or fb,
                        episode_status=fs.get("episode_status"),
                    )
            if interrupted:
                certain = act["status"] == "interrupted" and not self._closed
                msg = act.get("error") or "VLABench motion cancelled."
                if not certain:
                    self._lock_unknown(msg)
                return sf.cancelled_result(ToolCancelled(msg), state_certain=certain)
            self._acts += 1
            act["elapsed_s"] = time.perf_counter() - t0
            act.setdefault("observation_id", fb)
            infra = act.get("status") == "infrastructure_error" or self.is_state_unknown
            try:
                if infra:
                    msg = str(
                        act.get("error")
                        or "Unknown physical state after infrastructure error."
                    )
                    term = self._lock_unknown(msg)
                    ts = None
                else:
                    ts = self._query_ts()
                    term = (
                        dict(self._term)
                        if self._term is not None
                        else self._term_from_ts(ts)
                    )
                state = self._build_state(check_ts=False, ts=ts)
                act.setdefault("episode_status", state.get("episode_status"))
            except ToolCancelled as exc:
                return sf.cancelled_result(exc, state_certain=self._recapture())
            except Exception as exc:
                msg = f"post-motion state/terminal query failed: {type(exc).__name__}: {exc}"
                if act.get("error") is not None:
                    act.setdefault("execution_error", act["error"])
                act.update(status="infrastructure_error", error=msg)
                infra, term = True, self._lock_unknown(msg)
                oid = act.get("observation_id") or fb
                state = self._build_state(check_ts=False, safe=True, fb_id=oid)
            return ToolResult(
                data={"result": act, "state": state, **(term or {})},
                execution_uncertain=infra,
            )

    def _ground_one(
        self, rec: StepRecord, target: VLABenchMolmoTarget
    ) -> dict[str, Any]:
        return sf.ground_on_step(
            rec,
            self._refs,
            camera=target.camera,
            cameras=self._cams,
            molmo_client=self._molmo,
            query=target.query,
            is_still_current=lambda: self._frame_rec.step_idx == rec.step_idx,
        )

    def _exec_motion(
        self,
        name: str,
        nargs: dict[str, Any],
        t0: float,
        fb: str,
        fn: Any,
        call_kw: dict[str, Any],
        init: dict | None = None,
        chk: dict | None = None,
    ) -> ToolResult:
        act: dict[str, Any] = dict(init) if init else {}
        try:
            self.raise_if_cancelled()
            raw_r = fn(**call_kw, check_cancelled=self.raise_if_cancelled)
            self._native_acts += int(raw_r["steps_used"])
            raw = {**raw_r, "success": bool(raw_r["ok"])}
            intr = bool(raw.get("interrupted") or raw.get("stop_reason") == "cancelled")
            ok_s = raw.get("ok") is True or raw.get("stop_reason") == "native_success"
            st = (
                "interrupted" if intr else ("completed" if ok_s else "execution_failed")
            )
            act.update(
                status=st, native_tool=name, native_arguments=nargs, execution=raw
            )
            if intr:
                act["interrupted"] = act["motion_interrupted"] = True
        except ToolCancelled:
            raise
        except (ValueError, TypeError) as exc:
            act.update(status="execution_failed", error=str(exc))
        except Exception as exc:
            act.update(
                status="infrastructure_error", error=f"{type(exc).__name__}: {exc}"
            )
        unc = act.get("status") == "infrastructure_error"
        if unc:
            self._lock_unknown(act["error"])
        return ToolResult(
            data={"_motion": {"t0": t0, "fb": fb, "act": act, "chk": chk}},
            execution_uncertain=unc,
        )

    def _pose_motion(
        self, action: str, rec: StepRecord, oid: str, t0: float, kw: dict[str, Any]
    ) -> tuple[ToolResult, bool]:
        uq = gnd = None
        if action == "move_pose":
            xyz, tgt, quat = kw.get("xyz"), kw.get("target"), kw.get("quaternion_xyzw")
            if xyz is not None and tgt is not None:
                return self._arg_error("supply exactly one of xyz or target"), False
            if xyz is None and tgt is None and quat is None:
                return self._arg_error("supply a position or orientation target"), False
            if quat is not None:
                if not sf.is_unit_quaternion(quat):
                    msg = "quaternion_xyzw must be a finite unit 4-vector"
                    return self._arg_error(msg), False
                q = np.asarray(quat, float)
                uq = q / float(np.linalg.norm(q))
        g_xyz = np.asarray(kw["xyz"], float) if kw.get("xyz") is not None else None
        if (tgt := kw.get("target")) is not None:
            try:
                gnd = self._ground_one(rec, tgt)
            except (ValueError, TypeError) as exc:
                return self._arg_error(str(exc)), False
            if not gnd.get("found"):
                self._acts += 1
                st = self._build_state()
                err = gnd.get("error") or "target localization failed"
                r = self._receipt("localization_failed", err, oid, st, t0)
                r.data["result"]["grounding"] = gnd
                return r, True
            self._meas.append(deepcopy(gnd))
            g_xyz = np.asarray(gnd["world_xyz"], float) + np.asarray(
                tgt.offset_xyz, float
            )
        model_st = self._env.robot_model_state()
        pose = np.asarray(model_st["world_from_eef"], float)
        s_xyz, s_rot_mat = pose[:3, 3], pose[:3, :3]
        s_rot = Rotation.from_matrix(s_rot_mat)
        arm_qpos = model_st.get("arm_qpos")
        wrist_j7 = (
            float(arm_qpos[_FRANKA_WRIST_JOINT_INDEX])
            if arm_qpos is not None and len(arm_qpos) > _FRANKA_WRIST_JOINT_INDEX
            else None
        )
        sym_flipped = False
        grip_val = kw.get("gripper", "hold")
        g_qpos = model_st.get("gripper_qpos")
        g_tgt = model_st.get("gripper_target")
        raw_contacts = (model_st.get("contacts") or {}).get("contacts") or {}
        left_toks = {
            c.get("token")
            for c in (raw_contacts.get("left") or ())
            if isinstance(c, dict) and c.get("token")
        }
        right_toks = {
            c.get("token")
            for c in (raw_contacts.get("right") or ())
            if isinstance(c, dict) and c.get("token")
        }
        has_bilateral = bool(left_toks & right_toks)
        tgt_closed = g_tgt is not None and len(g_tgt) > 0 and float(g_tgt[0]) < 0.015
        is_open_now = (
            not has_bilateral
            and not tgt_closed
            and g_qpos is not None
            and len(g_qpos) > 0
            and float(np.mean(np.abs(np.asarray(g_qpos, dtype=float))))
            >= _VLABENCH_OPEN_FINGER_M
        )
        if grip_val != "hold" and float(grip_val) != 0.0:
            allow_sym = float(grip_val) < 0.0
        else:
            allow_sym = is_open_now
        if action == "move_delta":
            goal_xyz = s_xyz + np.asarray(kw["dxyz"], float)
            rv = kw.get("rotation_vector_world")
            if rv is not None:
                raw_goal_rot = Rotation.from_rotvec(np.asarray(rv, float)) * s_rot
            else:
                raw_goal_rot = s_rot
        else:
            goal_xyz = g_xyz if g_xyz is not None else s_xyz.copy()
            raw_goal_rot = Rotation.from_quat(uq) if uq is not None else s_rot
        canon_rot, canon_flipped = canonicalize_parallel_jaw_goal(
            s_rot,
            raw_goal_rot,
            approach_axis=(0.0, 0.0, 1.0),
            wrist_joint_rad=wrist_j7,
            wrist_limits_rad=_FRANKA_WRIST_LIMITS_RAD,
            allow_flip=allow_sym,
        )
        sym_flipped = canon_flipped
        goal_rot = canon_rot.as_matrix()
        pargs = {
            "xyz": goal_xyz.tolist(),
            "quaternion_xyzw": canon_rot.as_quat().tolist(),
            "gripper": "hold" if kw["gripper"] == "hold" else float(kw["gripper"]),
            "max_steps": int(kw.get("max_steps") or DEFAULT_MOVE_POSE_MAX_STEPS),
            "tol": float(kw["tol"]),
            "step_clip": float(kw.get("step_clip") or DEFAULT_MOVE_POSE_STEP_CLIP),
            "ori_tol": float(kw.get("ori_tol") or DEFAULT_ORI_TOL),
            "allow_ik_symmetry_flip": bool(allow_sym and not canon_flipped),
        }
        chk = {
            "xyz": goal_xyz,
            "rot": goal_rot,
            "tol": pargs["tol"],
            "ori_tol": pargs["ori_tol"],
            "sym_flipped": sym_flipped,
        }
        init = {"grounding": gnd} if gnd is not None else None
        nargs = {
            "arm": "right",
            **pargs,
            **({"orientation_symmetry_flip_z_pi": True} if sym_flipped else {}),
        }
        res = self._exec_motion(
            action,
            nargs,
            t0,
            oid,
            self._env.execute_pose,
            pargs,
            init,
            chk,
        )
        return res, False

    def _run_action(self, action: str, **kw: Any) -> ToolResult:
        t0, counted = time.perf_counter(), False
        with self._lock:
            oid = self._frame_rec.state["observation_id"]
            try:
                early = self._check_term(t0, allow_ok=action == "finish")
                if early is not None:
                    return early
                rec, self._dirty = self._frame_rec, True
                if action in ("finish", "ground"):
                    if action == "finish":
                        ts = self._query_ts()
                        ok = ts.get("task_success") is True
                        acc = kw["status"] != "success" or ok
                        raw = {
                            "status": "completed" if acc else "task_not_complete",
                            "task_success": ok,
                            "finish_requested": kw["status"],
                            "summary": kw["summary"],
                            "observation_id": oid,
                        }
                        self._acts += 1
                        counted = True
                        st = self._build_state(rec, check_ts=False, ts=ts)
                        term = (
                            self._set_term(
                                "finish_requested", kw["status"], kw["summary"]
                            )
                            if acc
                            else {}
                        )
                    else:
                        try:
                            raw = self._ground_one(rec, kw["target"])
                        except (ValueError, TypeError) as exc:
                            return self._arg_error(str(exc))
                        if raw.get("found"):
                            self._meas.append(deepcopy(raw))
                        raw["status"] = (
                            "completed" if raw["found"] else "localization_failed"
                        )
                        self._acts += 1
                        counted = True
                        st, term = self._build_state(rec), {}
                    raw.update(
                        motion_attempted=False,
                        episode_status=st.get("episode_status"),
                        elapsed_s=time.perf_counter() - t0,
                    )
                    return ToolResult(data={"result": raw, "state": st, **term})
                if action == "set_gripper":
                    gkw = {"gripper": float(kw["gripper"]), "steps": int(kw["steps"])}
                    nargs = {"arm": "right", **gkw}
                    return self._exec_motion(
                        "set_gripper", nargs, t0, oid, self._env.execute_gripper, gkw
                    )
                res, counted = self._pose_motion(action, rec, oid, t0, kw)
                return res
            except ToolCancelled as exc:
                m = action not in ("finish", "ground")
                return sf.cancelled_result(exc, state_certain=self._recapture(motion=m))
            except Exception as exc:
                msg = f"{type(exc).__name__}: {exc}"
                return self._infra(msg, oid, t0, count=not counted)

    @tool(name="move_pose")
    def _move_pose_molmo(
        self,
        target: VLABenchMolmoTarget | None = None,
        quaternion_xyzw: Quat4 | None = None,
        gripper: GripCommand = "hold",
        max_steps: MaxSteps | None = None,
        tol: PosFloat = DEFAULT_MOVE_POSE_TOL,
        step_clip: PosFloat | None = None,
        ori_tol: PosFloat | None = None,
        arm: ArmName | None = None,
        explanation: sf.ExplanationText | None = None,
    ) -> ToolResult:
        """Native Franka IK toward a measured world-frame EEF goal.

        Args:
            target: Molmo-grounded visible surface target {query, camera, offset_xyz}. Direct xyz is disabled in Molmo mode.
            quaternion_xyzw: Absolute WORLD-from-native-TCP quaternion [x,y,z,w]. Not a Panda pitch/yaw target.
            arm: Optional arm selector; VLABench exposes only 'right'.
            gripper: Gripper command (-1 opens, +1 closes, 0/'hold' preserves target).
            max_steps: Maximum control steps (1..1000, default 180).
            tol: Position convergence tolerance in meters (default 0.012).
            step_clip: Per-waypoint translation cap in meters (default 0.025).
            ori_tol: Orientation convergence tolerance in radians (default 0.05).
            explanation: Optional brief English action intent (logged only).
        """
        del arm, explanation
        kw = dict(locals())
        kw.pop("self")
        return self._run_action("move_pose", **kw)

    @tool(name="move_pose")
    def _move_pose_direct(
        self,
        xyz: Vec3 | None = None,
        quaternion_xyzw: Quat4 | None = None,
        gripper: GripCommand = "hold",
        max_steps: MaxSteps | None = None,
        tol: PosFloat = DEFAULT_MOVE_POSE_TOL,
        step_clip: PosFloat | None = None,
        ori_tol: PosFloat | None = None,
        arm: ArmName | None = None,
        explanation: sf.ExplanationText | None = None,
    ) -> ToolResult:
        """Native Franka IK toward a measured world-frame EEF goal.

        Args:
            xyz: Absolute target [x, y, z] in world meters.
            quaternion_xyzw: Absolute WORLD-from-native-TCP quaternion [x,y,z,w]. Not a Panda pitch/yaw target.
            arm: Optional arm selector; VLABench exposes only 'right'.
            gripper: Gripper command (-1 opens, +1 closes, 0/'hold' preserves target).
            max_steps: Maximum control steps (1..1000, default 180).
            tol: Position convergence tolerance in meters (default 0.012).
            step_clip: Per-waypoint translation cap in meters (default 0.025).
            ori_tol: Orientation convergence tolerance in radians (default 0.05).
            explanation: Optional brief English action intent (logged only).
        """
        del arm, explanation
        kw = dict(locals())
        kw.pop("self")
        return self._run_action("move_pose", **kw)

    @tool
    def move_delta(
        self,
        dxyz: Vec3 = [0.0, 0.0, 0.0],  # noqa: B006
        rotation_vector_world: Vec3 | None = None,
        ori_tol: PosFloat | None = None,
        gripper: GripCommand = "hold",
        max_steps: MaxSteps = DEFAULT_MOVE_DELTA_MAX_STEPS,
        step_clip: PosFloat = DEFAULT_MOVE_DELTA_STEP_CLIP,
        tol: PosFloat = DEFAULT_MOVE_DELTA_TOL,
        arm: ArmName | None = None,
        explanation: sf.ExplanationText | None = None,
    ) -> ToolResult:
        """World-frame translation/rotation from the execution-start EEF pose.

        Args:
            dxyz: Relative [dx, dy, dz] displacement in world meters.
            rotation_vector_world: Relative world-axis rotation vector, radians; left multiplied onto execution-start native TCP orientation.
            ori_tol: Orientation tolerance in radians (default 0.05).
            arm: Optional arm selector; VLABench exposes only 'right'.
            gripper: Gripper command (-1 opens, +1 closes, 0/'hold' preserves target).
            max_steps: Maximum control steps (1..1000, default 150).
            step_clip: Per-waypoint translation cap in meters (default 0.008).
            tol: Position tolerance in meters (default 0.008).
            explanation: Optional brief English action intent (logged only).
        """
        del arm, explanation
        kw = dict(locals())
        kw.pop("self")
        return self._run_action("move_delta", **kw)

    @tool
    def set_gripper(
        self,
        gripper: GripFloat,
        steps: MaxSteps = DEFAULT_SET_GRIPPER_STEPS,
        arm: ArmName | None = None,
        explanation: sf.ExplanationText | None = None,
    ) -> ToolResult:
        """Hold arm joints and command fingers: -1 opens, +1 closes, 0 holds target.

        Args:
            gripper: Gripper command (-1 opens, +1 closes, 0 holds target).
            steps: Number of environment control steps (1..1000, default 20).
            arm: Optional arm selector; VLABench exposes only 'right'.
            explanation: Optional brief English action intent (logged only).
        """
        del arm, explanation
        return self._run_action("set_gripper", gripper=gripper, steps=steps)

    @tool(name="ground", readonly=True)
    def _ground_molmo(
        self,
        query: Annotated[str, Field(min_length=1)],
        camera: CameraName = "agentview",
        explanation: sf.ExplanationText | None = None,
    ) -> ToolResult:
        """Locate one visible surface point matching ``query`` in the current cached RGB-D frame via Molmo and return world XYZ meters. Read-only.

        Args:
            query: Visual description of the target object/part.
            camera: Camera name ('agentview', 'left', 'right', or 'wrist', default 'agentview').
            explanation: Optional brief English action intent (logged only).
        """
        del explanation
        return self._run_action(
            "ground", target=VLABenchMolmoTarget(query=query, camera=camera)
        )

    @tool(readonly=True)
    def finish(
        self,
        status: Literal["success", "stuck"],
        summary: str,
        explanation: sf.ExplanationText | None = None,
    ) -> ToolResult:
        """Request task completion. ``status='success'`` requires native task_success=true; otherwise returns ``task_not_complete`` and continues.

        Args:
            status: success requires native task success; stuck is reserved for explicitly exhausted task budget or host terminal state. Continue trying while task budget remains.
            summary: Concise final summary.
            explanation: Optional brief English action intent (logged only).
        """
        del explanation
        return self._run_action("finish", status=status, summary=summary)

    @tool(readonly=True)
    def data_state(self) -> ToolResult:
        """Independent current-state dict, same shape as ACT state. Read-only; no capture, simulation step or map refresh. Raises RuntimeError if the observation cache is unavailable.

        observation_id: str: current cached capture ID; historical nested evidence retains its own source ID.
        robot: Single Franka arm: measured world-frame EEF position and quaternion, gripper_qpos_m has two finger joint positions in meters; arm_qpos has seven measured arm joints; control_steps counts native env.step calls.
        robot.contact: Anonymized finger-pad force contacts (contacts.left/right with opaque per-episode token, world_contact_xyz, normal_force_n) and non-finger arm obstacle contacts when available; never exposes object names or certifies holding.
        semantic_map: None if disabled, otherwise dict with status current/historical/unavailable, observation_id, objects and relations. Optional error is diagnostic text. Object fields: id/category str, status observed/historical, observation_id str, center_world_m float[3], bounds_world_m float[2][3], identity_verified/label_verified bool, views dict. Centers and bounds estimate visible surfaces; IDs/labels are not verified. Relations near/above are estimates, not containment or success.
        measurements: list[dict]: accumulated successful grounding measurements; may be historical. Each has found bool, world_xyz float[3], pixel_xy int[2], camera/episode_id/observation_id str, frame world and units meter. Failed localization is in the ACT result, not this list. Filter by source ID when current evidence is required.
        observation_refs: list[dict]: ref str, episode_id/observation_id/camera/kind str, shape list[int], dtype str, units str or None. kind is rgb/depth/intrinsics/world_from_camera. Depth is meters; intrinsics use pixels; world_from_camera maps camera to world with dimensionless rotation and translation in meters.
        progress_fields: Top-level keys (not a nested progress object): actions_executed int, task_success bool (native environment verdict), environment_terminal bool, available_primitives list[str], pointing_mode str. Task text and native action history are also retained, not parsed as control evidence.
        episode_status: dict with integer step (native env.step calls used), step_limit (effective episode budget), remaining_steps; captured with observation_id. None on older servers with unavailable budget telemetry. Reading data.state(), data.read() or grounding consumes no environment steps. Historical observations retain their captured counters.
        """
        try:
            return ToolResult(data=self._build_state())
        except ToolCancelled as exc:
            return sf.cancelled_result(exc, state_certain=self._recapture())

    @tool(readonly=True)
    def data_read(self, ref: str | dict[str, Any]) -> ToolResult:
        """Return a NumPy copy of an advertised observation array. References are cell-local; loaded arrays can persist as historical evidence. Mutating a returned array or state dictionary cannot change host state.

        Args:
            ref: Observation reference token string or an entry dict from state['observation_refs'].
        """
        with self._lock:
            return ToolResult(data=self._refs.read_wire(ref))

    @tool(readonly=True)
    def observe(self) -> ToolResult:
        """Host-only read-only snapshot of current cached Lento state and RGB PNGs."""
        with self._lock:
            unk_msg: str | None = _UNK_MSG if self.is_state_unknown else None
            if unk_msg is None:
                try:
                    rec = self._frame_rec
                    if self._map_pending and self._smap is not None:
                        self._refresh_map(rec)
                    oid = rec.state["observation_id"]
                    if self._dirty or oid != self._obs_id:
                        self._refs.clear(keep_step=rec.step_idx)
                        self._refs.refs_for_step(rec, self._cams)
                        self._obs_id, self._dirty = oid, False
                    st = self._build_state(rec)
                    metas, pngs = self.snapshot_observation_images()
                    return ToolResult(data={"state": st, "images": metas}, images=pngs)
                except ToolCancelled as exc:
                    if self._recapture():
                        return sf.cancelled_result(exc, state_certain=True)
                    unk_msg = str(exc)
            fb = dict(self._term or _unk(unk_msg))
            st = self._build_state(check_ts=False, safe=True)
            return ToolResult(
                data={"state": st, "images": [], **fb}, execution_uncertain=True
            )

    def close(self) -> None:
        super().close()
        self._closed = True
        try:
            self._env.close()
        except Exception as exc:
            logger.warning("failed to close VLABench env client: %s", exc)
