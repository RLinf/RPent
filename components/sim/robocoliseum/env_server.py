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

"""Run a RoboColiseum RPC service in the official Genie Sim serial episode worker."""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
import uuid
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import yaml

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from components.sim.robocoliseum import motion_sensors
from components.sim.robocoliseum.kinematics import (
    ARMS,
    G2_WAIST_YAW_JOINT,
    G2_WAIST_YAW_LIMITS,
    solve_native_ik,
)
from rpent.components.env.facade import BaseEnvFacade
from rpent.utils.rpc.main_thread_serve import MainThreadServeMixin

DEFAULT_TASK = "g2op_if_pick_block_color"
DEFAULT_MAX_EPISODE_STEPS = 6000


def native_status(
    evaluation: Any,
    *,
    episode_id: str,
    control_steps: int,
    max_steps: int,
    native_done: bool,
    horizon_reached: bool = False,
) -> dict[str, Any]:
    """Return bounded native episode status derived from the Genie Sim E2E score."""
    success = evaluation.result.get("scores", {}).get("E2E")
    if type(success) not in (int, bool) or success not in (0, 1):
        raise ValueError("invalid Genie Sim E2E score")
    terminated = bool((native_done and not horizon_reached) or success == 1)
    return {
        "episode_id": episode_id,
        "control_steps": control_steps,
        "max_episode_steps": max_steps,
        "remaining_steps": max(max_steps - control_steps, 0),
        "task_success": success == 1,
        "terminated": terminated,
        "truncated": not terminated and control_steps >= max_steps,
    }


def _is_real_number(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float))


_STEPOUT_SKIP_ATTRS = frozenset(
    {
        "env",
        "api_core",
        "data_courier",
        "ikfk_solver",
        "sim",
        "stage",
        "world",
        "robot",
        "policy",
        "evaluation",
        "facade",
    }
)


def _override_stage_stepout(env: Any, max_steps: int) -> list[dict[str, Any]]:
    """Override native Genie Sim ``StepOut`` stage limits with ``max_steps``."""
    import logging
    import types

    max_steps, overrides, seen = int(max_steps), [], set()

    def _walk(node: Any, path: str, depth: int) -> None:
        if node is None or depth > 12:
            return
        if isinstance(
            node,
            (
                str,
                bytes,
                int,
                float,
                bool,
                np.ndarray,
                Path,
                type,
                types.ModuleType,
                types.FunctionType,
                types.MethodType,
                types.BuiltinFunctionType,
                logging.Logger,
            ),
        ):
            return
        obj_id = id(node)
        if obj_id in seen:
            return
        seen.add(obj_id)

        if isinstance(node, dict):
            if "StepOut" in node:
                val = node["StepOut"]
                if _is_real_number(val):
                    overrides.append({"path": f"{path}.StepOut", "previous": val})
                    node["StepOut"] = max_steps
                elif isinstance(val, dict):
                    for key in ("max_step", "max_steps", "step_out"):
                        if key in val and _is_real_number(val[key]):
                            overrides.append(
                                {
                                    "path": f"{path}.StepOut.{key}",
                                    "previous": val[key],
                                }
                            )
                            val[key] = max_steps
            if node.get("type") == "StepOut" or node.get("name") == "StepOut":
                for key in ("max_step", "max_steps", "step_out"):
                    if key in node and _is_real_number(node[key]):
                        overrides.append(
                            {"path": f"{path}.{key}", "previous": node[key]}
                        )
                        node[key] = max_steps
            for key, value in node.items():
                if isinstance(key, str) and key in _STEPOUT_SKIP_ATTRS:
                    continue
                _walk(value, f"{path}[{key!r}]", depth + 1)
            return

        if isinstance(node, (list, tuple, set)):
            for idx, item in enumerate(node):
                _walk(item, f"{path}[{idx}]", depth + 1)
            return

        cls = type(node)
        module = getattr(cls, "__module__", "") or ""
        if module.startswith(("pxr", "omni", "carb", "isaacsim", "isaac", "torch")):
            return
        if cls.__name__ == "StepOut":
            for attr in ("max_step", "max_steps", "step_out", "timeout_steps"):
                if hasattr(node, attr) and _is_real_number(prev := getattr(node, attr)):
                    overrides.append({"path": f"{path}.{attr}", "previous": prev})
                    setattr(node, attr, max_steps)
        children = getattr(node, "_actions", None)
        if children is not None:
            _walk(children, f"{path}._actions", depth + 1)
        attrs = getattr(node, "__dict__", None)
        if isinstance(attrs, dict):
            for key, value in attrs.items():
                if key.startswith("__") or key in _STEPOUT_SKIP_ATTRS:
                    continue
                _walk(value, f"{path}.{key}", depth + 1)

    roots = [
        ("env.task", getattr(env, "task", None)),
        ("env.execute_action", getattr(env, "execute_action", None)),
    ]
    for owner_name, owner in (
        ("env", env),
        ("env.api_core", getattr(env, "api_core", None)),
    ):
        owner_dict = getattr(owner, "__dict__", None)
        if not isinstance(owner_dict, dict):
            continue
        for key, value in owner_dict.items():
            low = key.lower()
            if any(
                tok in low
                for tok in ("eval", "action", "checker", "goal", "problem", "stepout")
            ):
                roots.append((f"{owner_name}.{key}", value))
    for root_name, root_obj in roots:
        _walk(root_obj, root_name, 0)
    return overrides


def _extract_fixed_attachments(robot_cfg: Any, env: Any) -> dict[str, str]:
    raw_list: list[Any] = []
    for src in (robot_cfg, getattr(env, "cfg", None)):
        items = (
            src.get("fixed_attachments")
            if isinstance(src, dict)
            else getattr(src, "fixed_attachments", None)
        )
        if items:
            raw_list = list(items)
            break
    if (
        not raw_list
        and isinstance(robot_cfg, str)
        and robot_cfg.endswith(".json")
        and Path(robot_cfg).is_file()
    ):
        try:
            raw_list = list(
                (json.loads(Path(robot_cfg).read_text(encoding="utf-8")) or {}).get(
                    "fixed_attachments"
                )
                or []
            )
        except Exception:
            raw_list = []
    out: dict[str, str] = {}
    for entry in raw_list:
        low = (path := str(entry).strip()).lower()
        if "gripper_r" in low or "arm_r" in low:
            out["right"] = path
        elif "gripper_l" in low or "arm_l" in low:
            out["left"] = path
    return out


def _problems_has_stepout(problems_path: Path | str) -> bool:
    return '"StepOut"' in Path(problems_path).read_text(encoding="utf-8")


class RoboColiseumEnvFacade(MainThreadServeMixin, BaseEnvFacade):
    """Serial RPC dispatch on the Genie Sim worker while Kit owns the main loop."""

    def __init__(
        self,
        env: Any,
        evaluation: Any,
        meta: dict[str, Any],
        *,
        before_step: tuple[Any, ...] = (),
        on_reset: tuple[Any, ...] = (),
        robot_cfg: Any = None,
    ) -> None:
        if env.robot_cfg != "G2_omnipicker" or len(env.cfg["gripper_joints"]) != 2:
            raise ValueError(f"unqualified local robot configuration: {env.robot_cfg}")
        self.env, self.evaluation, self.robot_cfg = env, evaluation, robot_cfg
        self.fixed_attachments = _extract_fixed_attachments(robot_cfg, env)
        self.meta = {
            **meta,
            "gripper_open_rad": float(env.cfg["limit_val"]),
            "stage_stepout_override": int(meta["max_episode_steps"]),
        }
        self.before_step, self.on_reset = before_step, on_reset
        self.episode_id: str | None = None
        self.faulted = self.native_done = self.horizon_reached = False
        self.checked_step: int | None = None
        self.stage_stepout_overrides: list[dict[str, Any]] = []
        self.waist_targets: np.ndarray | None = None
        self.waist_yaw_index: int | None = None
        self._camera_dirt_cache: dict[str, Any] = {}
        self.arm_targets: dict[str, np.ndarray] = {}
        self.gripper_targets: dict[str, float] = {}
        super().__init__()

    def _register_rpc(self) -> None:
        for fn in (
            self.get_env_meta,
            self.get_task_language,
            self.sensor_snapshot,
            self.task_status,
            self.evaluate_current,
            self.model_state,
            self.reset,
            self.solve_ik,
            self.apply_joint_target,
        ):
            self._rpc[f"env.{fn.__name__}"] = fn

    def get_env_meta(self) -> dict[str, Any]:
        return dict(self.meta)

    def get_task_language(self) -> str:
        return str(self.env.task.get_instruction()[0])

    def reset(self) -> dict[str, Any]:
        env = self.env
        self.faulted = True
        env.api_core.resume_physics()
        try:
            if env.exist_eval_action():
                env.cancel_action("eval")
            np.random.seed(self.meta["seed"] + self.meta["instance"])
            env.set_current_task(self.meta["episode"])
            self.evaluation.task_instruction = self.get_task_language()
            env.current_step = 0
            env.set_depth_status(True)
            env.reset()
            max_steps = int(self.meta["max_episode_steps"])
            overrides = _override_stage_stepout(env, max_steps)
            for hook in self.on_reset:
                hook(env, None)
            env.do_eval_action()
            seen_paths = {o["path"] for o in overrides}
            for item in _override_stage_stepout(env, max_steps):
                if item["path"] not in seen_paths:
                    seen_paths.add(item["path"])
                    overrides.append(item)
            if self.meta.get("native_has_stepout") and not overrides:
                raise RuntimeError(
                    "failed to override native StepOut stage budget to max_episode_steps"
                )
            self.stage_stepout_overrides = overrides
            env.api_core.pause_physics()
            self.episode_id = uuid.uuid4().hex
            self._camera_dirt_cache.clear()
            self.arm_targets = dict(
                zip(ARMS, np.split(np.asarray(env.init_arm, float), 2))
            )
            self.gripper_targets = dict(
                zip(ARMS, env.init_gripper_target(), strict=True)
            )
            waist_joints = list(env.cfg.get("waist_joints") or ())
            if (
                G2_WAIST_YAW_JOINT in waist_joints
                and getattr(env, "init_waist", None) is not None
            ):
                yaw_idx = waist_joints.index(G2_WAIST_YAW_JOINT)
                waist_arr = np.asarray(env.init_waist, float).copy()
                if waist_arr.ndim == 1 and yaw_idx < len(waist_arr):
                    self.waist_yaw_index = yaw_idx
                    self.waist_targets = waist_arr
                else:
                    self.waist_targets = self.waist_yaw_index = None
            else:
                self.waist_targets = self.waist_yaw_index = None
            self.native_done = self.horizon_reached = (
                self.evaluation.episode_finished
            ) = False
            self.checked_step = self.evaluation.terminal_result = None
            self.evaluation.result.pop("termination", None)
            self._refresh_scores()
            self.faulted = False
            return self.model_state()
        except Exception:
            self.faulted = True
            raise
        finally:
            if not env.api_core.physics_paused:
                env.api_core.pause_physics()

    def _require_state(self) -> None:
        if self.faulted or self.episode_id is None:
            raise RuntimeError(
                "unknown or uninitialized RoboColiseum state; reset required"
            )

    def _seal(self, reason: str) -> None:
        self.evaluation.result["termination"] = {
            "source": "lento",
            "reason": reason,
            "native_step": int(self.env.current_step),
        }
        self.native_done = self.evaluation.episode_finished = True
        self.evaluation.terminal_result = copy.deepcopy(self.evaluation.result)

    def evaluate_current(
        self, *, episode_id: str, control_steps: int, close: bool, reason: str
    ) -> dict[str, Any]:
        """Run the native no-action checker on the paused, post-action frame."""
        self._require_state()
        if (
            episode_id != self.episode_id
            or type(control_steps) is not int
            or control_steps != self.env.current_step
        ):
            raise ValueError("cannot score a stale RoboColiseum boundary")
        if type(close) is not bool or not isinstance(reason, str) or not reason:
            raise ValueError("invalid episode scoring request")
        status = self.task_status()
        if not self.evaluation.episode_finished:
            if self.checked_step != control_steps and not (
                status["terminated"] or status["truncated"]
            ):
                try:
                    if not self.env.api_core.physics_paused:
                        raise RuntimeError("final scoring requires a paused episode")
                    self.env.api_core.read_terminal_frame(
                        lambda: (self.env.task.step(self.env), self.env.action_update())
                    )
                    if self.env.current_step != control_steps:
                        raise RuntimeError("native checker changed the control step")
                    self.native_done = bool(self.env.has_done)
                    self._refresh_scores()
                    self.checked_step = control_steps
                    status = self.task_status()
                except Exception:
                    self.faulted = True
                    raise
            if close or status["terminated"] or status["truncated"]:
                self._seal(reason)
        return {
            **self.task_status(),
            "scores": copy.deepcopy(self.evaluation.result["scores"]),
            "termination": copy.deepcopy(self.evaluation.result.get("termination")),
        }

    def finalize(self) -> None:
        status = self.task_status()
        if not (status["terminated"] or status["truncated"]):
            raise RuntimeError("RPC server stopped before the native episode ended")
        if not self.evaluation.episode_finished:
            self._seal("environment_terminal")

    def _refresh_scores(self) -> None:
        self.evaluation.result["step"] = int(self.env.current_step)
        self.evaluation.update_progress(self.env.task.task_progress)
        self.evaluation.summarize_scores()

    def task_status(self) -> dict[str, Any]:
        self._require_state()
        assert self.episode_id is not None
        return native_status(
            self.evaluation,
            episode_id=self.episode_id,
            control_steps=int(self.env.current_step),
            max_steps=self.meta["max_episode_steps"],
            native_done=self.native_done,
            horizon_reached=self.horizon_reached,
        )

    def _attach_control_state(self, payload: dict[str, Any]) -> dict[str, Any]:
        payload.update(
            gripper_targets=dict(self.gripper_targets), task_status=self.task_status()
        )
        if self.waist_targets is not None and self.waist_yaw_index is not None:
            payload["waist_yaw_target"] = float(
                self.waist_targets[self.waist_yaw_index]
            )
        if self.fixed_attachments:
            payload["fixed_attachments"] = dict(self.fixed_attachments)
        return payload

    def model_state(self) -> dict[str, Any]:
        self._require_state()
        assert self.episode_id is not None
        return self._attach_control_state(
            motion_sensors.capture_model_state(self.env, self.episode_id)
        )

    def sensor_snapshot(self, cameras: list[str] | None = None) -> dict[str, Any]:
        self._require_state()
        assert self.episode_id is not None
        snap = motion_sensors.capture_snapshot(self.env, self.episode_id)
        motion_sensors.apply_camera_quality_augmentation(
            snap["cameras"],
            self.env.get_camera_gen_config() or None,
            self._camera_dirt_cache,
        )
        if cameras is not None:
            by_name = {f["camera"]: f for f in snap["cameras"]}
            unknown = [name for name in cameras if name not in by_name]
            if unknown:
                raise ValueError(
                    f"Unknown RoboColiseum cameras {unknown}, expected a subset of {list(by_name)}"
                )
            snap["cameras"] = [by_name[name] for name in cameras]
        return self._attach_control_state(snap)

    def _rejection(self, episode_id: str, control_steps: int) -> str | None:
        st = self.task_status()
        if (
            episode_id != self.episode_id
            or type(control_steps) is not int
            or control_steps != st["control_steps"]
        ):
            return "stale_state"
        return "episode_ended" if (st["terminated"] or st["truncated"]) else None

    def solve_ik(
        self,
        *,
        episode_id: str,
        control_steps: int,
        targets: dict[str, Any],
        allow_symmetry_flip: bool = True,
        allow_wrist_tilt: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if reason := self._rejection(episode_id, control_steps):
            return {"ok": False, "diagnostic": {"reason": reason}, "arm_targets": {}}
        has_fixed = any(side in self.fixed_attachments for side in targets)
        return solve_native_ik(
            self.env,
            targets,
            allow_symmetry_flip=bool(allow_symmetry_flip) and not has_fixed,
            allow_wrist_tilt=bool(allow_wrist_tilt) and not has_fixed,
            **kwargs,
        )

    def apply_joint_target(
        self,
        *,
        episode_id: str,
        control_steps: int,
        arm_targets: dict[str, Any] | None = None,
        gripper_targets: dict[str, Any] | None = None,
        waist_yaw_target: float | None = None,
    ) -> dict[str, Any]:
        if reason := self._rejection(episode_id, control_steps):
            return {
                "accepted": False,
                "executed_steps": 0,
                "reason": reason,
                "state": self.model_state(),
            }
        arms, grippers = dict(self.arm_targets), dict(self.gripper_targets)
        waist = None if self.waist_targets is None else self.waist_targets.copy()
        arm_targets, gripper_targets = arm_targets or {}, gripper_targets or {}
        if not arm_targets and not gripper_targets and waist_yaw_target is None:
            raise ValueError(
                "joint target requires at least one arm, gripper, or waist target"
            )
        if (set(arm_targets) | set(gripper_targets)) - set(ARMS):
            raise ValueError("unknown RoboColiseum arm")
        for side, values in arm_targets.items():
            q = np.asarray(values)
            if q.shape != (7,) or q.dtype.kind not in "fiu" or not np.isfinite(q).all():
                raise ValueError("arm target must contain seven finite joint angles")
            arms[side] = q
        for side, val in gripper_targets.items():
            if (
                not _is_real_number(val)
                or not 0 <= val <= self.meta["gripper_open_rad"]
            ):
                raise ValueError("invalid native gripper angle")
            grippers[side] = float(val)
        if waist_yaw_target is not None:
            if waist is None or self.waist_yaw_index is None:
                raise ValueError("waist yaw control is unavailable on this robot")
            lo, hi = G2_WAIST_YAW_LIMITS
            if (
                not _is_real_number(waist_yaw_target)
                or not np.isfinite(waist_yaw_target)
                or not lo <= float(waist_yaw_target) <= hi
            ):
                raise ValueError("invalid native waist yaw angle")
            waist[self.waist_yaw_index] = float(waist_yaw_target)
        action: dict[str, Any] = {}
        if arm_targets:
            action["arm"] = np.concatenate([arms[s] for s in ARMS]).tolist()
        if gripper_targets:
            action["gripper"] = [grippers[s] for s in ARMS]
        if waist_yaw_target is not None:
            assert waist is not None
            action["waist"] = waist.tolist()
        try:
            env = self.env
            env.api_core.resume_physics()
            try:
                for hook in self.before_step:
                    hook(env, action)
                last_step = control_steps + 1 == self.meta["max_episode_steps"]
                _, self.native_done, scoring_tick, _ = env.step(
                    action, final_action=last_step
                )
                self.horizon_reached = last_step
            finally:
                env.api_core.pause_physics()
            if env.current_step != control_steps + 1:
                raise RuntimeError("native action count disagrees with dispatched step")
            self.arm_targets, self.gripper_targets = arms, grippers
            if waist is not None:
                self.waist_targets = waist
            if scoring_tick or self.native_done:
                self._refresh_scores()
            return {
                "accepted": True,
                "executed_steps": 1,
                "reason": "executed",
                "state": self.model_state(),
            }
        except Exception:
            self.faulted = True
            raise

    def close(self) -> None:
        if self.env.api_core.physics_paused:
            self.env.api_core.resume_physics()


def _validate_selection(
    package_dir: Path, task: str, instance: int, episode: int
) -> tuple[Path, Path]:
    config = package_dir / "config" / f"{task}.yaml"
    if not config.is_file():
        raise ValueError(f"unknown native benchmark task: {task}")
    sub = yaml.safe_load(config.read_text(encoding="utf-8"))["benchmark"][
        "sub_task_name"
    ]
    layout = package_dir / "benchmark/config/llm_task" / sub / str(instance)
    if not all((layout / n).is_file() for n in ("instructions.json", "problems.json")):
        raise ValueError(f"unknown native layout {task}/{instance}")
    insts = json.loads((layout / "instructions.json").read_text(encoding="utf-8"))[
        "instructions"
    ]
    if not 0 <= episode < len(insts) or not insts[episode].get("instruction"):
        raise ValueError(f"unknown native instruction {task}/{instance}/{episode}")
    return config, layout


def _native_argv(args: argparse.Namespace, config: Path | str) -> list[str]:
    argv = [
        sys.argv[0],
        f"--config={config}",
        "--app.headless=true",
        "--benchmark.preview=true",
        f"--benchmark.seed={args.seed}",
        f"--benchmark.instance_ids={args.instance}",
        "--benchmark.record=false",
        "--benchmark.num_episode=1",
        # Kit's detached telemetry process would outlive the server.
        "--/telemetry/enableAnonymousData=false",
    ]
    if args.sim_gpu is not None:
        argv.extend(
            [
                f"--/renderer/activeGpu={args.sim_gpu}",
                f"--/physics/cudaDevice={args.sim_gpu}",
                "--/renderer/multiGpu/enabled=false",
                "--/renderer/multiGpu/autoEnable=false",
            ]
        )
    return argv


def main(argv: list[str] | None = None) -> None:
    """Launch the Genie Sim serial episode worker with an HTTP RPC facade."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--task", default=DEFAULT_TASK)
    parser.add_argument("--sim-gpu", type=int, metavar="INDEX")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--instance", type=int, default=0)
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument(
        "--max-episode-steps", type=int, default=DEFAULT_MAX_EPISODE_STEPS
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--parent-watch", action="store_true")
    args = parser.parse_args(argv)
    if args.sim_gpu is not None and args.sim_gpu < 0:
        parser.error("--sim-gpu must be a nonnegative device index")
    if min(args.seed, args.instance, args.episode) < 0 or args.max_episode_steps < 1:
        parser.error("invalid episode selection or control budget")
    if not args.task.isidentifier():
        parser.error("task must be a Genie Sim configuration name")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_dir = args.output_dir.resolve()
    os.environ["GENIESIM_BENCHMARK_OUTPUT_ROOT"] = str(output_dir)
    # Genie Sim otherwise writes Kit caches, logs and documents under /workspace.
    kit_dir = output_dir / "kit_runtime"
    os.environ.setdefault("GENIESIM_KIT_RUNTIME_DIR", str(kit_dir))
    os.environ.setdefault("GENIESIM_OMNI_DOCUMENTS_DIR", str(kit_dir / "Documents"))

    from importlib.util import find_spec

    pkg = find_spec("geniesim_benchmark")
    if pkg is None or pkg.origin is None:
        raise RuntimeError("start this server in the local Genie Sim runtime")
    pkg_dir = Path(pkg.origin).parent
    config, layout = _validate_selection(
        pkg_dir, args.task, args.instance, args.episode
    )

    sys.argv = _native_argv(args, config)
    from geniesim_benchmark.app import app
    from geniesim_benchmark.benchmark.task_benchmark import (
        TaskBenchmark,
        get_hook_callbacks,
    )
    from geniesim_benchmark.utils import system_utils

    class LocalBenchmark(TaskBenchmark):
        facade: RoboColiseumEnvFacade | None = None

        def request_shutdown(self, reason: Any) -> Any:
            res = super().request_shutdown(reason)
            if self.facade is not None:
                self.facade._shutdown_event.set()
            return res

        def evaluate_episode(self, robot_cfg: Any, evaluation: Any) -> None:
            try:
                self.serve_episode(evaluation, robot_cfg=robot_cfg)
            except Exception as exc:
                self.api_core.fatal_error, self.api_core.fatal_exit_code = exc, 1
                raise
            finally:
                self.data_courier.request_stop()

        def serve_episode(self, evaluation: Any, *, robot_cfg: Any = None) -> None:
            if args.episode >= len(self.env.task.instructions):
                raise ValueError("instruction index out of range")
            evaluation.episode_coord["episode_id"] = args.episode
            evaluation.model_type = "RPent"
            self.policy.reset()
            init_hooks, step_hooks, _, _ = get_hook_callbacks(self.policy)
            meta = {
                **{
                    k: getattr(args, k)
                    for k in (
                        "task",
                        "seed",
                        "instance",
                        "episode",
                        "max_episode_steps",
                    )
                },
                "native_has_stepout": _problems_has_stepout(layout / "problems.json"),
            }
            facade = RoboColiseumEnvFacade(
                self.env,
                evaluation,
                meta,
                before_step=step_hooks,
                on_reset=init_hooks,
                robot_cfg=robot_cfg,
            )
            self.facade = facade
            start = time.monotonic()
            self.api_core.request_render()
            try:
                if self.data_courier.stop_requested():
                    raise RuntimeError("shutdown requested before RPC startup")
                self.api_core.pause_physics()
                facade.serve(
                    transport="http",
                    host=args.host,
                    port=args.port,
                    parent_watch=bool(args.parent_watch),
                )
                facade.finalize()
            finally:
                facade.close()
                self.api_core.release_render()
                self.facade = None
                evaluation.end_time = system_utils.get_local_time()
                evaluation.duration = time.monotonic() - start

    app.TaskManager = partial(app.TaskManager, benchmark_factory=LocalBenchmark)
    app.main()


if __name__ == "__main__":
    main()
