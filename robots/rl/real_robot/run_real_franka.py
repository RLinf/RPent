#!/usr/bin/env python3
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

"""Zero-shot RL-v2 deployment runner for real single/dual Franka + Robotiq/Franka-Hand.

Connects an OpenAI/SGLang-compatible VLM server (e.g. SGLang serving Qwen3.8-27B
Base / Stage-1 / Stage-2 / Stage-3 checkpoints, with or without ``--tool-call-parser``)
and the SAM3 segmentation service to ``RealFrankaRLPrimitives`` (2x RealSense RGB-D)
or ``RealDualFrankaRLPrimitives`` (3x RealSense RGB-D) via the battle-tested
``robots.{franka,dual_franka}.env_server`` RPC stack, using the exact ``RLToolkit``,
``EpisodeConversation``, system prompt, and centimetre tool schema trained in RL.

Supports:
  - Direct loading of existing ``robots/{franka,dual_franka}/config/*.yaml``
    (e.g. ``rig.yaml``) as well as ``robots/rl/configs/real_franka_*.yaml``;
  - Dual-arm mount-midpoint General Frame (``--mode dual``) AND single-arm
    ``panda_link0`` General Frame on a dual-arm RPC server (``--mode single
    --active-arm right|left``) or native single-arm ``franka.env_server``;
  - Non-moving live RGB-D & first-turn planning verification via ``--observe-only``.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from robots.rl.envs.real_franka_common import (
    RobotiqGeometryConfig,
    SafetyConfig,
    cli_confirm_move,
)
from robots.rl.envs.real_franka_rpc import (
    build_rpc_franka_backend,
    resolve_rl_franka_config,
)
from robots.rl.real_robot.runner import (
    build_sam3_client,
    run_toolkit_episode,
)
from robots.rl.real_robot.runner import (
    parse_inline_tool_calls as parse_inline_tool_calls,
)
from robots.rl.toolkit import RLToolkit
from rpent.utils.logging import get_logger, init_output_dir

logger = get_logger("real_franka_runner")


class _DryRunMockFrankaEnv:
    """In-memory mock Franka/DualFranka driver matching RPC backend APIs."""

    def __init__(self, *, mode: str, task: str) -> None:
        self._mode = mode
        self._task = task
        self._pose = np.array([0.45, 0.0, 0.30, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self._left_pose = np.array(
            [0.45, 0.0, 0.30, 1.0, 0.0, 0.0, 0.0], dtype=np.float64
        )
        self._right_pose = np.array(
            [0.45, 0.0, 0.30, 1.0, 0.0, 0.0, 0.0], dtype=np.float64
        )
        self._grip = 1.0
        self._left_grip = 1.0
        self._right_grip = 1.0
        self.last_info: dict[str, Any] = {"init_state_id": 0}
        self._intrinsic = np.array(
            [[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    def get_task_language(self) -> str:
        return self._task

    # ---- Single-arm API ----
    def get_tcp_pose(self) -> np.ndarray:
        return self._pose.copy()

    def get_gripper_position(self) -> float:
        return float(self._grip)

    def get_gripper_open(self) -> bool:
        return bool(self._grip >= 0.5)

    def move_to_pose(self, pose_xyzw: np.ndarray) -> None:
        self._pose = np.asarray(pose_xyzw, dtype=np.float64).copy()

    def move_native_pose(
        self, request: dict[str, Any], *, arm: str | None = None
    ) -> dict[str, Any]:
        """Simulate the native pad target without a Franky or hardware connection."""
        from robots.franka.native.tool_frames import ee_to_grasp_tcp
        from robots.rl.envs.real_franka_common import pose_xyzw_to_matrix

        quat = request["quaternion_xyzw"]
        current = self.get_arm_tcp_pose(arm) if arm else self.get_tcp_pose()
        pose = np.r_[request["position_xyz"], current[3:] if quat is None else quat]
        ee_tcp = ee_to_grasp_tcp(request["f_t_ee"], request["grasp_tcp_flange_xyz_m"])
        pose[:3] -= pose_xyzw_to_matrix(pose)[:3, :3] @ ee_tcp[:3, 3]
        if arm:
            self.move_arm_pose(arm, pose)
        else:
            self.move_to_pose(pose)
        return {
            "ok": True,
            "target_reached": True,
            "final_error_m": 0.0,
            "final_error_rad": 0.0,
        }

    def set_gripper(self, *, open: bool) -> None:
        self._grip = 1.0 if open else 0.0

    def set_gripper_width(self, opening: float) -> None:
        self._grip = float(np.clip(opening, 0.0, 1.0))

    def get_live_camera_observation(
        self, requested_key: str | None = None
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        del requested_key
        rgb = np.full((480, 640, 3), 120, dtype=np.uint8)
        depth = np.full((480, 640), 0.65, dtype=np.float32)
        keys = (
            "third_person",
            "wrist_1",
            "base_0_rgb",
            "left_wrist_0_rgb",
            "right_wrist_0_rgb",
        )
        return (
            {k: rgb.copy() for k in keys},
            {k: depth.copy() for k in keys},
        )

    def get_camera_metadata(self) -> dict[str, dict[str, Any]]:
        meta = {"intrinsic_K": self._intrinsic.tolist(), "depth_scale": 1.0}
        keys = (
            "third_person",
            "wrist_1",
            "base_0_rgb",
            "left_wrist_0_rgb",
            "right_wrist_0_rgb",
        )
        return {k: dict(meta) for k in keys}

    # ---- Dual-arm API ----
    def get_arm_tcp_pose(self, arm: str) -> np.ndarray:
        return (self._left_pose if arm == "left" else self._right_pose).copy()

    def get_arm_gripper_position(self, arm: str) -> float:
        return float(self._left_grip if arm == "left" else self._right_grip)

    def move_arm_pose(self, arm: str, pose_xyzw: np.ndarray) -> None:
        arr = np.asarray(pose_xyzw, dtype=np.float64).copy()
        if arm == "left":
            self._left_pose = arr
        else:
            self._right_pose = arr

    def set_arm_gripper(self, arm: str, *, open: bool) -> None:
        val = 1.0 if open else 0.0
        if arm == "left":
            self._left_grip = val
        else:
            self._right_grip = val

    def set_arm_gripper_width(self, arm: str, opening: float) -> None:
        val = float(np.clip(opening, 0.0, 1.0))
        if arm == "left":
            self._left_grip = val
        else:
            self._right_grip = val

    def get_raw_camera_snapshot(
        self, requested_key: str | None = None
    ) -> dict[str, Any]:
        del requested_key
        rgb = np.full((480, 640, 3), 120, dtype=np.uint8)
        depth = np.full((480, 640), 0.65, dtype=np.float32)
        meta = {"intrinsic_K": self._intrinsic.tolist(), "depth_scale": 1.0}
        keys = (
            "d455",
            "left_wrist",
            "right_wrist",
            "base_0_rgb",
            "left_wrist_0_rgb",
            "right_wrist_0_rgb",
        )
        return {
            "raw_frames": {k: rgb.copy() for k in keys},
            "raw_depths": {k: depth.copy() for k in keys},
            "camera_meta": {k: dict(meta) for k in keys},
        }


def _build_hardware_env(cfg: dict[str, Any], *, task: str, dry_run: bool) -> Any:
    mode = str(cfg.get("mode", "single")).lower()
    if mode not in {"single", "dual"}:
        raise ValueError(f"Unsupported mode {mode!r}; expected 'single' or 'dual'.")
    if dry_run:
        logger.warning("Running in --dry-run-mock mode (no physical robot motion).")
        return _DryRunMockFrankaEnv(mode=mode, task=task)
    return build_rpc_franka_backend(cfg, task=task)


def build_toolkit_from_config(
    cfg: dict[str, Any],
    *,
    task: str,
    dry_run: bool = False,
    confirm_override: bool | None = None,
    output_dir: Path | None = None,
    sam3_client: Any = None,
    env_override: Any = None,
) -> RLToolkit:
    """Build a shared RL toolkit with a single-arm or dual-arm Franka backend."""
    cfg = resolve_rl_franka_config(cfg)
    mode = str(cfg.get("mode", "single")).lower()
    env_name = "real_dual_franka" if mode == "dual" else "real_franka"
    robotiq_cfg = RobotiqGeometryConfig.from_mapping(cfg.get("robotiq"))
    safety_cfg = SafetyConfig.from_mapping(cfg.get("safety"))
    confirm = (
        safety_cfg.confirm_before_move
        if confirm_override is None
        else bool(confirm_override)
    )
    if confirm != safety_cfg.confirm_before_move:
        safety_cfg = replace(safety_cfg, confirm_before_move=confirm)
    cameras_cfg = cfg.get("cameras", {})
    raw_keys: dict[str, str] = {}
    calibrations: dict[str, str | np.ndarray] = {}
    for cam_name, cam_spec in cameras_cfg.items():
        if isinstance(cam_spec, dict):
            if cam_spec.get("raw_key"):
                raw_keys[cam_name] = str(cam_spec["raw_key"])
            if cam_spec.get("calibration_yaml") and not dry_run:
                calibrations[cam_name] = str(cam_spec["calibration_yaml"])
            elif dry_run:
                calibrations[cam_name] = np.eye(4, dtype=np.float64)

    inf = cfg.get("inference", {})
    sam3 = (
        sam3_client
        if sam3_client is not None
        else (None if dry_run else build_sam3_client(inf.get("sam3_endpoint")))
    )

    runtime_kwargs: dict[str, Any] = {
        "controller": cfg.get("hardware", {}).get("controller", "impedance"),
        "sam3_client": sam3,
        "robotiq_cfg": robotiq_cfg,
        "safety_cfg": safety_cfg,
        "camera_raw_keys": raw_keys or None,
        "camera_calibrations": calibrations or None,
        "confirm_move_fn": cli_confirm_move if confirm else None,
    }
    if mode == "dual":
        runtime_kwargs["t_right_from_left"] = cfg["t_right_from_left"]
        runtime_kwargs["table_height_in_right_base_m"] = float(
            cfg.get("table_height_in_right_base_m", 0.0)
        )
    else:
        runtime_kwargs["table_height_above_base_m"] = float(
            cfg.get("table_height_above_base_m", 0.0)
        )

    hw_env = (
        env_override
        if env_override is not None
        else _build_hardware_env(cfg, task=task, dry_run=dry_run)
    )
    runtime_kwargs["env"] = hw_env
    try:
        return RLToolkit(
            runtime_kwargs=runtime_kwargs,
            environment=env_name,
            output_dir=output_dir,
            record_artifacts=output_dir is not None,
            image_size=int(inf.get("image_size", 512)),
            max_actions_per_call=int(inf.get("max_actions_per_call", 4)),
            reasoning=bool(inf.get("thinking", True)),
            include_jaw_mm=bool(inf.get("include_jaw_mm", True)),
        )
    except BaseException:
        if env_override is None and not dry_run:
            hw_env.close()
        raise


def run_real_episode(
    cfg: dict[str, Any],
    *,
    task: str,
    dry_run: bool = False,
    record_origin: bool = False,
    observe_only: bool = False,
    confirm_override: bool | None = None,
    max_turns_override: int | None = None,
    output_dir: Path | None = None,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Run the shared episode loop within the optional camera recording session."""
    cfg = resolve_rl_franka_config(cfg)
    if observe_only:
        cfg.setdefault("hardware", {})["reset_on_connect"] = False
    inf = cfg.get("inference", {})
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
    init_output_dir(output_dir, file_log=(output_dir is not None))

    with ExitStack() as stack:
        if record_origin:
            from robots.dual_franka.env_client import DualFrankaEnvClient
            from rpent.utils.rpc import RpcError, make_rpc_client

            endpoint = cfg.get("hardware", {}).get("env_endpoint")
            if dry_run or not endpoint or output_dir is None:
                raise ValueError(
                    "--record-origin requires --output-dir and a running local dual-Franka RPC"
                )
            client = DualFrankaEnvClient(
                make_rpc_client(endpoint), reset_on_connect=False
            )
            # Metadata alone does not poll the Cartesian trackers. Surface an
            # earlier control failure before starting any video encoders.
            try:
                client.get_robot_state()
            except RpcError as exc:
                raise RuntimeError(
                    "Arm state unavailable before recording. Check the rig and run "
                    "bash robots/rl/real_robot/real_franka/start_env_server.sh before retrying."
                ) from exc
            stack.enter_context(client.record_origin(output_dir))
        toolkit = build_toolkit_from_config(
            cfg,
            task=task,
            dry_run=dry_run,
            confirm_override=confirm_override,
            output_dir=output_dir,
        )
        outcome = run_toolkit_episode(
            toolkit,
            inf,
            task=task,
            observe_only=observe_only,
            max_turns_override=max_turns_override,
            output_dir=output_dir,
            api_key=api_key,
            stop_on_infrastructure_error=True,
            rollout_metadata={"controller": toolkit._primitives.controller},
        )
        endpoint = cfg.get("hardware", {}).get("env_endpoint")
        if (
            not dry_run
            and endpoint
            and outcome.get("stop_reason") == "infrastructure_error"
        ):
            from rpent.utils.rpc import make_rpc_client

            # An external RPC outlives the episode. Sample its current status once.
            try:
                meta = make_rpc_client(endpoint).call("env.get_env_meta", timeout_s=5)
                logger.info(
                    "Controller status after episode: %s", meta.get("controller_fault")
                )
            except Exception as exc:
                logger.warning(
                    "Could not read controller status after episode: %s", exc
                )
        return outcome


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run zero-shot RPent RL-v2 VLM agent on real single/dual Franka."
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to RL-v2 Franka YAML or robots/{franka,dual_franka}/config/rig.yaml.",
    )
    parser.add_argument(
        "--task", required=True, help="Natural language task instruction."
    )
    parser.add_argument(
        "--mode",
        choices=["single", "dual"],
        default=None,
        help="Override single-arm vs dual-arm RL schema (e.g. run single-arm on dual rig).",
    )
    parser.add_argument(
        "--active-arm",
        choices=["left", "right"],
        default=None,
        help="Active arm ('left' or 'right') when running --mode single on a dual-arm rig.",
    )
    parser.add_argument(
        "--env-endpoint",
        default=None,
        help="Connect to an already-running Franka/Dual-Franka RPC env_server (e.g. http://127.0.0.1:18081).",
    )
    parser.add_argument(
        "--model-url",
        default=None,
        help="Override VLM OpenAI-compatible /v1 URL (e.g. http://127.0.0.1:30110/v1).",
    )
    parser.add_argument(
        "--model-name",
        default=None,
        help="Override served model name (e.g. Qwen3.8-27B-Step60).",
    )
    parser.add_argument(
        "--sam3-endpoint",
        default=None,
        help="Override SAM3 RPC server URL (e.g. http://127.0.0.1:44879).",
    )
    parser.add_argument(
        "--max-parallel-read-calls",
        type=int,
        default=None,
        help="Override parallel segment/back_project limit (1 = single-tool-per-turn, 8 = 3-tier).",
    )
    parser.add_argument(
        "--record-origin",
        action="store_true",
        help="Record real-time overview and both wrist RGB videos in addition to episode.mp4.",
    )
    parser.add_argument(
        "--output-dir", default=None, help="Directory to save RGB-D/step artifacts."
    )
    parser.add_argument("--max-turns", type=int, default=None)
    parser.add_argument(
        "--max-response-tokens",
        "--max-tokens",
        dest="max_tokens",
        type=int,
        default=None,
        help="Override per-turn max response tokens sent to VLM (default: 8192).",
    )
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional sampling seed forwarded to OpenAI/SGLang API (default: None).",
    )
    parser.add_argument("--api-key", default=None)
    parser.add_argument(
        "--confirm-before-move",
        dest="confirm",
        action="store_true",
        default=None,
        help="Require interactive operator confirmation before every move_to.",
    )
    parser.add_argument(
        "--no-confirm",
        dest="confirm",
        action="store_false",
        help="Disable interactive move confirmation (autonomous motion).",
    )
    parser.add_argument(
        "--observe-only",
        action="store_true",
        help="Allow read-only observation/segment/back_project turns but stop before physical execute_actions.",
    )
    parser.add_argument(
        "--dry-run-mock",
        action="store_true",
        help="Use mock in-memory Franka env instead of connecting to real hardware.",
    )
    parser.add_argument(
        "--controller",
        choices=("impedance", "waypoint"),
        help="Cartesian motion controller for single and dual arms (default: impedance).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    cfg_path = Path(args.config).expanduser().resolve()
    raw_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg = resolve_rl_franka_config(
        raw_cfg,
        config_path=cfg_path,
        mode_override=args.mode,
        active_arm_override=args.active_arm,
        env_endpoint_override=args.env_endpoint,
    )
    inf = cfg.setdefault("inference", {})
    if args.controller:
        cfg.setdefault("hardware", {})["controller"] = args.controller
    if args.model_url:
        inf["model_url"] = args.model_url
    if args.model_name:
        inf["model_name"] = args.model_name
    if args.sam3_endpoint:
        inf["sam3_endpoint"] = args.sam3_endpoint
    if args.max_parallel_read_calls is not None:
        inf["max_parallel_read_calls"] = int(args.max_parallel_read_calls)
    if args.temperature is not None:
        inf["temperature"] = float(args.temperature)
    if args.top_p is not None:
        inf["top_p"] = float(args.top_p)
    if args.top_k is not None:
        inf["top_k"] = int(args.top_k)
    if args.seed is not None:
        inf["seed"] = int(args.seed)
    if args.max_tokens is not None:
        inf["max_tokens"] = int(args.max_tokens)

    out = Path(args.output_dir) if args.output_dir else None
    run_real_episode(
        cfg,
        task=args.task,
        dry_run=args.dry_run_mock,
        record_origin=args.record_origin,
        observe_only=args.observe_only,
        confirm_override=args.confirm,
        max_turns_override=args.max_turns,
        output_dir=out,
        api_key=args.api_key,
    )


if __name__ == "__main__":
    main()
