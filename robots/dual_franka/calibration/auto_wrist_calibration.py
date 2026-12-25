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

"""Collect and solve both wrist extrinsics with a stationary tabletop ChArUco board."""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import signal
import tempfile
import time
from datetime import datetime
from pathlib import Path
from types import FrameType
from typing import Any

import cv2
import numpy as np
import yaml

from robots.dual_franka.calibration.common import (
    check_camera,
    check_opencv,
    check_state,
    delta,
    transform,
    write_json,
)
from robots.dual_franka.calibration.wrist_calib_aim import (
    board_in_right_base,
    observation_pose,
)
from robots.dual_franka.calibration.wrist_calib_hardware import (
    WristHardware,
    capture_base,
)
from robots.dual_franka.calibration.wrist_calib_solve import solve_session
from robots.dual_franka.calibration.wrist_calib_views import (
    candidate_poses,
    detect_board,
)
from rpent.utils.logging import get_logger

LOG = get_logger("wrist_calibration")
ARMS = ("left", "right")
ROOT = Path(__file__).resolve().parent
MIN_VIEWS = 12


class RejectedView(ValueError):
    """An image that cannot supply an accurate board pose."""


def _save_image(path: Path, bgr: np.ndarray) -> None:
    if not cv2.imwrite(str(path), bgr):
        raise OSError(f"无法保存腕部相机图像 {path}")


def _observe(
    hw: WristHardware,
    arm: str,
    board: dict,
    preview: Path | None = None,
    *,
    manual_capture: bool = False,
) -> tuple[dict, np.ndarray]:
    start = time.time()
    before = hw.read_state()
    check_state(before, manual_capture=manual_capture)
    bgr, camera = hw.capture()
    after = hw.read_state()
    end = time.time()
    check_state(after, manual_capture=manual_capture)
    if manual_capture and (
        before["robot_mode"] != after["robot_mode"]
        or after["robot_time_ms"] <= before["robot_time_ms"]
    ):
        raise ValueError("Mode changed or stale pose, retry when stationary")
    if end - start > 3 or not start <= camera["host_received_s"] <= end:
        raise RuntimeError(f"{arm} 相机帧超出本次静止采样窗口")
    pose = transform(before)
    drift_m, drift_rad = delta(pose, transform(after))
    if drift_m > 0.001 or drift_rad > 0.005:
        raise RuntimeError(f"{arm} 机械臂在曝光前后未保持静止")
    if before["F_T_EE"] != after["F_T_EE"]:
        raise RuntimeError(f"{arm} 末端工具坐标系在曝光前后发生变化")
    if preview is not None:
        _save_image(preview, bgr)
    try:
        detection = detect_board(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), camera, **board)
    except ValueError as exc:
        raise RejectedView(f"{arm} 腕部相机无法可靠识别标定板：{exc}") from exc
    return {
        **detection,
        "arm": arm,
        "calibration_mode": "eye_in_hand",
        "camera": camera,
        "host_start_s": start,
        "host_end_s": end,
        "robot_before": before,
        "robot_after": after,
        f"T_{arm}_base_ee": pose.tolist(),
        "drift_m": drift_m,
        "drift_rad": drift_rad,
    }, bgr


def _same_setup(reference: dict, current: dict) -> None:
    check_camera(current["camera"], reference["camera"])
    if not np.allclose(
        current["robot_before"]["F_T_EE"],
        reference["robot_before"]["F_T_EE"],
        atol=1e-8,
        rtol=0,
    ):
        raise RuntimeError("采样途中末端工具坐标系发生变化")


def _same_anchor(reference: dict, current: dict) -> None:
    _same_setup(reference, current)
    for key, max_m, max_deg in (
        (f"T_{current['arm']}_base_ee", 0.0025, 0.8),
        ("T_camera_board", 0.008, 2.5),
    ):
        moved, rotated = delta(np.asarray(reference[key]), np.asarray(current[key]))
        if moved > max_m or np.degrees(rotated) > max_deg:
            raise RuntimeError(
                f"{current['arm']} 起点复核失败：{key} 相差 {1000 * moved:.1f} mm、"
                f"{np.degrees(rotated):.1f}°。请检查标定板、相机固定和两臂起点。"
            )


def _store_sample(folder: Path, index: int, record: dict, bgr: np.ndarray) -> None:
    with tempfile.TemporaryDirectory(dir=folder, prefix=".sample-") as tmp:
        sample = Path(tmp) / "data"
        sample.mkdir()
        _save_image(sample / "color.png", bgr)
        write_json(sample / "sample.json", {**record, "index": index})
        sample.rename(folder / f"sample_{index:03d}")


def _targets(hw: WristHardware, center: np.ndarray | None = None) -> list[np.ndarray]:
    center = hw.anchor if center is None else center
    kept = []
    for pose in candidate_poses(center)[1:]:
        try:
            hw.validate_sampling_target(center, pose)
        except ValueError as exc:
            LOG.info("跳过超出标定范围的视角：%s", exc)
            continue
        kept.append(pose)
    if len(kept) + 1 < MIN_VIEWS:
        raise RuntimeError(
            f"当前起点只有 {len(kept) + 1} 个可用视角，至少需 {MIN_VIEWS} 个"
        )
    return kept


def _collect(
    rig: dict,
    arm: str,
    folder: Path,
    reference: dict | None,
    board: dict,
    home: np.ndarray,
    observation: np.ndarray | None,
) -> int:
    with WristHardware(rig, arm) as hw:
        dist, angle = delta(home, hw.anchor)
        if dist > 0.0025 or angle > np.deg2rad(0.8):
            raise RuntimeError(f"{arm} 原始位姿在预检之后发生变化，请重新预检")
        if observation is not None:
            hw.approach(observation)
        record, bgr = _observe(hw, arm, board, folder / "sampling_start.png")
        if reference is not None:
            _same_anchor(reference, record)
        reference = record
        targets = _targets(hw)
        _store_sample(folder, 1, record, bgr)
        accepted = 1
        previous = hw.anchor
        rejections = []
        for i, target in enumerate(targets, start=1):
            distance, angle = delta(previous, target)
            if distance > 0.075 or angle > np.deg2rad(28):
                hw.move_to(hw.anchor)
            hw.move_to(target)
            previous = target
            try:
                record, bgr = _observe(hw, arm, board)
            except RejectedView as exc:
                rejections.append({"view": i, "reason": str(exc)})
                write_json(folder / "rejected_views.json", {"views": rejections})
                LOG.info("%s；从已确认的起点尝试下一个视角", exc)
                hw.move_to(hw.anchor)
                anchor_record, _ = _observe(hw, arm, board)
                _same_anchor(reference, anchor_record)
                previous = hw.anchor
                continue
            _same_setup(reference, record)
            accepted += 1
            _store_sample(folder, accepted, record, bgr)
            LOG.info("%s 视角 %d/%d，已采 %d 组", arm, i, len(targets), accepted)
        hw.move_to(hw.anchor)
        final, _ = _observe(hw, arm, board, folder / "return_to_start.png")
        _same_anchor(reference, final)
        if observation is not None:
            hw.return_home()
        return accepted


def _top_center(rig: dict, board: dict, image_path: Path) -> np.ndarray:
    bgr, camera = capture_base(rig)
    _save_image(image_path, bgr)
    try:
        detection = detect_board(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), camera, **board)
    except ValueError as exc:
        raise RuntimeError(
            f"顶置相机未能定位桌面标定板：{exc}。请查看 {image_path}"
        ) from exc
    return board_in_right_base(rig, detection, camera["serial"])


def _run(
    rig: dict,
    session: Path,
    exports: Path,
    board: dict,
    *,
    move: bool,
    summary: dict,
    arms: tuple[str, ...] = ARMS,
) -> None:
    references = {}
    homes = {}
    observations = {}
    center = None
    for arm in arms:
        folder = session / arm
        folder.mkdir()
        with WristHardware(rig, arm) as hw:
            homes[arm] = hw.anchor
            try:
                reference, _ = _observe(hw, arm, board, folder / "start.png")
            except RejectedView as exc:
                if len(arms) == 1:
                    raise RuntimeError(
                        f"{exc}。请将板固定在 {arm} 腕画面中央，预览：{folder / 'start.png'}"
                    ) from exc
                LOG.info("%s；使用顶置相机定位桌面板", exc)
                if center is None:
                    center = _top_center(rig, board, session / "base_start.png")
                goal = observation_pose(rig, arm, hw.anchor, center)
                waypoints = hw.plan_approach(goal)
                _targets(hw, goal)
                observations[arm] = goal
                write_json(
                    folder / "approach_plan.json",
                    {
                        "T_base_ee_start": hw.anchor.tolist(),
                        "board_center_in_right_base_m": center.tolist(),
                        "waypoints": [p.tolist() for p in waypoints],
                    },
                )
                LOG.info(
                    "%s 顶置引导路径通过静态范围检查，共 %d 个路径点",
                    arm,
                    len(waypoints),
                )
            else:
                _targets(hw)
                references[arm] = reference
                write_json(folder / "preflight.json", reference)
                LOG.info("%s 起点通过，识别 %d 个角点", arm, reference["corners"])
    if not move:
        summary.update(status="preflight_passed", top_guided_arms=list(observations))
        LOG.info("静态预检通过，需顶置引导的腕部：%s", ", ".join(observations) or "无")
        return

    for arm in arms:
        folder = session / arm
        if arm in observations:
            current_center = _top_center(
                rig, board, folder / "base_before_approach.png"
            )
            if np.linalg.norm(current_center - center) > 0.008:
                raise RuntimeError(
                    "顶置相机测得板中心变化超过 8 mm，请检查标定板是否固定"
                )
        LOG.info("开始 %s 腕标定，请保持板和另一臂静止", arm)
        count = _collect(
            rig,
            arm,
            folder,
            references.get(arm),
            board,
            homes[arm],
            observations.get(arm),
        )
        report = solve_session(
            folder,
            arm,
            folder / "result",
            expected_serial=str(
                rig["cameras"]["observation"][f"{arm}_wrist"][0]["serial"]
            ),
        )
        summary["arms"][arm] = {
            "samples": count,
            "quality_passed": report["quality_passed"],
        }
        if method := report.get("selected_method"):
            fit = report["methods"][method]
            mm = fit["loo_translation_mm"]["rms"]
            deg = fit["loo_rotation_deg"]["rms"]
            summary["arms"][arm].update(loo_rms_mm=mm, loo_rms_deg=deg)
            LOG.info(
                "%s 留一法 RMS：%.2f mm，%.2f°（%s，%d 组）",
                arm,
                mm,
                deg,
                method,
                count,
            )
        if not report["quality_passed"]:
            LOG.error("%s 质量检查失败：%s", arm, report["reasons"])
    if not all(summary["arms"][arm]["quality_passed"] for arm in arms):
        raise RuntimeError("标定未达到质量门槛，请查看各臂 result/quality_report.json")

    exports.mkdir(parents=True, exist_ok=True)
    destination = exports / session.name
    if len(arms) > 1 and destination.exists():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=exports, prefix=".wrist-") as tmp:
        pair = Path(tmp) / "pair"
        pair.mkdir()
        for arm in arms:
            filename = f"{arm}_wrist_eye_on_hand.yaml"
            shutil.copyfile(session / arm / "result" / filename, pair / filename)
        if len(arms) == 1:
            destination.mkdir(exist_ok=True)
            filename = f"{arms[0]}_wrist_eye_on_hand.yaml"
            os.link(pair / filename, destination / filename)
        else:
            pair.rename(destination)
    summary.update(status="calibrated", exports=str(destination))
    for arm in arms:
        output = destination / f"{arm}_wrist_eye_on_hand.yaml"
        summary["arms"][arm]["yaml"] = str(output)
        LOG.info("%s 外参已导出：%s", arm, output)


def _run_separate(
    rig: dict, session: Path, exports: Path, board: dict, summary: dict
) -> None:
    _run(rig, session, exports, board, move=True, summary=summary, arms=("right",))
    summary["status"] = "awaiting_left_board"
    write_json(session / "summary.json", summary)
    try:
        answer = input(
            "右腕标定完成，已释放双臂控制。请把板固定到左腕画面中央，人员离开运动范围后按回车开始左腕（Ctrl-C 可结束）："
        )
    except EOFError as exc:
        raise RuntimeError(
            "未收到换板确认。右腕结果已保存，左腕可另用 --run --arm left 标定。"
        ) from exc
    if answer.strip().lower() not in ("", "好了", "ready"):
        raise RuntimeError("未确认启动左腕。右腕结果已保存。")
    _run(rig, session, exports, board, move=True, summary=summary, arms=("left",))


def _interrupt(signum: int, frame: FrameType | None) -> None:
    raise KeyboardInterrupt


def main() -> int:
    """Run the bounded tabletop calibration or a stationary preflight."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="静止检查双腕视野与可用姿态")
    mode.add_argument("--run", action="store_true", help="自动顺序移动左、右臂并标定")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--arm", choices=ARMS, help="只标定指定腕，板放在该腕视野内")
    selection.add_argument(
        "--separate", action="store_true", help="先右后左，右腕导出后等待换板确认"
    )
    parser.add_argument("--rig", type=Path, default=ROOT.parent / "config/rig.yaml")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT,
        help="sessions/ 和 exports/ 的上层目录",
    )
    parser.add_argument("--squares-x", type=int, default=6)
    parser.add_argument("--squares-y", type=int, default=8)
    parser.add_argument("--square-m", type=float, default=0.025)
    parser.add_argument("--marker-m", type=float, default=0.018)
    args = parser.parse_args()
    if args.separate and not args.run:
        parser.error(
            "--separate 与 --run 一起使用，静止预检可指定 --check --arm right 或 left"
        )
    board = {
        "squares": (args.squares_x, args.squares_y),
        "square_m": args.square_m,
        "marker_m": args.marker_m,
    }
    if (
        min(board["squares"]) < 3
        or (args.squares_x - 1) * (args.squares_y - 1) < 15
        or not 0 < args.marker_m < args.square_m < float("inf")
    ):
        parser.error(
            "请核实标定板格数、方格和标记边长（米），标定至少需要 15 个内部角点"
        )
    check_opencv()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    signal.signal(signal.SIGTERM, _interrupt)
    rig = yaml.safe_load(args.rig.read_text())
    root = args.output_root.resolve()
    sessions = root / "sessions"
    sessions.mkdir(parents=True, exist_ok=True)
    session = Path(
        tempfile.mkdtemp(
            prefix=datetime.now().strftime("dual-wrist-%Y%m%d-%H%M%S-"), dir=sessions
        )
    )
    summary: dict[str, Any] = {
        "status": "started",
        "rig": str(args.rig.resolve()),
        "arms": {},
    }
    LOG.info("标定会话：%s", session)
    try:
        if args.separate:
            _run_separate(rig, session, root / "exports", board, summary)
        else:
            _run(
                rig,
                session,
                root / "exports",
                board,
                move=args.run,
                summary=summary,
                arms=(args.arm,) if args.arm else ARMS,
            )
    except KeyboardInterrupt:
        summary["status"] = "interrupted"
        LOG.error("标定已中断。已采样本保存在 %s", session)
        return 130
    except Exception as exc:
        summary.update(status="failed", reason=str(exc))
        LOG.error("标定停止：%s。会话：%s", exc, session)
        return 1
    finally:
        write_json(session / "summary.json", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
