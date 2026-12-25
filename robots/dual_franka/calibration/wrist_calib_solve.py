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
"""Fit a wrist camera to its Franka O_T_EE frame from stationary board captures."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

if __package__:
    from . import common
else:
    import common


# Internal consistency limits for centimetre-scale tabletop localization.
# Independent physical checks must still establish application accuracy.
LIMITS = {
    "min_samples": 10,
    "min_second_axis_rms_deg": 3.0,
    "loo_translation_rms_mm": 10.0,
    "loo_translation_max_mm": 20.0,
    "loo_rotation_rms_deg": 2.0,
    "loo_rotation_max_deg": 4.0,
}


def _read_samples(session: Path, arm: str, serial: str | None) -> tuple:
    if arm not in ("left", "right"):
        raise ValueError(f"Expected left or right arm, got {arm!r}")
    paths = sorted(session.glob("sample_*/sample.json"))
    if len(paths) < LIMITS["min_samples"]:
        raise ValueError(
            f"Need at least {LIMITS['min_samples']} samples, got {len(paths)}"
        )
    raw_records = [path.read_bytes() for path in paths]
    data = [json.loads(raw) for raw in raw_records]
    hashes = {
        str(path.relative_to(session)): hashlib.sha256(raw).hexdigest()
        for path, raw in zip(paths, raw_records)
    }
    reference = data[0]
    reference_ee = reference["robot_before"]["F_T_EE"]
    board = reference["board"]
    if not 0 < board["marker_m"] < board["square_m"] < float("inf"):
        raise ValueError("Expected positive marker and square side lengths in metres")
    expected_serial = serial or reference["camera"]["serial"]
    if not expected_serial:
        raise ValueError("Expected a wrist camera serial number")
    arms, boards = [], []
    for path, sample in zip(paths, data):
        camera = sample["camera"]
        if (
            sample["calibration_mode"] != "eye_in_hand"
            or sample["arm"] != arm
            or camera["serial"] != expected_serial
            or sample["board"] != board
        ):
            raise ValueError(f"{path}: unexpected arm, mode, camera serial or board")
        common.check_camera(camera, reference["camera"])
        for name in ("robot_before", "robot_after"):
            reading = sample[name]
            common.check_state(
                reading, manual_capture=sample.get("manual_capture") is True
            )
            if not np.allclose(reading["F_T_EE"], reference_ee, atol=1e-8, rtol=0):
                raise ValueError(f"{path}: flange-to-EE setting changed")
        pose = common.rigid_transform(sample[f"T_{arm}_base_ee"], str(path))
        if not np.allclose(
            pose, common.transform(sample["robot_before"]), atol=1e-8, rtol=0
        ):
            raise ValueError(f"{path}: stored arm pose differs from robot_before")
        distance, angle = common.delta(pose, common.transform(sample["robot_after"]))
        if distance > 0.001 or angle > 0.005:
            raise ValueError(f"{path}: arm moved during acquisition")
        if not isinstance(sample["corners"], int) or not (
            sample["corners"] >= 15 and 0 <= sample["reprojection_rms_px"] <= 1.0
        ):
            raise ValueError(
                f"{path}: insufficient corners or excessive reprojection error"
            )
        image = cv2.imread(str(path.parent / "color.png"))
        if image is None or image.shape[:2] != (camera["height"], camera["width"]):
            raise ValueError(f"{path}: missing or wrong-sized color.png")
        board_pose = common.rigid_transform(sample["T_camera_board"], str(path))
        if board_pose[2, 3] <= 0:
            raise ValueError(f"{path}: board is behind the camera")
        arms.append(pose)
        boards.append(board_pose)
    return paths, hashes, data, np.asarray(arms), np.asarray(boards)


def _axis_spread(poses: common.Array) -> common.Array:
    rotations = Rotation.from_matrix(poses[:, :3, :3])
    relative = (rotations.mean().inv() * rotations).as_rotvec()
    return np.rad2deg(np.linalg.svd(relative, compute_uv=False) / np.sqrt(len(poses)))


def _fit(arms: common.Array, boards: common.Array, method: str) -> tuple:
    # O_T_EE @ EE_T_camera @ camera_T_board is constant for a stationary board.
    rotation, translation = cv2.calibrateHandEye(
        arms[:, :3, :3],
        arms[:, :3, 3],
        boards[:, :3, :3],
        boards[:, :3, 3],
        method=getattr(cv2, f"CALIB_HAND_EYE_{method}"),
    )
    extrinsic = np.eye(4)
    extrinsic[:3, :3], extrinsic[:3, 3] = rotation, translation.ravel()
    common.rigid_transform(extrinsic, method)
    board_estimates = arms @ extrinsic @ boards
    return extrinsic, common.mean_pose(board_estimates)


def _score(arms: common.Array, boards: common.Array, method: str) -> dict:
    extrinsic, fixed = _fit(arms, boards, method)
    train_t, train_r = common.errors(arms @ extrinsic @ boards, fixed)
    translations, rotations = [], []
    for index in range(len(arms)):
        keep = np.arange(len(arms)) != index
        other, reference = _fit(arms[keep], boards[keep], method)
        estimate = arms[index] @ other @ boards[index]
        distance, angle = common.delta(estimate, reference)
        translations.append(distance * 1000)
        rotations.append(np.rad2deg(angle))
    return {
        "T_ee_camera": extrinsic.tolist(),
        "T_base_board": fixed.tolist(),
        "training_translation_mm": common.stats(train_t),
        "training_rotation_deg": common.stats(train_r),
        "loo_translation_mm": common.stats(translations),
        "loo_rotation_deg": common.stats(rotations),
    }


def _outliers(ids: list[str], stats: dict) -> dict:
    values = np.array(stats["values"])
    median = np.median(values)
    q1, q3 = np.percentile(values, (25, 75))
    iqr_limit = float(q3 + 1.5 * (q3 - q1))
    mad = float(np.median(np.abs(values - median)))
    # Numerical noise in exact synthetic poses must not flag perfect fits.
    mad_limit = float(median + 3.5 * mad / 0.67449)
    return {
        "median": float(median),
        "mad": mad,
        "iqr_upper": iqr_limit,
        "mad_upper": mad_limit,
        "above_iqr": [name for name, v in zip(ids, values) if v > iqr_limit + 1e-8],
        "above_mad": [name for name, v in zip(ids, values) if v > mad_limit + 1e-8],
    }


def _reasons(score: dict) -> list[str]:
    reasons = []
    for unit, name in (("mm", "translation"), ("deg", "rotation")):
        for metric in ("rms", "max"):
            key = f"loo_{name}_{metric}_{unit}"
            measured = score[f"loo_{name}_{unit}"][metric]
            if measured > LIMITS[key]:
                reasons.append(f"{key} {measured:.3f} exceeds {LIMITS[key]:.3f}")
    return reasons


def _evaluate(session: Path, arm: str, serial: str | None, report: dict) -> None:
    paths, hashes, samples, arms, boards = _read_samples(session, arm, serial)
    ids = [p.parent.name for p in paths]
    report.update(
        camera_serial=samples[0]["camera"]["serial"],
        sample_count=len(paths),
        sample_ids=ids,
        source_hashes=hashes,
        F_T_EE=samples[0]["robot_before"]["F_T_EE"],
        board=samples[0]["board"],
        camera_intrinsics={
            k: samples[0]["camera"][k]
            for k in ("K", "distortion", "distortion_model", "width", "height")
        },
        image_reprojection_px=common.stats([s["reprojection_rms_px"] for s in samples]),
    )
    # Verify every training fold. One unique tilted pose can make the full
    # dataset appear observable while its held-out fit remains unconstrained.
    for poses, name in ((arms, "arm"), (boards, "board")):
        spread = _axis_spread(poses)
        weakest = min(
            _axis_spread(np.delete(poses, i, axis=0))[1] for i in range(len(poses))
        )
        report[f"{name}_rotation_spread_deg"] = spread.tolist()
        report[f"{name}_weakest_fold_second_axis_deg"] = float(weakest)
        if weakest < LIMITS["min_second_axis_rms_deg"]:
            raise ValueError(
                f"{name}: insufficient multi-axis rotation in held-out fits ({weakest:.2f} deg)"
            )
    valid = {}
    for method in common.METHODS:
        try:
            score = _score(arms, boards, method)
            score["reasons"] = _reasons(score)
            valid[method] = score
            report["methods"][method] = score
        except (cv2.error, ValueError, np.linalg.LinAlgError) as exc:
            report["methods"][method] = {"error": str(exc)}
    if not valid:
        raise ValueError("No hand-eye method produced finite full and held-out fits")
    eligible = [method for method, score in valid.items() if not score["reasons"]]
    selected = min(
        eligible or valid, key=lambda m: valid[m]["loo_translation_mm"]["rms"]
    )
    score = valid[selected]
    report.update(
        selected_method=selected,
        reasons=score["reasons"],
        outliers={
            key: _outliers(ids, score[key])
            for key in ("loo_translation_mm", "loo_rotation_deg")
        },
        quality_passed=bool(eligible),
        status="candidate_requires_independent_validation" if eligible else "failed",
    )


def solve_session(
    session: Path, arm: str, output_dir: Path, *, expected_serial: str | None = None
) -> dict:
    """Fit a stationary-board wrist session and export a passing candidate.

    Args:
        session: Directory containing sample_*/sample.json and color.png pairs.
        arm: Physical arm that carries the camera, either left or right.
        output_dir: Result directory without an existing report or wrist YAML.
        expected_serial: Optional camera identity required for this rig.

    Returns:
        Quality report with per-sample leave-one-out errors and quality_passed.
    """
    session, output_dir = Path(session), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    yaml_path = output_dir / f"{arm}_wrist_eye_on_hand.yaml"
    report_path = output_dir / "quality_report.json"
    if yaml_path.exists():
        raise FileExistsError(yaml_path)
    # Reserve each result directory exclusively, even for failed runs.
    with report_path.open("x", encoding="utf-8") as stream:
        json.dump({"status": "running", "quality_passed": False}, stream)
    report = {
        "session": str(session.resolve()),
        "arm": arm,
        "calibration_mode": "eye_in_hand",
        "limits": dict(LIMITS),
        "sample_count": len(list(session.glob("sample_*/sample.json"))),
        "quality_passed": False,
        "status": "failed",
        "methods": {},
        "reasons": [],
    }
    try:
        _evaluate(session, arm, expected_serial, report)
    except (
        ValueError,
        KeyError,
        TypeError,
        OSError,
        cv2.error,
        np.linalg.LinAlgError,
    ) as exc:
        report["reasons"] = [str(exc)]
    payload = None
    if report["quality_passed"]:
        serial = report["camera_serial"]
        pose = np.array(report["methods"][report["selected_method"]]["T_ee_camera"])
        values = np.r_[pose[:3, 3], Rotation.from_matrix(pose[:3, :3]).as_quat()]
        payload = {
            "arm": arm,
            "parameters": {
                "eye_on_hand": True,
                "robot_base_frame": f"{arm}_base",
                "robot_effector_frame": f"{arm}_ee_O_T_EE",
                "tracking_base_frame": f"{arm}_wrist_{serial}_color_optical_frame",
                "tracking_marker_frame": "charuco_board",
            },
            "transformation": dict(
                zip(("x", "y", "z", "qx", "qy", "qz", "qw"), map(float, values))
            ),
            "calibration_status": report["status"],
            "camera_serial": serial,
            "source_report": str(report_path.resolve()),
        }
    # Publish complete files. A reader can treat the final report as the
    # completion marker for both the report and its corresponding YAML.
    with TemporaryDirectory(dir=output_dir) as scratch:
        staged_report = Path(scratch) / report_path.name
        common.write_json(staged_report, report)
        if payload is not None:
            staged_yaml = Path(scratch) / yaml_path.name
            staged_yaml.write_text(
                yaml.safe_dump(payload, sort_keys=False), encoding="utf-8"
            )
            yaml_path.hardlink_to(staged_yaml)
        staged_report.replace(report_path)
    return report


def main() -> None:
    """Recompute a wrist calibration from recorded samples without physical I/O."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--arm", required=True, choices=("left", "right"))
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--camera-serial")
    args = parser.parse_args()
    report = solve_session(
        args.session, args.arm, args.output_dir, expected_serial=args.camera_serial
    )
    if not report["quality_passed"]:
        parser.exit(2, "; ".join(report["reasons"]) + "\n")


if __name__ == "__main__":
    main()
