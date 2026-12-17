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

"""Policy-only evaluation of the SO-101 VLA from the trained start poses.

No planner is involved: each trial returns the arm to one of the five start
poses the policy was trained from, runs the Pi0.5 policy closed-loop, and asks
the operator to judge the outcome. Results go to a JSONL file and a summary
with Wilson confidence intervals, so two conditions (for example two container
colours) can be compared on equal terms.

Run it by hand with the RPent services up (env server on 18200, VLA on
18201); pytest does not collect it::

    python -m tests.e2e_tests.so101.vla_eval --container red --object marker \\
        --anchors 0 0.45 -0.45 --trials 10

Keep everything but the condition under test fixed between runs: container
position and size, object, lighting, and the instruction string.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from robots.so101.tools import (
    GRIPPER_CERTAIN,
    GRIPPER_EMPTY,
    STUCK_CHUNKS,
    STUCK_JOINT_DELTA_RAD,
    refuse_diverged_actions,
)

#: The five start poses the policy was trained from: pan, with the elbow at the
#: reset pose. Negative pan turns toward the arm's left.
ANCHOR_PANS = (-0.9, -0.45, 0.0, 0.45, 0.9)
#: Where to put the object for each anchor so it is inside the policy's crop.
PLACEMENT_HINT = {
    -0.9: "left, 0.24-0.32 m from the base, 45-65 deg off straight ahead",
    -0.45: "left, 0.20-0.30 m, 20-45 deg",
    0.0: "straight ahead, 0.20-0.28 m, within 20 deg",
    0.45: "right, 0.20-0.30 m, 20-45 deg",
    0.9: "right, 0.24-0.32 m, 45-65 deg",
}
#: The instruction the policy was trained with; any other string is untested.
TRAINED_INSTRUCTION = "Pick up the object and place it in the box."
#: What the operator can answer after a trial.
OUTCOMES = {
    "s": "success",
    "g": "grasp_failed",
    "p": "place_failed",
    "x": "invalid",
}
#: About twice the 90th percentile of the training episodes (156 steps).
DEFAULT_MAX_CHUNKS = 15


def wilson_interval(
    successes: int, trials: int, z: float = 1.96
) -> tuple[float, float]:
    """Return the Wilson score interval for a success rate.

    Unlike the normal approximation it stays inside [0, 1] and is honest at the
    small counts a real-robot evaluation has.
    """
    if trials <= 0:
        return 0.0, 1.0
    p = successes / trials
    denominator = 1.0 + z * z / trials
    centre = (p + z * z / (2 * trials)) / denominator
    half = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials))
    return max(0.0, centre - half / denominator), min(1.0, centre + half / denominator)


def summarize(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate trial records per anchor and overall, leaving out invalid ones."""
    valid = [item for item in records if item["outcome"] != "invalid"]

    def block(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
        wins = sum(item["outcome"] == "success" for item in items)
        low, high = wilson_interval(wins, len(items))
        return {
            "trials": len(items),
            "success": wins,
            "rate": wins / len(items) if items else None,
            "ci95": [round(low, 3), round(high, 3)],
            "grasp_failed": sum(item["outcome"] == "grasp_failed" for item in items),
            "place_failed": sum(item["outcome"] == "place_failed" for item in items),
        }

    by_anchor: dict[float, list[dict[str, Any]]] = defaultdict(list)
    for item in valid:
        by_anchor[item["anchor_pan"]].append(item)
    return {
        "overall": block(valid),
        "invalid": len(records) - len(valid),
        "by_anchor": {
            f"{pan:+.2f}": block(items) for pan, items in sorted(by_anchor.items())
        },
    }


def soften(observation: dict[str, Any], sigma: float) -> dict[str, Any]:
    """Return the observation with the policy image Gaussian-blurred by ``sigma``.

    The training data from the first collection is much softer than what the
    camera delivers now (about 9x lower Laplacian variance on the gripper, which
    is rigid to the camera, so it is not motion blur). Sigma 0.75 puts a current
    frame at the old data's sharpness and 0.5 at the newer data's. Evaluating
    with and without it shows whether that gap costs grasps.
    """
    if sigma <= 0.0:
        return observation
    import cv2

    softened = dict(observation)
    softened["main_images"] = cv2.GaussianBlur(
        np.asarray(observation["main_images"], dtype=np.uint8), (0, 0), sigma
    )
    return softened


def _joint_limits(env: Any) -> np.ndarray | None:
    state = env.get_robot_state()
    reported = state.get("joint_limits") if isinstance(state, dict) else None
    if not isinstance(reported, dict):
        return None
    low = np.asarray(reported["low"], dtype=np.float64)
    high = np.asarray(reported["high"], dtype=np.float64)
    if low.shape != (5,) or high.shape != (5,):
        return None
    return np.column_stack([low, high])


def run_trial(
    env: Any,
    model: Any,
    instruction: str,
    max_chunks: int,
    blur_sigma: float = 0.0,
    masker: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    *,
    gripper_empty: float = GRIPPER_EMPTY,
) -> dict[str, Any]:
    """Run the policy closed-loop from the current pose and report what it did.

    It does not stop on an empty grasp: the policy retries by itself, and
    ending the trial there would score it as worse than it is. It stops only
    when the joints stop moving, the episode ends, or the chunk budget runs out.
    """
    observation = dict(env.get_observation())
    limits = _joint_limits(env)
    joints = np.asarray(observation["states"])[:5]
    gripper_peak = float(np.asarray(observation["states"])[-1])
    gripper = gripper_peak
    still = 0
    stop_reason = "max_chunks"
    executed = 0
    started = time.monotonic()
    for executed in range(1, max_chunks + 1):
        observation["task_descriptions"] = instruction
        policy_input = soften(observation, blur_sigma)
        if masker is not None:
            policy_input = masker(policy_input)
        actions = model.predict(policy_input, options={"mode": "eval"})
        if limits is not None:
            refuse_diverged_actions(actions, limits)
        result = env.chunk_step(actions)
        observation = dict(result["observation"])
        states = np.asarray(observation["states"])
        gripper = float(states[-1])
        gripper_peak = max(gripper_peak, gripper)
        if result.get("terminated") or result.get("truncated"):
            stop_reason = "episode_end"
            break
        moved = states[:5]
        still = (
            still + 1
            if float(np.max(np.abs(moved - joints))) < STUCK_JOINT_DELTA_RAD
            else 0
        )
        joints = moved
        if still >= STUCK_CHUNKS:
            stop_reason = "stuck"
            break
    return {
        "chunks": executed,
        "stop_reason": stop_reason,
        "gripper_peak": round(gripper_peak, 3),
        "gripper_end": round(gripper, 3),
        "closed_on_nothing": gripper_peak > 0.15 and gripper < gripper_empty,
        "seconds": round(time.monotonic() - started, 1),
    }


def go_to_start(
    env: Any, pan: float, *, gripper_certain: float = GRIPPER_CERTAIN
) -> None:
    """Return to the reset pose, then turn only the shoulder to the anchor pan."""
    opening = float(env.get_robot_state()["gripper_position"])
    if opening >= gripper_certain:
        answer = input(
            f"gripper opening {opening:.2f}; it may still hold the previous object."
            "Remove the object, then press Enter to continue (q to end): "
        )
        if answer.strip().lower() == "q":
            raise KeyboardInterrupt
    rest = env.go_to_rest()
    if not isinstance(rest, dict) or rest.get("ok") is False:
        reason = rest.get("refused") if isinstance(rest, dict) else rest
        raise RuntimeError(f"go_to_rest failed: {reason}")
    if "robot_state" not in rest:
        raise RuntimeError("go_to_rest returned no robot_state")
    joints = list(rest["robot_state"]["joint_position"])
    if abs(float(joints[0]) - float(pan)) > 1e-9:
        joints[0] = float(pan)
        moved = env.goto_joints(joints)
        if isinstance(moved, dict) and moved.get("ok") is False:
            raise RuntimeError(
                f"goto_joints to pan {pan:+.2f} failed: "
                f"{moved.get('refused') or 'unknown error'}"
            )


def ask_outcome() -> tuple[str, str]:
    """Prompt for the verdict until it is one of the known letters."""
    while True:
        answer = (
            input(
                "Outcome? [s] success  [g] not grasped  [p] grasped but not placed  [x] invalid (hardware/operator error) : "
            )
            .strip()
            .lower()
        )
        if answer[:1] in OUTCOMES:
            note = input("Note (optional, Enter to skip): ").strip()
            return OUTCOMES[answer[:1]], note
        print("Enter s / g / p / x")


def save_end_frame(env: Any, directory: Path, name: str) -> str | None:
    """Store the native wrist frame at the end of a trial, if the server has one."""
    import imageio.v3 as iio

    try:
        frame = np.asarray(env.get_raw_frames()["wrist_1"])
    except Exception:  # noqa: BLE001 - a missing preview frame must not end a trial
        return None
    path = directory / f"{name}.png"
    iio.imwrite(path, frame[..., ::-1])
    return path.name


def print_summary(summary: dict[str, Any]) -> None:
    def line(label: str, item: dict[str, Any]) -> str:
        if not item["trials"]:
            return f"  {label:>8}: no valid trials"
        low, high = item["ci95"]
        return (
            f"  {label:>8}: {item['success']}/{item['trials']} = "
            f"{item['rate'] * 100:.0f}%  (95% CI {low * 100:.0f}-{high * 100:.0f}%)  "
            f"not grasped {item['grasp_failed']}, not placed {item['place_failed']}"
        )

    print("\n=== Summary ===")
    print(line("overall", summary["overall"]))
    for pan, item in summary["by_anchor"].items():
        print(line(f"pan {pan}", item))
    if summary["invalid"]:
        print(f"  {summary['invalid']} invalid trial(s) excluded")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--env", default="http://127.0.0.1:18200")
    parser.add_argument("--vla", default="http://127.0.0.1:18201")
    parser.add_argument(
        "--container",
        required=True,
        help="container colour or name, recorded in the results",
    )
    parser.add_argument(
        "--object",
        default="unspecified",
        help="object being grasped, recorded in the results",
    )
    parser.add_argument(
        "--anchors",
        type=float,
        nargs="+",
        default=list(ANCHOR_PANS),
        help=f"start pans to evaluate; each must be one of {ANCHOR_PANS}",
    )
    parser.add_argument("--trials", type=int, default=10, help="trials per start pan")
    parser.add_argument("--chunks", type=int, default=DEFAULT_MAX_CHUNKS)
    parser.add_argument("--instruction", default=TRAINED_INSTRUCTION)
    parser.add_argument(
        "--blur",
        type=float,
        default=0.0,
        help="Gaussian blur sigma applied to the policy image. 0.75 matches the old data's sharpness, 0.5 the newer data's; use it to A/B the sharpness gap",
    )
    parser.add_argument(
        "--mask",
        action="append",
        default=[],
        metavar="PROMPT",
        help="SAM3 prompt for something the policy may see (target, container); "
        "everything else but the gripper is replaced by the table colour. Repeatable",
    )
    parser.add_argument(
        "--gripper-point",
        action="append",
        default=["430,240", "420,400"],
        metavar="ROW,COL",
        help="native-frame pixels on the gripper jaws, kept visible when masking",
    )
    parser.add_argument("--sam3", default="http://127.0.0.1:18202")
    parser.add_argument(
        "--robot-config",
        default=None,
        help="robot configuration used to read the configured gripper thresholds",
    )
    parser.add_argument("--out", default="logs/vla_eval")
    args = parser.parse_args(argv)

    unknown = [
        pan for pan in args.anchors if min(abs(pan - a) for a in ANCHOR_PANS) > 1e-6
    ]
    if unknown:
        parser.error(f"--anchors must be among {ANCHOR_PANS}, got {unknown}")
    if args.instruction != TRAINED_INSTRUCTION:
        print(
            f"Warning: the instruction differs from the trained {TRAINED_INSTRUCTION!r}; results are not comparable to the training condition"
        )

    from components.models.openpi.client import Pi05VLAClient
    from robots.so101.env_client import SO101EnvClient
    from rpent.utils.rpc.http_rpc import HttpRpcClient

    gripper_empty, gripper_certain = GRIPPER_EMPTY, GRIPPER_CERTAIN
    if args.robot_config:
        from robots.so101.runtime_config import get_gripper_openings

        gripper_empty, gripper_certain = get_gripper_openings(args.robot_config)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    tag = (f"_blur{args.blur:g}" if args.blur else "") + (
        "_masked" if args.mask else ""
    )
    directory = Path(args.out) / f"{stamp}_{args.container}{tag}"
    directory.mkdir(parents=True, exist_ok=False)
    results = directory / "trials.jsonl"

    env = SO101EnvClient(HttpRpcClient(args.env), reset_on_connect=False)
    model = Pi05VLAClient(HttpRpcClient(args.vla), embodiment="so101")
    masker = None
    if args.mask:
        from components.models.sam3.client import Sam3Client
        from robots.so101.policy_mask import PolicyMasker

        points = [
            tuple(int(value) for value in text.split(","))
            for text in args.gripper_point
        ]
        masker = PolicyMasker(
            Sam3Client(HttpRpcClient(args.sam3)),
            env,
            points,
            prompts=args.mask,
            keep_only=True,
        )
    print("VLA:", model.status())
    print(f"container {args.container}, object {args.object}, output {directory}")
    # The gym wrapper under the env server needs one reset before the first step.
    env.reset()

    records: list[dict[str, Any]] = []
    try:
        for pan in args.anchors:
            anchor = min(ANCHOR_PANS, key=lambda a: abs(a - pan))
            for trial in range(1, args.trials + 1):
                print(f"\n--- start pan {anchor:+.2f}  trial {trial}/{args.trials} ---")
                print(
                    f"Place the object: {PLACEMENT_HINT[anchor]}; keep the container where it was during training"
                )
                if input("Press Enter when ready (q to end): ").strip().lower() == "q":
                    raise KeyboardInterrupt
                go_to_start(env, anchor, gripper_certain=gripper_certain)
                if masker is not None:
                    masker.dump_dir = directory
                    masker.dump_label = f"mask_pan{anchor:+.2f}_{trial:02d}"
                    masker.calls = 0
                    masker.masked = 0
                    masker.unmasked = 0
                    masker.found_counts = dict.fromkeys(args.mask, 0)
                trial_result = run_trial(
                    env,
                    model,
                    args.instruction,
                    args.chunks,
                    blur_sigma=args.blur,
                    masker=masker,
                    gripper_empty=gripper_empty,
                )
                frame = save_end_frame(env, directory, f"pan{anchor:+.2f}_{trial:02d}")
                print(
                    f"  ran {trial_result['chunks']} chunk(s), stop reason {trial_result['stop_reason']}, "
                    f"gripper peak {trial_result['gripper_peak']}, "
                    f"{'possibly closed on nothing' if trial_result['closed_on_nothing'] else ''}"
                )
                outcome, note = ask_outcome()
                record = {
                    "time": datetime.now().isoformat(timespec="seconds"),
                    "container": args.container,
                    "object": args.object,
                    "anchor_pan": anchor,
                    "trial": trial,
                    "outcome": outcome,
                    "note": note,
                    "end_frame": frame,
                    "blur_sigma": args.blur,
                    "mask": args.mask,
                    "mask_misses": masker.misses if masker else 0,
                    "mask_found": masker.found_counts if masker else {},
                    **trial_result,
                }
                records.append(record)
                with results.open("a") as handle:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    except KeyboardInterrupt:
        print("\nStopped early")
    finally:
        # Leave the arm at the reset pose; it is never left holding torque in air.
        try:
            result = env.go_to_rest()
            if isinstance(result, dict) and result.get("ok") is False:
                print(f"Failed to return to rest: {result.get('refused') or result}")
        except Exception as exc:  # noqa: BLE001
            print(f"Failed to return to rest: {exc}")
    summary = summarize(records)
    (directory / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2)
    )
    print_summary(summary)
    print(f"\nPer-trial records: {results}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
