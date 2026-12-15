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

"""SO-101 planner tools, primitives, and canonical state capture."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import Field

from robots.so101.contracts import (
    DEFAULT_GRIPPER_CERTAIN,
    DEFAULT_GRIPPER_EMPTY,
    JOINT_NAMES,
    MAIN_CAMERA,
    MAX_JOINT_DELTA_RAD,
    MAX_LOOK_PAN_RAD,
    MAX_POLICY_PAN_RAD,
    robot_state,
)
from robots.so101.env_client import SO101ChunkExecutionError
from robots.so101.kinematics import SO101Kinematics
from rpent.session import EnvState, StepRecord
from rpent.tools import ToolResult, tool
from rpent.utils import get_logger

logger = get_logger(__name__)

JointVector = Annotated[list[float], Field(min_length=5, max_length=5)]

#: Gripper readings that tell an empty closure from a held object. In the
#: training data a closed command reads about 0.06-0.2 on an object and 0.02
#: on nothing; an attempt counts only after the fingers opened past 0.15.
GRIPPER_OPENED = 0.15
#: Opening at which the jaws count as closed on nothing. Measured on this arm:
#: an empty close settles between 0.014 and 0.05, while the thinnest object it
#: picks (a screwdriver handle) holds them near 0.16.
GRIPPER_EMPTY = DEFAULT_GRIPPER_EMPTY
#: Height the tip must gain while holding before a grasp counts as lifted.
#: Holding alone proves the jaws closed on something, not that it came off the
#: table; a low rise is also what a retry nudge looks like. Six centimetres
#: clears the table and common container rims without waiting for a full carry.
LIFT_RISE_M = 0.06
#: Openings kept across calls, enough to cover one grasp and the carry after it.
#: Opening above which the jaws are certainly held apart by an object. Between
#: GRIPPER_EMPTY and this the close is ambiguous: an empty close and a thin
#: object such as a tape roll both stop here, so the verdict says so and the
#: planner decides from the image.
GRIPPER_CERTAIN = DEFAULT_GRIPPER_CERTAIN
GRIPPER_HISTORY_MAX = 60
#: Smallest drop from the widest opening that counts as the jaws having closed.
#: Below this the trace shows one opening held steady, not a grasp cycle.
GRIPPER_CLOSED_DROP = 0.01
#: Opening at or above this, with no closure anywhere in the trace, is the
#: jaws held open: a policy that has not started closing yet. A wide object
#: still shows a closure, so it is not read as open.
GRIPPER_WIDE_OPEN = 0.7
#: How far the jaws must open again from where they held the object for that to
#: count as a release. A smaller rise is ambiguous: a thick object can keep the
#: jaws near their widest opening, so calling that a release would retract the
#: arm with the object still between the fingers. The image decides instead.
GRIPPER_RELEASE_RISE = 0.05
#: Spelling used by approach and remember_container.
MAX_STAGE_PAN_RAD = MAX_LOOK_PAN_RAD
#: At rest the wrist camera covers only about 10 cm of table in front of the
#: jaws. Dropping elbow_flex tilts it forward and moves it toward the object:
#: measured on the current arm, 0.3 rad shows an object at 15-20 cm in the
#: upper part of the image and 0.6 rad brings one at 20-30 cm down near the
#: jaws. Raising shoulder_lift instead points the camera back down.
MAX_LOOK_ELBOW_DROP_RAD = 0.8
#: Side length of one labelled cell in a look strip.
LOOK_CELL_PX = 256
#: Cells a scan visits across the pan range when the policy declares no start
#: headings. Odd so that one cell looks straight ahead.
SCAN_CELLS = 5
#: Default elbow drop for scan_table, relative to the reset pose. 0 is the
#: reset pose itself; positive values tilt the camera farther forward to look
#: farther out, at the cost of the near table leaving the bottom of the image.
SCAN_ELBOW_DROP_RAD = 0.0
#: Joint movement below this over a whole chunk, repeated for several chunks,
#: means the arm is blocked rather than following the policy.
STUCK_JOINT_DELTA_RAD = 0.01
STUCK_CHUNKS = 4
#: Largest tool translation per ``move_delta`` call, in metres per axis.
MAX_MOVE_DELTA_M = 0.05
#: Largest tool pitch change per ``rotate_delta`` call, in radians per axis.
MAX_ROTATE_DELTA_RAD = 0.3
#: A quarter turn of the jaws is one deliberate move, not a tilt to creep up
#: on, so the roll may go to 90 degrees in a single call. wrist_roll turns the
#: whole hand about its axis, so it changes which way a held object points
#: across the opening; it does not change how far it hangs.
MAX_ROLL_DELTA_RAD = 1.6
#: Overview pose: the wrist camera about 20 cm above the table, looking about
#: 55 deg down over the workspace in front of the arm (measured on this arm).
#: Kept for the calibration sweep, which needs the whole board in view.
OVERVIEW_JOINTS_RAD = (0.0, -0.313, -0.477, 1.658, 0.0)
#: Pitches approach tries, steepest first; -90 deg points the jaws straight
#: down, which grasps a small object squarely.
#: Pitches approach tries, steepest first. The far end of the table needs a
#: flatter hand than a close look does: at 0.43 m the arm cannot hold -90 deg at
#: all, and stopping at -60 deg made it settle nearly 9 cm short of the point.
APPROACH_PITCH_DEG = (
    -90.0,
    -85.0,
    -80.0,
    -75.0,
    -70.0,
    -65.0,
    -60.0,
    -55.0,
    -50.0,
    -45.0,
    -40.0,
    -35.0,
    -30.0,
    -25.0,
    -20.0,
    -15.0,
    -10.0,
    -5.0,
    0.0,
)
#: When the requested stage point is unreachable, approach falls back to the
#: closest reachable one within this grid around it, in metres.
#: Farthest horizontal reach approach accepts. The inspection use stays around
#: 0.3 m, but carrying a held object above a container at the edge of the table
#: needs more, and the arm reaches 0.43 m there.
APPROACH_MAX_REACH_M = 0.55
#: Longest the carry's height sweep may take. Failing solves at the far edge
#: cost about 25 ms each, so this is larger than the staging budget.
HEIGHT_SEARCH_BUDGET_S = 4.0
#: Longest a staging move may spend looking for a pose before it settles for
#: the best one found. A pose that solves takes about 2 ms; one that does not
#: takes about 25 ms, so the whole pitch ladder fits well inside this.
APPROACH_SEARCH_BUDGET_S = 1.0
#: Farthest the nearest-reachable fallback may move a staging point.
APPROACH_MAX_SHIFT_M = 0.15
#: Fallback rest pose for a runtime that was not given one, used to report how
#: far a Cartesian move has taken the tip from it.
REST_JOINTS_RAD = (-0.00872665, -1.66329878, 1.58475896, 1.01927228, -0.01396263)
#: Keep the fingertips above the table so a Cartesian move never digs in.
MIN_TOOL_HEIGHT_M = 0.01
#: A Cartesian move is done when the tip is this close to the target.
TOOL_POSITION_TOLERANCE_M = 0.005
#: And its pitch is this close.
TOOL_PITCH_TOLERANCE_RAD = 0.05
#: wrist_roll does not move the tip or its pitch, so it needs its own check:
#: without it a roll-only rotate_delta looks already done and sends nothing.
TOOL_ROLL_TOLERANCE_RAD = 0.03
#: Most passes used to close the loop, which stops as soon as the tip is on
#: target. A loaded joint sits short of the command, and three passes left the
#: tip up to a centimetre low; the extra passes cost nothing when the pose is
#: reachable, because the loop exits on convergence.
TOOL_MOVE_ATTEMPTS = 8
#: Consecutive passes without at least this much improvement, after which the
#: loop stops instead of spending every attempt on a pose the arm cannot hold.
STALLED_PASSES = 2
STALLED_GAIN_M = 0.0005
#: A correction smaller than this is the servo's own noise, and commanding it
#: makes the arm twitch without getting closer. At 0.012 rad (0.7 degrees) the
#: pass is skipped and the move ends.
MIN_CORRECTION_RAD = 0.012
#: Once the tip is this close, stop chasing: the last millimetres are repeat
#: noise, and each extra pass is another visible twitch of the arm.
TOOL_SETTLE_ENOUGH_M = 0.004
#: Joint error a plain joint move tolerates before it reports failure. It is
#: larger than the servo's 0.05 rad because a loaded joint settles short; what
#: matters for a look or an exploration move is that the arm got there.
JOINT_MOVE_TOLERANCE_RAD = 0.15
#: Largest integral correction applied per joint while closing the loop, so a
#: servo that cannot follow does not wind the command far away from the target.
MAX_TOOL_CORRECTION_RAD = 0.15
#: A move that ends farther than this from its target has not happened. Near
#: full extension the servos lag by 0.1 rad and the tip lands 1-2 cm short, so
#: reporting success there misleads the planner.
#: Largest position error a Cartesian move may end with. One centimetre was
#: meant for precise work; a loaded servo settles a couple of centimetres short
#: and a lift near the arm's limit settles more, so failing the whole carry for
#: that is worse than reporting it.
MAX_TOOL_ERROR_M = 0.04
#: Position error a staging move may end with. Staging puts the jaws above a
#: point, not on it, and the arm under a held object settles short by a couple
#: of centimetres; failing the whole carry for that is worse than reporting it.
APPROACH_TOLERANCE_M = 0.04
#: How far the tip may end from a container's recorded middle and still count
#: as over the opening. Staging needs no more precision than this, and
#: reporting `centred` lets the planner release without another look.
CONTAINER_CENTRE_TOLERANCE_M = 0.03
#: Lowest the tip may cross the table at while carrying when the task does not
#: say otherwise. A held object hangs its own length below the fingertips, so a
#: low crossing drags it along the surface and can push a container away.
CARRY_MIN_HEIGHT_M = 0.15
#: Height the tip crosses the table at while carrying. A held object hangs its
#: own length below the fingertips, so a sideways move at release height drags
#: it through the wall of every container on the way and can push it aside. The
#: containers are 10-12 cm tall and the arm carries to about 0.25 m, so the tip
#: has to cross near the top.
CARRY_CLEARANCE_M = 0.26
#: Largest wrist_roll error a move may end with before it is reported as failed.
MAX_TOOL_ROLL_ERROR_RAD = 0.1
#: Joint deviation below which the arm already stands at rest, so aim_pan and
#: scan_table can fold the return to rest into their own move instead of
#: spending a whole trajectory on it.
REST_SHORTCUT_RAD = 0.2
#: Gripper opening that still counts as the rest opening for that shortcut.
REST_SHORTCUT_GRIPPER = 0.02
#: Farthest move_delta may move the tip from the requested point to the nearest
#: reachable one. The policy and the camera are accurate to about a centimetre,
#: so a neighbouring point does about as well, and the result reports the shift.
MAX_POSITION_SHIFT_M = 0.03
#: A joint counts as changed from rest beyond this, so noise in the servo
#: readings does not.
VLA_JOINT_CHANGED_RAD = 0.05
#: How far outside the joint limits a predicted target may be before the
#: chunk is refused. The policy can legitimately press against a limit; a
#: prediction further out means it is out of distribution, and executing the
#: chunk drives the arm at full speed toward the hard stop.
VLA_TARGET_MARGIN_RAD = 0.35
#: How many of shoulder_lift, elbow_flex and wrist_flex may differ from rest
#: when the policy starts. Each extra changed joint moves the arm further into
#: the out-of-distribution corner the checkpoint replays from. shoulder_pan is
#: exempt: training episodes sweep it, and the recorded successful grasp
#: started at pan -0.6 with the elbow dropped.
MAX_VLA_CHANGED_JOINTS = 1
#: The VLA emits absolute joint targets trained from one rest configuration;
#: started far from it, the policy replays its trained motion instead of
#: continuing: from a staged pose with shoulder_lift and elbow_flex about 2 rad
#: off rest it drives the arm into the scene. aim_pan's look poses (elbow drop
#: up to 0.8 rad) stay inside these bounds; any staged Cartesian pose does not.
MAX_VLA_JOINT_DEVIATION_RAD = 0.9


def _agent_frame(env: Any, observation: dict[str, Any]) -> np.ndarray:
    """The wrist frame the planner judges: native resolution when available."""
    frame = _raw_main_frame(env)
    if frame is not None:
        return _draw_crop_box(frame, observation.get("main_images"))
    return np.asarray(observation["main_images"], np.uint8)


def _grip_state(
    trace: list[float],
    *,
    from_grasp: bool = False,
    empty: float = GRIPPER_EMPTY,
    certain: float = GRIPPER_CERTAIN,
) -> dict[str, Any]:
    """Say whether the jaws hold something now, and whether they held at all.

    Only the part after the first full opening counts: before that the jaws are
    where the previous move left them, often already closed, and taking that
    as the starting point misreads both an empty close and a firm grasp.

    A grasp stops the jaws above fully closed; an empty close runs to the
    bottom; and jaws that end where they were widest have opened again, which
    is a release, not a miss. Closure and release are read in time order, so a
    trace that only opens the jaws is not mistaken for a grasp.
    """
    if not trace:
        return {"holding": None, "grip_reason": "no reading", "held_ever": None}
    peak = max(trace)
    if peak < GRIPPER_OPENED:
        # Never wide enough to be a grasp: the jaws opened only a crack. Judging
        # by how far they travelled instead misfires on a wide object, which
        # holds them almost shut from a wide opening.
        return {
            "holding": False,
            "grip_reason": "jaws barely moved",
            "held_ever": False,
        }
    # Start after the jaws first opened: the rest opening and a pre-grasp
    # approach are not closures. Using the widest sample instead loses the
    # closure when the release opens wider than the grasp did.
    first_open = next(
        index for index, value in enumerate(trace) if value >= GRIPPER_OPENED
    )
    after = trace[first_open:]
    peak_after = max(after)
    final = float(trace[-1])
    running_peak = float(after[0])
    closed = False
    lowest_after = float(after[0])
    for value in after:
        if not closed:
            if value > running_peak:
                running_peak = float(value)
            if value <= running_peak - GRIPPER_CLOSED_DROP:
                closed = True
                lowest_after = float(value)
        elif value < lowest_after:
            lowest_after = float(value)
    if not closed and final >= float(after[0]) + GRIPPER_CLOSED_DROP:
        # The jaws only opened after the first full opening: nothing was
        # closed around an object.
        return {"holding": False, "grip_reason": "jaws open", "held_ever": False}
    held_ever = lowest_after > empty
    # Opening again after the grasp is a release. A final opening near the
    # widest one is not enough: a thick object stops the jaws there too, so
    # only an actual rise from the closure counts.
    reopened = closed and final - lowest_after >= GRIPPER_RELEASE_RISE
    if closed and held_ever and reopened:
        return {
            "holding": False,
            "grip_reason": "released after holding",
            "held_ever": True,
        }
    if not closed and peak_after >= GRIPPER_WIDE_OPEN and final >= GRIPPER_WIDE_OPEN:
        # Never closed and still wide: the policy has not started the grasp.
        return {"holding": False, "grip_reason": "jaws open", "held_ever": False}
    if not closed and not from_grasp:
        # One steady opening proves nothing outside a grasp attempt: the jaws
        # may simply be where the last command left them. A grasp can open and
        # close inside one chunk, leaving only this reading, so there it does
        # count.
        return {
            "holding": None,
            "grip_reason": "no grasp cycle in the trace",
            "held_ever": None,
        }
    if not held_ever:
        return {
            "holding": False,
            "grip_reason": "jaws closed on nothing",
            "held_ever": False,
        }
    if final < certain:
        # A tape roll holds one finger inside its ring and one outside, so the
        # jaws stop barely wider than a close on nothing, and the opening alone
        # cannot tell the two apart. Say so rather than guess.
        return {
            "holding": True,
            "grip_reason": "jaws stopped just above closed; check the image",
            "held_ever": True,
            "grip_uncertain": True,
        }
    return {
        "holding": True,
        "grip_reason": "jaws stopped on something",
        "held_ever": True,
    }


def _grasp_diagnosis(
    stop_reason: str, grip: dict[str, Any], lifted_m: float
) -> dict[str, str]:
    """Say what a finished grasp attempt did, and what to change before retrying.

    The planner reads this instead of re-deriving a failure from the trace. The
    case that used to slip through is a jaw that closes on the object while the
    arm never lifts it, which is what a box pressed against from the side looks
    like: nothing is held, nothing errors, and repeating the same attempt
    repeats the same push.
    """
    holding = bool(grip.get("holding"))
    if stop_reason == "lifted":
        return {"what": "grasped", "next": "carry it"}
    if stop_reason == "stuck":
        return {
            "what": "the arm stopped following the policy, so something blocked it",
            "next": (
                "back off 3 cm with move_delta, turn the heading by about 0.15 "
                "rad with aim_pan, and grasp again from the new side"
            ),
        }
    if holding and lifted_m < LIFT_RISE_M:
        return {
            "what": (
                "the jaws closed on the object but the arm never lifted it: it "
                "is jammed against a neighbour or too heavy to raise"
            ),
            "next": (
                "back off and grasp again from a different heading, so the jaws "
                "come at it from another side; do not repeat the same attempt"
            ),
        }
    if grip.get("grip_uncertain"):
        return {
            "what": (
                "the jaws stopped barely open, which is either a thin object "
                "such as a tape roll or an empty close"
            ),
            "next": "check the wrist image before carrying it anywhere",
        }
    if not holding:
        if grip.get("held_ever"):
            return {
                "what": (
                    "the jaws held the object and then released it while the "
                    "policy kept running"
                ),
                "next": (
                    "the object is still where it was let go: grasp again from "
                    "the same cell and stop the policy as soon as the jaws close"
                ),
            }
        return {
            "what": "the object never entered the jaws",
            "next": (
                "move that cell's start pose by about 0.15 rad, or aim at the "
                "object again, and retreat 3 cm first so the jaws are not "
                "pressing what they missed"
            ),
        }
    return {
        "what": "the policy finished with the object held and lifted",
        "next": "carry it to the destination; do not run the policy again",
    }


def _closed_on_nothing(trace: list[float], *, empty: float = GRIPPER_EMPTY) -> bool:
    """Whether the jaws have opened and then run to the bottom: a missed grasp."""
    if len(trace) < 3:
        return False
    peak = max(trace)
    after = trace[trace.index(peak) :]
    return peak >= GRIPPER_OPENED and min(after) <= empty


def _measured_opening(data: dict[str, Any]) -> float | None:
    """The gripper opening a move result ends at, or None without a reading."""
    state = data.get("robot_state")
    if not isinstance(state, dict):
        return None
    opening = state.get("gripper_position")
    return None if opening is None else float(opening)


def _motion_summary(result: dict[str, Any]) -> dict[str, Any]:
    """Drop the observation and judge the move by how near the joints came.

    The environment's own ``ok`` compares the servos against the commanded
    joints with a 0.05 rad tolerance. A joint under gravity load sits several
    hundredths of a radian short even when the arm is where it was sent, so
    that verdict reported false on moves that worked, and the planner backed
    off from poses it had already reached. ``ok`` here allows the sag, the
    servo's verdict stays in ``servo_ok``, and ``joint_error_rad`` is measured
    from the joints the servos reported.
    """
    data = {key: value for key, value in result.items() if key != "observation"}
    # Keep the servo's own verdict under every shape of result; ``ok`` below is
    # relaxed only when the reported joints let us judge the sag.
    data["servo_ok"] = bool(data.get("ok", True))
    target = data.get("target_joint_position")
    state = (data.get("robot_state") or {}).get("joint_position")
    if target is not None and state is not None:
        error = float(np.max(np.abs(np.asarray(state) - np.asarray(target))))
        data["joint_error_rad"] = round(error, 4)
        data["ok"] = error <= JOINT_MOVE_TOLERANCE_RAD
    return data


def refuse_diverged_actions(actions: Any, limits: np.ndarray) -> None:
    """Refuse a policy chunk whose targets are far outside the joint range.

    The servos clamp each step, so an out-of-distribution prediction does not
    throw the arm instantly; it walks it at full speed into the hard stop,
    which looks like the arm running away. Checking the chunk before execution
    keeps that motion out of the run.
    """
    array = np.asarray(actions, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] < 5:
        return
    targets = array[:, :5]
    low = limits[:, 0] - VLA_TARGET_MARGIN_RAD
    high = limits[:, 1] + VLA_TARGET_MARGIN_RAD
    outside = np.argwhere((targets < low) | (targets > high))
    if not outside.size:
        return
    step, joint = (int(value) for value in outside[0])
    raise ValueError(
        f"the policy predicted {JOINT_NAMES[joint]} = "
        f"{targets[step, joint]:+.2f} rad, more than "
        f"{VLA_TARGET_MARGIN_RAD} rad outside the joint range. The arm was "
        "not moved: the policy is out of distribution. Check that the "
        "camera has a fresh frame and the object is in the crop, then "
        "re-aim and retry."
    )


def _round3(values: Any) -> list[float]:
    return [round(float(v), 3) for v in np.asarray(values).reshape(-1)]


def _encode_strip(frames: list[np.ndarray], labels: list[str]) -> bytes:
    """Render look cells side by side into one labelled PNG."""
    import cv2

    border = 4
    label_h = 22
    width = border + len(frames) * (LOOK_CELL_PX + border)
    height = 2 * border + label_h + LOOK_CELL_PX
    canvas = np.full((height, width, 3), 255, np.uint8)
    for index, (frame, label) in enumerate(zip(frames, labels, strict=True)):
        left = border + index * (LOOK_CELL_PX + border)
        frame = np.asarray(frame, np.uint8)
        shrinking = max(frame.shape[:2]) > LOOK_CELL_PX
        resized = cv2.resize(
            frame,
            (LOOK_CELL_PX, LOOK_CELL_PX),
            interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_NEAREST,
        )
        canvas[
            border + label_h : border + label_h + LOOK_CELL_PX,
            left : left + LOOK_CELL_PX,
        ] = resized
        cv2.putText(
            canvas,
            label,
            (left + 4, border + 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )
    encoded, buffer = cv2.imencode(".png", canvas)
    if not encoded:
        raise RuntimeError("failed to encode the look strip")
    return buffer.tobytes()


class SO101Primitives:
    """Agent-facing operations over a remote SO-101 environment.

    The environment server validates every motion before it reaches the arm.
    """

    def __init__(
        self,
        *,
        env: Any,
        model: Any | None = None,
        vla_instruction: str | None,
        check_cancelled: Callable[[], None],
        rest_joints: Sequence[float] | None = None,
        policy_masker: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        mask_policy_image: bool = False,
        policy_start_pans: Sequence[float] | None = None,
        require_policy_release: bool = False,
        carry_height_floor_m: float | None = None,
        carry_cross_min_m: float | None = None,
        table_height_m: float = 0.0,
        calibration: Any | None = None,
        gripper_empty_opening: float = DEFAULT_GRIPPER_EMPTY,
        gripper_certain_opening: float = DEFAULT_GRIPPER_CERTAIN,
    ) -> None:
        self.env = env
        self._configured_rest = (
            None if rest_joints is None else np.asarray(rest_joints, dtype=np.float64)
        )
        self.model = model
        self._policy_masker = policy_masker
        self._calibration = calibration
        #: Whether the task paints objects out of the policy image. A masker
        #: can exist only to measure containers, in which case vla_grasp must
        #: neither wait for set_policy_target nor apply it.
        self._mask_policy_image = bool(mask_policy_image)
        #: Headings the checkpoint was trained to start from. ``None`` means the
        #: policy generalises and no start pose is enforced or warned about.
        self._policy_start_pans = (
            None
            if policy_start_pans is None
            else tuple(float(pan) for pan in policy_start_pans)
        )
        self._require_policy_release = bool(require_policy_release)
        #: Joint limits cached from the environment, narrowed over the URDF's.
        self._env_limits: np.ndarray | None = None
        #: Lowest staging height allowed while holding, for tasks whose
        #: containers are too shallow for an object to hang below the jaws.
        self._carry_height_floor_m = (
            None if carry_height_floor_m is None else float(carry_height_floor_m)
        )
        #: Table plane in the base frame, from the wrist calibration. Every
        #: planner-facing height is above this plane, while the joint and IK
        #: code works in absolute base-frame z.
        self._table_z = float(table_height_m)
        #: Per-arm openings that separate an empty close from a held object.
        #: The defaults were measured on the reference arm; the robot config can
        #: override them for another gripper or LeRobot calibration.
        self._gripper_empty = float(gripper_empty_opening)
        self._gripper_certain = float(gripper_certain_opening)
        #: Lowest crossing height while holding; a shallow plate may go lower
        #: than the tall-bin default.
        self._carry_cross_min_m = (
            CARRY_MIN_HEIGHT_M
            if carry_cross_min_m is None
            else float(carry_cross_min_m)
        )
        #: Whether the policy has tried the release since the last staging move.
        self._policy_release_tried = False
        self.vla_instruction = vla_instruction
        self._check_cancelled = check_cancelled
        self.kinematics = SO101Kinematics()
        self._rest_tip: np.ndarray | None = None
        #: True once the policy has run since the last go_to_rest or aim_pan.
        #: Continuing an attempt is fine; starting one needs a trained pose.
        self._policy_engaged = False
        #: Gripper openings across the whole attempt. A two-chunk call that
        #: continues a grasp shows no movement of its own, so the shape of one
        #: call is not enough to say whether the jaws are holding something.
        self._gripper_history: list[float] = []
        #: Gripper opening the last clean go_to_rest settled at. Its presence is
        #: what allows the look-pose shortcut; it stays unknown until then.
        self._rest_gripper: float | None = None
        #: The last confident answer to "is something held". A grasp sets it;
        #: opening the jaws clears it. ``None`` falls back to the trace.
        self._holding_verdict: bool | None = None

    @tool
    def move_joint_delta(self, delta_rad: JointVector) -> ToolResult:
        """Move the five arm joints by a small relative amount; the gripper holds.

        The fingertip is checked against the table margin, so a joint-space
        nudge cannot drive the jaws into the surface.

        Args:
            delta_rad: Radians for shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll; each within 0.1. Targets are clipped to the joint limits.
        """
        self._check_cancelled()
        delta = np.asarray(delta_rad, dtype=np.float64)
        too_big = np.abs(delta) > MAX_JOINT_DELTA_RAD
        if too_big.any():
            raise ValueError(
                f"each delta_rad must be within {MAX_JOINT_DELTA_RAD} rad; "
                f"got {_round3(delta)}"
            )
        state = self.env.get_robot_state()
        measured = np.asarray(state["joint_position"], dtype=np.float64)
        commanded = state.get("commanded_joint_position")
        base = (
            measured if commanded is None else np.asarray(commanded, dtype=np.float64)
        )
        target = self._clip_to_limits(base + delta)
        self._refuse_below_table(target, "move_joint_delta")
        self._policy_engaged = False
        data = self.env.move_joint_delta(delta_rad)
        return ToolResult(data=_motion_summary(data))

    @tool
    def goto_joints(self, qpos_rad: JointVector) -> ToolResult:
        """Move the five arm joints to absolute positions; the gripper holds.

        The fingertip is checked against the table margin, so a joint-space
        target cannot drive the jaws into the surface.

        Args:
            qpos_rad: Radians for shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll. Targets outside the joint limits are rejected.
        """
        self._check_cancelled()
        target = np.asarray(qpos_rad, dtype=np.float64)
        limits = self._joint_limits()
        outside = (target < limits[:, 0]) | (target > limits[:, 1])
        if outside.any():
            names = [
                name for name, bad in zip(JOINT_NAMES, outside, strict=True) if bad
            ]
            raise ValueError(
                f"goto_joints target {_round3(target)} is outside the joint "
                f"limits for {names}"
            )
        self._refuse_below_table(target, "goto_joints")
        self._policy_engaged = False
        data = self.env.goto_joints(qpos_rad)
        return ToolResult(data=_motion_summary(data))

    def _refuse_below_table(self, target: np.ndarray, action: str) -> None:
        """Refuse a joint-space target whose fingertip is under the table margin."""
        pose = self.kinematics.forward(np.asarray(target, dtype=np.float64))
        height = float(pose["position"][2])
        if height < self._table_z + MIN_TOOL_HEIGHT_M:
            raise ValueError(
                f"{action} would put the fingertip at {height - self._table_z:.3f} m "
                f"above the table, below the {MIN_TOOL_HEIGHT_M} m table margin. "
                "Use the Cartesian tools, which stop at the margin."
            )

    @tool
    def move_delta(
        self,
        delta_xyz: Annotated[list[float], Field(min_length=3, max_length=3)],
        frame: Literal["gripper", "base"] = "gripper",
    ) -> ToolResult:
        """Move the gripper tip by a small xyz delta in metres, keeping its pitch and roll.

        frame="gripper" (default) follows the wrist image: +x is forward along
        the arm's current heading (toward the top of the image), +y is to the
        image's left, +z is up. Use it to correct what you see in the wrist
        image at any pan angle. frame="base" uses the fixed base frame (+x
        forward from the base, +y to the base's left, +z up). The result
        reports the planned and reached tip and how far the tip now is from
        the rest pose.

        Args:
            delta_xyz: Metres along x, y, z; each within 0.05.
            frame: "gripper" to follow the wrist image, or "base".
        """
        delta = np.asarray(delta_xyz, dtype=np.float64)
        if not np.isfinite(delta).all():
            raise ValueError(f"delta_xyz must be finite, got {delta.tolist()}")
        asked = delta.copy()
        # A step larger than the per-axis limit is clamped rather than refused:
        # the planner's intent is a direction and a distance, and moving as far
        # as allowed answers most of it without costing a turn.
        delta = np.clip(delta, -MAX_MOVE_DELTA_M, MAX_MOVE_DELTA_M)
        clipped_delta = delta.copy()
        clipped = not np.allclose(asked, delta)
        self._check_cancelled()
        joints = self._current_joints()
        pose = self.kinematics.forward(joints)
        if frame == "gripper":
            forward, left = self._gripper_move_axes(joints, pose)
            delta = (
                delta[0] * forward + delta[1] * left + np.array([0.0, 0.0, delta[2]])
            )
        target = np.asarray(pose["position"]) + delta
        floor = self._carry_height_floor_m
        holding = self._is_holding()
        if holding and floor is not None and float(target[2]) < self._table_z + floor:
            # Same reason as in approach: over a shallow container a lower tip
            # means the object pressed into the table.
            raise ValueError(
                f"that move would take the tip to "
                f"{float(target[2]) - self._table_z:.2f} m above the table, "
                f"below the {floor:.2f} m this task allows while the jaws hold "
                "an object. Use a smaller downward step."
            )
        result = self._move_tool(
            joints,
            target,
            float(pose["pitch"]),
            pose,
            float(joints[4]),
            allow_relax=True,
            max_shift_m=MAX_POSITION_SHIFT_M,
            floor_m=floor if holding else None,
        )
        # Whether the object is still in the jaws after the move is what tells
        # the planner to stop and re-grasp, so every carrying move reports it,
        # from the opening this move actually ended at.
        result.data.update(self._hold_fields(_measured_opening(result.data)))
        if clipped:
            result.data["clipped"] = {
                "asked_m": [round(float(v), 3) for v in asked],
                "moved_m": [round(float(v), 3) for v in clipped_delta],
                "note": (
                    f"one step is at most {MAX_MOVE_DELTA_M} m per axis; this "
                    "moved as far as allowed. Call it again for the rest."
                ),
            }
        return result

    def _gripper_move_axes(
        self, joints: np.ndarray, pose: dict[str, Any]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Horizontal forward/left axes of the wrist image at ``joints``."""
        if self._calibration is not None:
            try:
                camera = self._calibration.base_from_camera(joints, self.kinematics)
                up = -np.asarray(camera[:3, 1], dtype=np.float64)
                horizontal = np.array([up[0], up[1], 0.0])
                norm = float(np.linalg.norm(horizontal))
                if norm > 1e-6:
                    forward = horizontal / norm
                    return forward, np.array([-forward[1], forward[0], 0.0])
            except Exception:  # noqa: BLE001 - fall back to the kinematic heading
                pass
        yaw = float(pose["yaw"])
        forward = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        if abs(float(joints[4])) > 1e-9:
            no_roll_joints = np.asarray(joints, dtype=np.float64).copy()
            no_roll_joints[4] = 0.0
            current = self.kinematics.gripper_pose(joints)[:3, :3]
            no_roll = self.kinematics.gripper_pose(no_roll_joints)[:3, :3]
            rotated = current @ no_roll.T @ forward
            rotated[2] = 0.0
            norm = float(np.linalg.norm(rotated))
            if norm > 1e-6:
                forward = rotated / norm
        left = np.array([-forward[1], forward[0], 0.0])
        return forward, left

    @tool
    def rotate_delta(
        self,
        delta_pitch: Annotated[
            float, Field(ge=-MAX_ROTATE_DELTA_RAD, le=MAX_ROTATE_DELTA_RAD)
        ] = 0.0,
        delta_roll: Annotated[
            float, Field(ge=-MAX_ROLL_DELTA_RAD, le=MAX_ROLL_DELTA_RAD)
        ] = 0.0,
    ) -> ToolResult:
        """Tilt or spin the gripper about its tip while the tip stays in place.

        The arm has no independent yaw; turn the base with move_delta along y
        instead. Positive pitch tilts the gripper upward. Roll turns the hand
        about its own axis: it swings a held object's heading round, which is
        what lines a long object up with a container's long side, but it does
        not change how far the object hangs below the tip. Pitch does that.

        Args:
            delta_pitch: Radians, within 0.3.
            delta_roll: Radians about the hand axis, within 1.6, so a quarter
                turn fits in one call.

        At some reaches the arm cannot hold the tip and turn the whole way. It
        then turns as far as it can and reports ``partial_turn`` with the
        requested and achieved angle, rather than refusing: a partly levelled
        object is better than one left hanging. Move the tip towards the base
        and turn again to go further.
        """
        self._check_cancelled()
        joints = self._current_joints()
        pose = self.kinematics.forward(joints)
        limits = self._joint_limits()
        asked_roll = float(delta_roll)
        delta_roll = float(
            np.clip(float(joints[4]) + asked_roll, limits[4, 0], limits[4, 1])
            - float(joints[4])
        )
        joints_with_roll = joints.copy()
        joints_with_roll[4] = joints[4] + delta_roll
        # The arm cannot always hold the tip and turn as far as asked: at some
        # reaches a steep hand has no solution. Taking what the arm can give
        # still levels a held object part of the way, which is better than
        # refusing and leaving it hanging; the result says how far it turned.
        # Fine steps at the small end: near the top of the workspace the hand
        # can hold only a couple of degrees of extra pitch, and a coarse ladder
        # refuses a turn the arm can actually make.
        shares = (1.0, 0.75, 0.5, 0.33, 0.25, 0.15, 0.08) if delta_pitch else (1.0,)
        last_error: ValueError | None = None
        for share in shares:
            try:
                result = self._move_tool(
                    joints_with_roll,
                    np.asarray(pose["position"]),
                    float(pose["pitch"]) + float(delta_pitch) * share,
                    pose,
                    float(joints_with_roll[4]),
                    # Turning the wrist does not move the tip, so the pose
                    # already turned is an exact starting point; without it the
                    # solver struggles to find a 1.5 rad roll.
                    seed=joints_with_roll,
                    # The tip sits a few millimetres off the roll axis, so a
                    # turn swings it about a centimetre; a roll may give a few
                    # degrees of pitch rather than refuse.
                    allow_relax=bool(delta_roll),
                    # A turn asks for a specific angle, so it must be met more
                    # closely than a Cartesian move: with the default 0.05 rad
                    # tolerance a two degree turn counted as already done.
                    pitch_tolerance_rad=0.01,
                )
            except ValueError as exc:
                last_error = exc
                continue
            if abs(delta_roll - asked_roll) > 1e-6:
                # wrist_roll ran into its limit; say so instead of sending a
                # command the arm refuses.
                result.data["roll_clipped"] = {
                    "requested_rad": round(asked_roll, 3),
                    "achieved_rad": round(delta_roll, 3),
                    "note": (
                        "wrist_roll reached the end of its travel. Turn it the "
                        "other way, or grasp again with the wrist rolled the "
                        "other half turn."
                    ),
                }
            if share < 1.0:
                result.data["partial_turn"] = {
                    "requested_rad": round(float(delta_pitch), 3),
                    "achieved_rad": round(float(delta_pitch) * share, 3),
                    "note": (
                        "the arm cannot hold the tip and turn this far at this "
                        "reach; it turned as far as it could. Move the tip "
                        "towards the base, or accept the angle you now have."
                    ),
                }
            result.data.update(self._hold_fields(_measured_opening(result.data)))
            return result
        if float(delta_pitch) == 0.0:
            raise ValueError(
                f"the wrist cannot roll by {math.degrees(float(delta_roll)):.0f} "
                f"deg with the tip at {_round3(pose['position'])} m: this pose "
                "has no solution. Turn the wrist the other way, or stage the "
                "arm somewhere else and roll there."
            ) from last_error
        best = self._furthest_pitch(float(pose["pitch"]), float(delta_pitch))
        raise ValueError(
            f"the hand cannot turn from {math.degrees(float(pose['pitch'])):.0f} "
            f"deg towards "
            f"{math.degrees(float(pose['pitch']) + float(delta_pitch)):.0f} deg "
            f"with the tip at {_round3(pose['position'])} m: this pose has no "
            f"solution. The steepest it holds here is "
            f"{math.degrees(best):.0f} deg. Lower the tip 2-3 cm with "
            "move_delta([0, 0, -0.03]) and turn again; below about 0.18 m the "
            "hand pitches freely."
        ) from last_error

    def _furthest_pitch(self, pitch: float, delta: float) -> float:
        """The furthest the hand can pitch from ``pitch`` towards ``pitch + delta``.

        Solved at the current tip, two degrees at a time, to tell the planner
        how much room a refused turn had.
        """
        step = math.radians(2.0) * (1.0 if delta > 0 else -1.0)
        joints = self._current_joints()
        position = np.asarray(
            self.kinematics.forward(joints)["position"], dtype=np.float64
        )
        best = pitch
        travelled = 0.0
        while abs(travelled) < abs(delta):
            travelled += step
            candidate = pitch + travelled
            if (delta > 0 and candidate > pitch + delta) or (
                delta < 0 and candidate < pitch + delta
            ):
                candidate = pitch + delta
            try:
                self.kinematics.solve(
                    position, candidate, roll=float(joints[4]), reference=joints
                )
            except ValueError:
                break
            best = candidate
        return best

    def _refuse_diverged_actions(self, actions: Any) -> None:
        """Refuse a chunk whose targets are far outside the joint range."""
        refuse_diverged_actions(actions, self._joint_limits())

    def _current_grip(self) -> dict[str, Any]:
        """The current hold verdict, preferring a definite trace reading."""
        state = (
            _grip_state(
                self._gripper_history,
                empty=self._gripper_empty,
                certain=self._gripper_certain,
            )
            or {}
        )
        if state.get("holding") is not None:
            return state
        if self._holding_verdict is not None:
            return {**state, "holding": self._holding_verdict}
        return state

    def _is_holding(self) -> bool:
        return bool(self._current_grip().get("holding"))

    def _refuse_if_holding(self, action: str) -> None:
        """Stop a move to rest while the jaws hold something.

        rest drives the arm to a fixed pose with whatever is in the jaws, which
        drags the object across the table and can press it into the surface.
        The check is made here, not left to the prompt, because a dropped or
        crushed object cannot be recovered by the planner.
        """
        state = self._current_grip()
        if state.get("holding"):
            raise ValueError(
                f"{action} drives the arm to the rest pose while it is holding "
                "an object: the object would be dragged across the table or "
                "crushed against it. "
                "Carry it above its destination and release it, or open the "
                "jaws first with set_gripper, before going to rest."
            )

    def _current_joints(self) -> np.ndarray:
        state = self.env.get_robot_state()
        return np.asarray(state["joint_position"], dtype=np.float64)

    def _clip_to_limits(self, joints: np.ndarray) -> np.ndarray:
        """Keep a commanded pose inside every joint limit that applies."""
        limits = self._joint_limits()
        return np.clip(joints, limits[:, 0], limits[:, 1])

    def _joint_limits(self) -> np.ndarray:
        """The URDF limits narrowed by the ones the environment enforces.

        The environment validates against the RLinf model's limits, which are
        slightly tighter than the URDF's: wrist_roll reaches 2.84 in the URDF
        and 2.79 there. Clipping to the URDF alone lets a command through that
        the environment refuses, and a refused command costs the call.
        """
        limits = np.asarray(self.kinematics.limits, dtype=np.float64).copy()
        if self._env_limits is None:
            try:
                state = self.env.get_robot_state()
            except Exception:  # noqa: BLE001 - the URDF limits still apply
                state = {}
            reported = state.get("joint_limits") if isinstance(state, dict) else None
            if not reported:
                # A transient read failure must not freeze the wider URDF-only
                # limits: the next call gets another chance to narrow them.
                return limits
            low = np.asarray(reported["low"], dtype=np.float64)
            high = np.asarray(reported["high"], dtype=np.float64)
            limits[:, 0] = np.maximum(limits[:, 0], low)
            limits[:, 1] = np.minimum(limits[:, 1], high)
            self._env_limits = limits
        return self._env_limits

    def _move_tool(
        self,
        joints: np.ndarray,
        target: np.ndarray,
        pitch: float,
        start_pose: dict[str, Any],
        roll: float,
        seed: np.ndarray | None = None,
        allow_relax: bool = False,
        max_shift_m: float = 0.0,
        tolerance_m: float = MAX_TOOL_ERROR_M,
        pitch_tolerance_rad: float = TOOL_PITCH_TOLERANCE_RAD,
        floor_m: float | None = None,
    ) -> ToolResult:
        """Drive the tip to ``target``/``pitch``, closing the loop on the result.

        When the pose has no solution and ``max_shift_m`` allows it, the tip
        goes to the nearest reachable point instead, and the result reports
        the shift.

        The servos hold a loaded joint several hundredths of a radian short of
        the command, so one open-loop solve lands about a centimetre off. The
        joint error measured after each pass is added to the next command, which
        pushes the servos past that offset: the elbow typically sits 0.08 rad low
        and the second pass lands within a millimetre.
        """
        floor = self._table_z + (
            MIN_TOOL_HEIGHT_M
            if floor_m is None
            else max(MIN_TOOL_HEIGHT_M, float(floor_m))
        )
        if target[2] < floor:
            raise ValueError(
                f"target tip height {target[2] - self._table_z:.3f} m above the "
                f"table is below the {floor - self._table_z:.3f} m carry floor"
            )
        current = self._current_joints()
        solved = self.kinematics.solve(
            target,
            pitch,
            roll=roll,
            reference=current if seed is None else seed,
            allow_relax=allow_relax,
            max_shift_m=max_shift_m,
        )
        requested = target
        if solved.position_shift_m > 0.0:
            target = np.asarray(solved.position, dtype=np.float64)
            if target[2] < floor:
                raise ValueError(
                    f"the nearest reachable point "
                    f"{_round3(target - np.array([0.0, 0.0, self._table_z]))} m "
                    f"above the table is below the "
                    f"{floor - self._table_z:.3f} m carry floor; aim higher"
                )
        solution = solved.joints
        pitch = solved.pitch
        roll = solved.roll
        correction = np.zeros_like(solution)
        data: dict[str, Any] = {}
        best_error = float("inf")
        stalled = 0
        for _ in range(TOOL_MOVE_ATTEMPTS):
            self._check_cancelled()
            reached = self.kinematics.forward(current)
            if (
                float(np.linalg.norm(np.asarray(reached["position"]) - target))
                <= TOOL_POSITION_TOLERANCE_M
                and abs(float(reached["pitch"]) - pitch) <= pitch_tolerance_rad
                and abs(float(current[4]) - roll) <= TOOL_ROLL_TOLERANCE_RAD
            ):
                break
            command = self._clip_to_limits(solution + correction)
            if data and float(np.max(np.abs(command - current))) < MIN_CORRECTION_RAD:
                # Nothing left worth moving for: further passes only add jitter.
                break
            data = _motion_summary(self.env.goto_joints(command))
            measured = self._current_joints()
            correction = np.clip(
                correction + (solution - measured),
                -MAX_TOOL_CORRECTION_RAD,
                MAX_TOOL_CORRECTION_RAD,
            )
            current = measured
            # Stop once the corrections stop helping: the pose is then beyond
            # what the servos can hold, and further passes only add motion.
            residual = float(
                np.linalg.norm(
                    np.asarray(self.kinematics.forward(current)["position"]) - target
                )
            )
            if residual <= TOOL_SETTLE_ENOUGH_M:
                break
            if residual < best_error - STALLED_GAIN_M:
                best_error = residual
                stalled = 0
            else:
                stalled += 1
                if stalled >= STALLED_PASSES:
                    break
        reached = self.kinematics.forward(current)
        error = float(np.linalg.norm(np.asarray(reached["position"]) - target))
        if float(reached["position"][2]) < floor:
            raise ValueError(
                f"the move ended at {float(reached['position'][2]):.3f} m, "
                f"below the {floor:.3f} m carry floor; lift before carrying"
            )
        data["tool"] = {
            "start_xyz_m": _round3(start_pose["position"]),
            "target_xyz_m": _round3(target),
            "reached_xyz_m": _round3(reached["position"]),
            "error_m": round(error, 4),
            "pitch_rad": round(float(reached["pitch"]), 3),
            "roll_rad": round(float(current[4]), 3),
            "relaxed": {
                key: round(math.degrees(value), 1)
                for key, value in solved.relaxed.items()
            },
            **(
                {
                    "position_shift_m": round(solved.position_shift_m, 3),
                    "requested_target_xyz_m": _round3(requested),
                }
                if solved.position_shift_m > 0.0
                else {}
            ),
            "joint_error_rad": round(float(data.get("joint_error_rad") or 0.0), 4),
            "distance_from_rest_m": round(
                float(
                    np.linalg.norm(
                        np.asarray(reached["position"]) - self._rest_tip_position()
                    )
                ),
                3,
            ),
        }
        roll_error = abs(float(current[4]) - roll)
        if roll_error > MAX_TOOL_ROLL_ERROR_RAD:
            raise ValueError(
                f"wrist_roll stopped at {float(current[4]):+.2f} rad, "
                f"{roll_error:.2f} rad from the {roll:+.2f} requested; the wrist "
                "did not turn. Try a smaller delta_roll, or go_to_rest."
            )
        if error > tolerance_m:
            raise ValueError(
                f"the tip stopped {error * 100:.1f} cm from {_round3(target)} "
                f"at {_round3(reached['position'])}; the arm cannot follow this "
                "pose. Move in smaller steps, or go_to_rest and stage again."
            )
        # The servo report judges the last pass against the joint targets, and
        # a loaded joint always sits a few hundredths of a radian short of them.
        # ``_motion_summary`` already kept that verdict in ``servo_ok``; only
        # ``ok`` is relaxed, because the loop above verified the tip position.
        data["ok"] = True
        return ToolResult(data=data)

    def _rest_joints(self) -> np.ndarray:
        """The reset pose the arm returns to, falling back to the original rest.

        ``rest_joints`` comes from the robot config the environment server also
        reads; the constant is only for a runtime that was not given it.
        """
        if self._configured_rest is not None:
            return self._configured_rest.copy()
        rest = getattr(self.env, "rest_joints", None)
        if rest is not None:
            return np.asarray(rest, dtype=np.float64)
        return np.asarray(REST_JOINTS_RAD, dtype=np.float64)

    def _rest_tip_position(self) -> np.ndarray:
        """Tip position at the configured rest pose, cached after the first read."""
        if self._rest_tip is None:
            self._rest_tip = np.asarray(
                self.kinematics.forward(self._rest_joints())["position"]
            )
        return self._rest_tip

    def _check_vla_start_pose(self, joints: np.ndarray) -> None:
        """Refuse a policy start pose the checkpoint was never trained from.

        Applied only when ``vla.start_pans_rad`` declares trained headings; a
        policy that generalises is started from wherever the arm stands.
        The policy emits absolute joint targets and every training episode
        started from the rest configuration, so from any other pose it replays
        its trained motion instead of continuing. ``shoulder_pan`` is free (the
        training data covers about +-1 rad and aim_pan turns it); the other
        three arm joints must stay near rest.
        """
        rest = self._rest_joints()
        deviations = np.abs(np.asarray(joints)[1:4] - rest[1:4])
        worst = float(deviations.max())
        if worst > MAX_VLA_JOINT_DEVIATION_RAD:
            raise ValueError(
                f"the arm is {worst:.2f} rad off the rest configuration in "
                "shoulder_lift, elbow_flex or wrist_flex; the policy was "
                "trained from rest and replays its motion from any other pose. "
                "Call go_to_rest or aim_pan to bring the object into view, then "
                "run vla_grasp from there."
            )
        changed = [
            name
            for name, deviation in zip(
                ("shoulder_lift", "elbow_flex", "wrist_flex"), deviations, strict=True
            )
            if deviation > VLA_JOINT_CHANGED_RAD
        ]
        if len(changed) > MAX_VLA_CHANGED_JOINTS:
            raise ValueError(
                f"{', '.join(changed)} are all off the rest configuration; the "
                f"policy starts reliably with at most "
                f"{MAX_VLA_CHANGED_JOINTS} of shoulder_lift, elbow_flex and "
                "wrist_flex moved, because each extra one takes it further from "
                "the poses it was trained on. Return to rest, then change only "
                "the elbow (or only the pan) before calling vla_grasp again."
            )
        if self._policy_start_pans is not None:
            pan = float(joints[0])
            allowed = max(abs(p) for p in self._policy_start_pans)
            if abs(pan) > allowed:
                raise ValueError(
                    f"shoulder_pan {pan:+.2f} rad is outside the "
                    f"+-{allowed:.2f} rad the policy trained on; call aim_pan "
                    "with a nearer heading."
                )

    @tool
    def set_gripper(
        self, position: Annotated[float, Field(ge=0.0, le=1.0)]
    ) -> ToolResult:
        """Set the gripper opening while the joints hold still.

        In a task that hands the placement to the policy, opening the jaws
        after a staging move is refused until ``vla_grasp`` has tried the
        release: the policy places better than a blind drop, and
        ``set_gripper`` is only its fallback.

        Args:
            position: Opening from 0 (closed) to 1 (open). There is no force sensing; confirm a grasp in the image.
        """
        self._check_cancelled()
        if (
            self._require_policy_release
            and not self._policy_release_tried
            and float(position) > 0.05
            and self._is_holding()
        ):
            raise ValueError(
                "the arm is holding an object over the container and the policy "
                "has not tried the release: call "
                "vla_grasp(max_chunks=2, from_staged_pose=True) first, with "
                "masking cleared. set_gripper is the fallback after that, for "
                "when holding is still true or the object left the container."
            )
        data = self.env.set_gripper(position)
        # The facts the jaws report are what the holding check reads, and this
        # call just changed them: without this the next go_to_rest was refused
        # for an object the jaws had already dropped.
        opening = float(self.env.get_robot_state()["gripper_position"])
        self._gripper_history = [
            *self._gripper_history,
            opening,
        ][-GRIPPER_HISTORY_MAX:]
        if opening >= GRIPPER_WIDE_OPEN or opening < self._gripper_empty:
            self._holding_verdict = False
        elif not data.get("gripper_reached", True):
            # The jaws stopped short of the command: something is in the way.
            self._holding_verdict = True
        else:
            # A normal drop width such as 0.6 is a release: derive the verdict
            # from the trace instead of leaving the previous grasp stuck true.
            state = _grip_state(
                self._gripper_history,
                empty=self._gripper_empty,
                certain=self._gripper_certain,
            )
            if state.get("holding") is not None:
                self._holding_verdict = bool(state["holding"])
        return ToolResult(data=_motion_summary(data))

    @tool
    def request_operator(
        self,
        reason: str,
        wait_s: Annotated[int, Field(ge=10, le=600)] = 300,
    ) -> ToolResult:
        """Ask the human to fix the scene by hand, then wait for them to confirm.

        Use it when something you cannot fix with the tools has happened: an
        object was pushed or dropped outside the arm's reach, fell behind or
        under something, or a container moved. The arm first returns to rest
        so the human can reach in safely. The human puts the object back,
        presses Enter in the terminal, and the call returns. Say exactly what
        to do ("put the red marker back on the table in front of the arm"),
        because they read only this text. Look at the images again afterwards:
        the scene has changed, so earlier positions are stale.

        Args:
            reason: What happened and what the human should do, in one or two sentences.
            wait_s: How long to wait for the human, 10-600 s.
        """
        self._check_cancelled()
        self._refuse_if_holding("request_operator")
        self._policy_engaged = False
        rest = self.env.go_to_rest()
        if rest.get("ok") is False:
            raise ValueError(
                "the arm could not return to rest before operator help: "
                f"{rest.get('refused') or 'go_to_rest failed'}"
            )
        motion = _motion_summary(rest)
        self._gripper_history = []
        self._holding_verdict = None
        confirmed = self._wait_for_operator(reason, float(wait_s))
        return ToolResult(
            data={
                **motion,
                "ok": confirmed,
                "operator_confirmed": confirmed,
                "reason": reason,
                "note": (
                    "The human reports the scene is restored; re-read the "
                    "images before acting."
                    if confirmed
                    else "No confirmation arrived in time; the scene is "
                    "unchanged. Do not assume the object is back."
                ),
            }
        )

    def _wait_for_operator(self, reason: str, wait_s: float) -> bool:
        """Print ``reason`` and wait for Enter on the terminal; False on timeout.

        It reads ``/dev/tty`` rather than stdin, which the task launcher owns,
        and polls so a cancelled run is not stuck behind a blocking read.
        """
        import os
        import select

        logger.warning("OPERATOR NEEDED: %s (press Enter when done)", reason)
        try:
            descriptor = os.open("/dev/tty", os.O_RDWR)
        except OSError:
            logger.warning("no terminal to read the operator's answer from")
            return False
        try:
            os.write(
                descriptor,
                f"\n>>> Operator needed: {reason}\n>>> Press Enter when done "
                f"(within {int(wait_s)} s)\n".encode(),
            )
            deadline = time.monotonic() + wait_s
            while time.monotonic() < deadline:
                self._check_cancelled()
                ready, _, _ = select.select([descriptor], [], [], 0.5)
                if ready:
                    os.read(descriptor, 1024)
                    return True
            return False
        finally:
            os.close(descriptor)

    @tool
    def go_to_rest(self) -> ToolResult:
        """Return the arm and gripper to the configured rest pose.

        Refused while the jaws hold an object, because rest would drag it to
        the fixed pose and press it against the table.
        """
        self._check_cancelled()
        self._refuse_if_holding("go_to_rest")
        self._policy_engaged = False
        self._gripper_history = []
        self._holding_verdict = None
        data = self.env.go_to_rest()
        self._remember_rest_gripper(data)
        return ToolResult(data=_motion_summary(data))

    @tool
    def aim_pan(
        self,
        pan_rad: Annotated[float, Field(ge=-MAX_POLICY_PAN_RAD, le=MAX_POLICY_PAN_RAD)],
        elbow_drop_rad: Annotated[
            float, Field(ge=0.0, le=MAX_LOOK_ELBOW_DROP_RAD)
        ] = 0.0,
    ) -> ToolResult:
        """Aim the arm at one heading, starting from the rest pose.

        In the wrist image, increasing pan slides the scene left, so an object
        that sits left of centre needs a smaller (more negative) angle and one
        right of centre a larger one. The external camera looks along the
        table, so pan barely moves the gripper across its image; judge which
        way to turn from the wrist image, not from the external view. The pan
        range is the arm's; a policy that only starts from certain headings
        says so in ``vla.start_pans_rad`` and vla_grasp warns when it matters.

        Args:
            pan_rad: Absolute shoulder_pan angle in radians; about 0 is the rest heading.
            elbow_drop_rad: Lower the elbow below the reset pose by this much, which tilts the wrist camera forward over the workspace. Add about 0.15 only while the object is not visible at all, and stop at the first value that shows it anywhere in the image.
        """
        self._check_cancelled()
        self._refuse_if_holding("aim_pan")
        self._policy_engaged = False
        self._gripper_history = []
        self._holding_verdict = None
        joints = self._look_pose_base()
        joints[0] = float(pan_rad)
        joints[2] = float(joints[2]) - float(elbow_drop_rad)
        self._check_cancelled()
        data = self.env.goto_joints(joints)
        return ToolResult(data=_motion_summary(data))

    def _look_pose_base(self) -> list[float]:
        """The joints a look pose starts from, returning to rest only if needed.

        aim_pan and scan_table command rest anyway, so a separate return to
        rest is a whole trajectory to the same place. When the arm already
        stands within ``REST_SHORTCUT_RAD`` of rest with the jaws at the rest
        opening, the look move starts from the configured rest pose directly.
        After an approach or a grasp the other joints are far from rest, and
        the full return still runs so the arm does not sweep the table.
        """
        state = self.env.get_robot_state()
        joints = np.asarray(state["joint_position"], dtype=np.float64)
        opening = float(state["gripper_position"])
        at_rest = (
            self._rest_gripper is not None
            and float(np.max(np.abs(joints - self._rest_joints()))) <= REST_SHORTCUT_RAD
            and abs(opening - self._rest_gripper) <= REST_SHORTCUT_GRIPPER
        )
        if at_rest:
            return list(self._rest_joints())
        rest = self.env.go_to_rest()
        if rest.get("ok") is False or "robot_state" not in rest:
            raise ValueError(
                rest.get("refused")
                or "SO-101 go_to_rest failed; robot state is unavailable"
            )
        self._remember_rest_gripper(rest)
        return list(rest["robot_state"]["joint_position"])

    def _remember_rest_gripper(self, result: dict[str, Any]) -> None:
        """Learn the rest opening for the shortcut, from a clean arrival only."""
        if not result.get("gripper_reached", True):
            return
        opening = (result.get("robot_state") or {}).get("gripper_position")
        if opening is not None:
            self._rest_gripper = float(opening)

    @tool
    def scan_table(
        self,
        side: Annotated[str, Field(pattern="^(negative|positive|both)$")] = "both",
        elbow_drop_rad: Annotated[
            float, Field(ge=0.0, le=MAX_LOOK_ELBOW_DROP_RAD)
        ] = SCAN_ELBOW_DROP_RAD,
    ) -> ToolResult:
        """Look at the table across the pan range and return one labelled strip.

        Call it when the wrist camera must find objects or confirm the table is
        empty. Cells are the pan headings the arm can look at, from left to
        right, and each is the image the planner sees there; a magenta square
        marks the crop the policy receives. The arm stays at the last cell when
        the call returns. To work from a cell, call aim_pan with its pan_rad
        and the same elbow_drop_rad. Passing one side halves the sweep when the
        external view already shows which side the object is on. A larger
        elbow_drop_rad looks farther out but pushes the table near the jaws out
        of the bottom of the image.

        Args:
            side: "negative" for cells at or left of straight ahead, "positive" for those at or right of it, "both" when the direction is unclear.
            elbow_drop_rad: How far to lower the elbow below the reset pose, 0 to 0.8.
        """
        self._check_cancelled()
        self._policy_engaged = False
        frames: list[np.ndarray] = []
        poses: list[dict[str, Any]] = []
        # Start from the rest pose, as aim_pan does: after a carry the arm
        # hangs over the box, and a direct joint-space move from there to the
        # look pose can clip its rim. Basing the cells on the rest pose also
        # makes each one exactly aim_pan(pan, drop); when the arm is already
        # there, _look_pose_base skips the extra trajectory.
        self._refuse_if_holding("scan_table")
        pans = self._scan_pans(side)
        base = np.asarray(self._look_pose_base(), dtype=np.float64)
        if elbow_drop_rad > 0.0:
            base = base.copy()
            base[2] -= float(elbow_drop_rad)
            self._check_cancelled()
            self.env.goto_joints(base)
        for pan in pans:
            target = list(base)
            target[0] = float(pan)
            self._check_cancelled()
            self.env.goto_joints(target)
            observation = self.env.get_observation()
            frames.append(_agent_frame(self.env, observation))
            poses.append(
                {
                    "cell": len(poses) + 1,
                    "pan_rad": float(pan),
                    "elbow_drop_rad": float(elbow_drop_rad),
                }
            )
        labels = [f"{pose['cell']}: pan {pose['pan_rad']:+.2f}" for pose in poses]
        return ToolResult(
            data={
                "poses": poses,
                "strip": "one cell per heading, left to right",
                "elbow_drop_rad": float(elbow_drop_rad),
                "note": "Pick the cell where the object is nearest the centre, then "
                "call aim_pan with that pan_rad and the same elbow_drop_rad to work "
                "from the same look pose; approach is only for a closer look.",
            },
            images=[_encode_strip(frames, labels)],
        )

    def _scan_pans(self, side: str) -> list[float]:
        """Headings one scan visits, left to right, keeping only ``side``."""
        if self._policy_start_pans is not None:
            pans = sorted(float(pan) for pan in self._policy_start_pans)
        else:
            half = SCAN_CELLS // 2
            step = MAX_LOOK_PAN_RAD / half
            pans = [step * index for index in range(-half, half + 1)]
        if side == "negative":
            pans = [pan for pan in pans if pan <= 0.0]
        elif side == "positive":
            pans = [pan for pan in pans if pan >= 0.0]
        if not pans:
            raise ValueError(
                f"no declared scan heading on the {side} side; the policy "
                f"declares {list(self._policy_start_pans)}. Use side='both'."
            )
        return [round(pan, 3) for pan in pans]

    @tool
    def approach(
        self,
        pan_rad: Annotated[float, Field(ge=-MAX_STAGE_PAN_RAD, le=MAX_STAGE_PAN_RAD)]
        | None = None,
        reach_m: Annotated[float, Field(ge=0.12, le=APPROACH_MAX_REACH_M)]
        | None = None,
        height_m: Annotated[float, Field(ge=0.04, le=0.28)] = 0.08,
        pitch_deg: Annotated[float, Field(ge=-90.0, le=0.0)] | None = None,
        container: str | None = None,
    ) -> ToolResult:
        """Put the gripper straight above a table point with the jaws pointing down.

        Use it to look closely at one table point from a known pose. It leaves
        the arm far from rest, which the policy cannot start from, so inspect
        and then return with go_to_rest or aim_pan before vla_grasp. pan_rad is
        the heading (take it from the scan cell that showed the object) and
        reach_m the horizontal distance from the base; height_m is how high the
        fingertips stop above the table. The jaws point straight down where the
        arm can manage it and as steeply as it can otherwise; the result
        reports the pitch actually reached. When the exact point is outside the
        workspace the nearest reachable one is used instead and ``stage_moved_m``
        reports the offset, so the call stages the arm rather than failing.

        Called while the jaws hold something, it rises where the arm stands,
        crosses the table as high as the arm can (about 0.26 m) and only then
        descends over the opening, so a held object is not dragged through the
        rim of a container on the way; ``carried_at_m`` reports the height it
        crossed at.

        Args:
            pan_rad: Heading in radians, up to +-1.5, from locate_pixel or the
                scan cell that shows the object. Omit it, and reach_m, when
                naming a container instead.
            reach_m: Horizontal distance of the fingertips from the base,
                0.12-0.55 m. Past about 0.35 m the hand cannot stay vertical and
                the result reports the pitch it settled for; a point past the
                arm's real reach settles at the nearest one and reports
                stage_moved_m.
            container: Name a container that remember_container recorded, and
                the call aims at its reachable stage point and reports
                ``container.distance_m``, how far the tip ended from that
                point, with ``centred`` true within 3 cm. Prefer this to
                passing pan_rad and reach_m by hand.
            height_m: Fingertip height above the table, 0.04-0.28 m. Carrying
                something that hangs below the jaws needs the high end.
            pitch_deg: Hand pitch to arrive at, -90 straight down to 0 level.
                Omit for the default ladder, which starts at -90. A held object
                hangs square to the hand, so a flat hand carries it level with
                the table: about -10 for a staged hand-off to the policy.
        """
        self._check_cancelled()
        self._policy_engaged = False
        joints = self._current_joints()
        container_point = None
        if container is not None:
            container_point = self._remembered_container(container)
            turn = np.asarray(OVERVIEW_JOINTS_RAD, dtype=np.float64)
            pan_rad = float(
                self.kinematics.pan_toward(container_point, turn, pivot=(0.0, 0.0))
            )
            reach_m = float(np.hypot(container_point[0], container_point[1]))
            if not 0.12 <= reach_m <= APPROACH_MAX_REACH_M:
                raise ValueError(
                    f"{container} was measured {reach_m:.2f} m from the base, "
                    "outside the 0.12-0.55 m the arm stages in. Measure it "
                    "again from a pose where it is closer."
                )
        if pan_rad is None or reach_m is None:
            raise ValueError(
                "approach needs either pan_rad and reach_m, or the name of a "
                "container that remember_container recorded"
            )
        pan_rad, reach_m = float(pan_rad), float(reach_m)
        holding = self._is_holding()
        floor = self._carry_height_floor_m
        if holding and floor is not None and float(height_m) < floor:
            # A shallow container, such as a plate, gives an object hanging
            # below the jaws nowhere to go but the table. Refusing here keeps
            # that out of the planner's hands.
            raise ValueError(
                f"height_m {float(height_m):.2f} m is below the "
                f"{floor:.2f} m this task allows while the jaws hold an "
                "object: the object would reach the table and be pressed into "
                f"it. Use height_m {floor:.2f} m or more."
            )
        seed = np.asarray(OVERVIEW_JOINTS_RAD, dtype=np.float64)
        seed[0] = float(pan_rad)
        # The tip's yaw, not pan_rad itself: increasing shoulder_pan swings the
        # arm toward -y, so using pan_rad as a maths angle puts the target on
        # the mirrored side of the object.
        yaw = float(self.kinematics.forward(seed)["yaw"])
        direction = np.array([math.cos(yaw), math.sin(yaw)])
        requested = np.array([*direction * reach_m, self._table_z + height_m])
        start = self.kinematics.forward(joints)
        # The pitch ladder decides how upright the hand arrives. A carry wants
        # the flattest pose that still solves, or the object hangs at the
        # ladder's default 40 degrees and swings wide of the opening.
        if pitch_deg is None:
            pitches = APPROACH_PITCH_DEG
        else:
            # The requested angle first, then the rest of the ladder nearest to
            # it. At the far edge of the workspace only a flat hand reaches, and
            # giving up the hand angle rather than the point is what keeps the
            # object over the container instead of on its near rim.
            rest = sorted(APPROACH_PITCH_DEG, key=lambda value: abs(value - pitch_deg))
            pitches = (float(pitch_deg), *(v for v in rest if v != pitch_deg))
        candidates = self._approach_candidates(
            direction,
            reach_m,
            self._table_z + height_m,
            float(joints[4]),
            seed,
            pitches,
        )
        if not candidates:
            raise ValueError(
                f"no reachable pose near reach {reach_m:.2f} m, height "
                f"{height_m:.2f} m; try a smaller reach or a higher height"
            )
        last_error: ValueError | None = None
        carrying = self._is_holding()
        for target, pitch_deg in candidates:
            try:
                if carrying:
                    result = self._carry_onto(
                        target,
                        math.radians(pitch_deg),
                        float(joints[4]),
                        start,
                        seed,
                        floor_m=floor if carrying else None,
                    )
                else:
                    result = self._move_tool(
                        joints,
                        target,
                        math.radians(pitch_deg),
                        start,
                        float(joints[4]),
                        seed=seed,
                        allow_relax=True,
                        tolerance_m=APPROACH_TOLERANCE_M,
                        floor_m=floor if carrying else None,
                    )
            except ValueError as exc:
                last_error = exc
                continue
            result.data["tool"]["requested_xyz_m"] = _round3(requested)
            if container_point is not None:
                reached = np.asarray(
                    (result.data.get("tool") or {}).get("reached_xyz_m")
                    or [np.nan] * 3,
                    dtype=np.float64,
                )
                if np.isfinite(reached).all():
                    distance = float(
                        np.linalg.norm(reached[:2] - np.asarray(container_point)[:2])
                    )
                    result.data["container"] = {
                        "label": container,
                        "distance_m": round(distance, 3),
                        "centred": distance <= CONTAINER_CENTRE_TOLERANCE_M,
                    }
            result.data.update(self._hold_fields(_measured_opening(result.data)))
            moved = float(np.linalg.norm(target - requested))
            result.data["tool"]["stage_moved_m"] = round(moved, 3)
            if carrying and moved > 0.02 and "warning" not in result.data:
                result.data["warning"] = (
                    f"the arm settled {moved * 100:.1f} cm short of the requested "
                    "point: with a load it cannot reach this far. The object is "
                    "over the near part of the container, not its middle. Move "
                    "the container nearer the arm before using it again."
                )
            return result
        raise ValueError(
            f"no reachable pose near reach {reach_m:.2f} m, height "
            f"{height_m:.2f} m: {last_error}"
        )

    def _remembered_container(self, label: str) -> np.ndarray:
        """The recorded reachable stage point of ``label``."""
        masker = self._policy_masker
        labels = [] if masker is None else masker.container_labels()
        point = None if masker is None else masker.stage_world(label)
        if point is None:
            known = f"; recorded: {labels}" if labels else ""
            raise ValueError(
                f"no container named {label!r} has been measured{known}. Call "
                "remember_container on it before approaching it."
            )
        return np.asarray(point, dtype=np.float64)

    def _hold_fields(self, measured: float | None = None) -> dict[str, Any]:
        """What the jaws say right now, for every result the planner reads.

        ``measured`` is the opening the move just ended at. Recording it is
        what lets a slip during a carry turn the verdict false; without it the
        fields only repeated the state from before the move.
        """
        if measured is not None:
            self._gripper_history = [
                *self._gripper_history,
                float(measured),
            ][-GRIPPER_HISTORY_MAX:]
            if measured >= GRIPPER_WIDE_OPEN or measured < self._gripper_empty:
                # Wide open or fully closed: nothing can be between the jaws,
                # whatever the previous grasp said.
                self._holding_verdict = False
        state = self._current_grip()
        return {
            "holding": state.get("holding"),
            "grip_reason": state.get("grip_reason"),
        }

    def _carry_onto(
        self,
        target: np.ndarray,
        pitch: float,
        roll: float,
        start_pose: dict[str, Any],
        seed: np.ndarray,
        floor_m: float | None = None,
    ) -> ToolResult:
        """Rise, cross at clearance, then descend onto ``target``.

        A held object hangs below the fingertips, so the straight line to a
        staging point crosses the containers on the way at their own height.
        The arm rises where it stands, crosses the table as high as it can,
        and only then comes down over the opening.
        """
        joints = self._current_joints()
        pose = self.kinematics.forward(joints)
        position = np.asarray(pose["position"], dtype=np.float64)
        pitch_now = float(pose["pitch"])
        roll_now = float(joints[4])
        here_z = float(position[2])
        # Cross as high as the target allows, up to the tall-bin ceiling. The
        # rise at the current point only has to reach that crossing: raising to
        # 0.26 m with a steep hand is impossible and is not needed for a plate.
        cross = self._highest_solvable_z(
            float(target[0]),
            float(target[1]),
            pitch,
            roll,
            joints,
            self._table_z + CARRY_CLEARANCE_M,
        )
        cross_z = None if cross is None else cross[0]
        cross_pitch = pitch if cross is None else cross[1]
        if cross_z is None or cross_z < self._table_z + self._carry_cross_min_m:
            held = "at all" if cross_z is None else f"{cross_z:.2f} m high"
            raise ValueError(
                f"the arm can only carry the tip {held} at that point, below "
                f"the {self._carry_cross_min_m:.2f} m this task allows while "
                "table. Carrying it there would drag it along the surface and "
                "push the container away. Set the object down where it is and "
                "report that the container is too far for this arm."
            )
        carried_at: float | None = None
        lift = self._highest_solvable_z(
            float(position[0]),
            float(position[1]),
            pitch_now,
            roll_now,
            joints,
            cross_z,
        )
        lift_z = None if lift is None else lift[0]
        lift_pitch = pitch_now if lift is None else lift[1]
        try:
            if lift_z is not None and lift_z > here_z + 0.01:
                lift_point = np.array([position[0], position[1], lift_z])
                # A flat hand that holds the higher crossing is far from a
                # steep current one; start the solve from the turned overview
                # shape rather than the current pose.
                lift_seed = self._seed_toward(
                    float(position[0]), float(position[1]), joints
                )
                self._move_tool(
                    joints,
                    lift_point,
                    lift_pitch,
                    pose,
                    roll_now,
                    seed=lift_seed,
                    allow_relax=True,
                    floor_m=floor_m,
                )
                joints = self._current_joints()
            here = np.asarray(self.kinematics.forward(joints)["position"])
            across = np.array([target[0], target[1], cross_z])
            if float(np.linalg.norm(across - here)) > 0.01:
                # Turn the hand on the way across, while nothing is beside it.
                self._move_tool(
                    joints,
                    across,
                    cross_pitch,
                    pose,
                    roll,
                    seed=seed,
                    allow_relax=True,
                    floor_m=floor_m,
                )
            carried_at = float(
                self.kinematics.forward(self._current_joints())["position"][2]
            )
        except ValueError as exc:
            # The clearance move failed, so a straight descent from here is
            # exactly the drag across the table the rise exists to prevent.
            raise ValueError(
                f"the arm could not carry the object clear of the table at "
                f"that point ({exc}). Set it down where it is and report that "
                "the container is out of reach."
            ) from exc
        result = self._move_tool(
            self._current_joints(),
            target,
            pitch,
            start_pose,
            roll,
            seed=seed,
            allow_relax=True,
            tolerance_m=APPROACH_TOLERANCE_M,
            floor_m=floor_m,
        )
        result.data["tool"]["carried_at_m"] = (
            round(carried_at, 3) if carried_at is not None else None
        )
        if carried_at is not None and carried_at < (
            self._table_z + CARRY_CLEARANCE_M - 0.10
        ):
            # Past about 0.42 m the arm cannot hold a load as high as the carry
            # needs, so the crossing dropped to about the rim: the object was
            # dragged across the container instead of over it.
            result.data["warning"] = (
                f"the arm could only cross at {carried_at:.2f} m, about rim "
                "height, because this point is at the edge of what it can hold "
                "with a load. The object was dragged across the container: check "
                "it is not resting on the rim, and move the container nearer "
                "the arm before using it again."
            )
        return result

    def _highest_solvable_z(
        self,
        x: float,
        y: float,
        pitch: float,
        roll: float,
        reference: np.ndarray,
        top: float,
    ) -> tuple[float, float] | None:
        """The highest tip height at ``x, y`` with the pitch that holds it.

        The arm's height limit changes with reach and pitch; a height solvable
        at a flat hand is not solvable at a steep one. The returned pitch is
        the angle the height was solved at, so the caller moves the hand to it
        instead of keeping the current angle and failing the same pose again.
        The search stops at ``HEIGHT_SEARCH_BUDGET_S`` and returns the best
        height found by then.
        """
        # Each probe costs a solve, and a failing solve at the far edge takes
        # about 25 ms, so a whole sweep of heights needs more than the staging
        # budget. It runs once per carry, and a wrong answer here refuses a
        # carry the arm could make.
        deadline = time.monotonic() + HEIGHT_SEARCH_BUDGET_S
        seed = self._seed_toward(x, y, reference)
        height = min(float(top), self._table_z + CARRY_CLEARANCE_M)
        # A steeper hand needs a shorter arm, so the height a point can be
        # crossed at depends on the hand angle; near the edge only a flat hand
        # fits, and refusing those would drop the crossing to rim height. Try
        # the angles nearest the current one first, so the likely answer comes
        # early and the sweep stops.
        ladder = [
            math.radians(value)
            for value in sorted(
                APPROACH_PITCH_DEG, key=lambda value: abs(math.radians(value) - pitch)
            )
        ]
        angles = (float(pitch), *ladder)
        while (
            height >= self._table_z + MIN_TOOL_HEIGHT_M and time.monotonic() < deadline
        ):
            point = np.array([x, y, height])
            solved = self._first_solvable(point, angles, roll, seed, deadline)
            if solved is not None:
                return float(round(height, 3)), float(solved)
            height -= 0.02
        return None

    def _approach_candidates(
        self,
        direction: np.ndarray,
        reach_m: float,
        height_z: float,
        roll: float,
        seed: np.ndarray,
        pitches_deg: Sequence[float] = APPROACH_PITCH_DEG,
    ) -> list[tuple[np.ndarray, float]]:
        """Return the staging target and pitch to use, nearest the request first.

        The requested point is tried with every pitch of the ladder, so a far
        point keeps its position and gives up hand angle instead. Only when no
        pitch reaches it does one solve find the nearest reachable point, which
        the caller reports as ``stage_moved_m``. The search is bounded by
        ``APPROACH_SEARCH_BUDGET_S``. ``height_z`` is an absolute base-frame z.
        """
        deadline = time.monotonic() + APPROACH_SEARCH_BUDGET_S
        requested = np.array([*(direction * reach_m), height_z])
        angles = [math.radians(value) for value in pitches_deg]
        found = self._first_solvable(requested, angles, roll, seed, deadline)
        if found is not None:
            return [(requested, math.degrees(found))]
        try:
            nearest = self.kinematics.solve(
                requested,
                angles[0],
                roll=roll,
                reference=seed,
                max_shift_m=APPROACH_MAX_SHIFT_M,
            )
        except ValueError:
            return []
        point = np.asarray(nearest.position, dtype=np.float64)
        if point[2] < self._table_z + MIN_TOOL_HEIGHT_M:
            return []
        return [(point, math.degrees(nearest.pitch))]

    def _first_solvable(
        self,
        point: np.ndarray,
        angles: Sequence[float],
        roll: float,
        seed: np.ndarray,
        deadline: float,
    ) -> float | None:
        """Return the first pitch in ``angles`` that reaches ``point``, or None.

        Each probe is the exact solve: the ladder already steps the pitch, so
        the relaxed solve would retry the same angles at many times the cost.
        Only when the whole ladder fails is the flattest angle retried relaxed,
        because at the edge of the workspace, with the wrist rolled, the only
        pose may tilt the hand slightly above level.
        """
        for angle in angles:
            if time.monotonic() >= deadline:
                return None
            try:
                self.kinematics.solve(point, angle, roll=roll, reference=seed)
            except ValueError:
                continue
            return float(angle)
        if time.monotonic() >= deadline:
            return None
        try:
            solution = self.kinematics.solve(
                point, max(angles), roll=roll, reference=seed, allow_relax=True
            )
        except ValueError:
            return None
        return float(solution.pitch)

    def _seed_toward(self, x: float, y: float, reference: np.ndarray) -> np.ndarray:
        """A solver start at the overview shape, turned to face ``x, y``.

        Starting from the current pose fails when the arm has to turn far, for
        example across the table during a carry.
        """
        seed = np.asarray(OVERVIEW_JOINTS_RAD, dtype=np.float64)
        try:
            seed[0] = self.kinematics.pan_toward([x, y], seed, pivot=(0.0, 0.0))
        except ValueError:
            seed[0] = float(np.asarray(reference, dtype=np.float64)[0])
        return seed

    @tool(requires_action_model=True)
    def vla_grasp(
        self,
        max_chunks: Annotated[int, Field(ge=1, le=20)] = 4,
        prompt: str | None = None,
        stop_on_empty_grasp: bool = True,
        stop_when_holding: bool = False,
        from_staged_pose: bool = False,
    ) -> ToolResult:
        """Run bounded VLA action chunks; the policy continues from the current pose.

        A checkpoint that declares ``vla.start_pans_rad`` emits absolute joint
        targets trained from the rest pose, so a new attempt starts at rest or
        an aim_pan look pose, with at most one of shoulder_lift, elbow_flex and
        wrist_flex moved from rest (shoulder_pan may also turn). Any other
        start is refused, because from a staged Cartesian pose the policy
        replays its trained motion and can drive the arm into the scene. A
        policy without declared headings starts wherever the arm stands. A
        call that continues the current attempt resumes from wherever the
        policy stopped.

        The result's stop_reason is max_chunks, episode_end, empty_grasp, or
        stuck. empty_grasp means the fingers opened and then closed fully on
        nothing; confirm it in the images, because releasing an object in the
        box can end the same way. stuck means the joints stopped moving for
        four chunks while the policy kept commanding, which happens when the
        arm is blocked or the object is out of reach; recover the arm rather
        than calling again unchanged.

        Args:
            max_chunks: Number of policy action chunks to execute; each is 20 actions, about 1.3 s.
            prompt: Policy instruction; omit to use the instruction the policy was trained with.
            stop_on_empty_grasp: Stop after the chunk in which a grasp closed on nothing.
            stop_when_holding: Stop once the jaws hold something and the tip has
                risen LIFT_RISE_M above where the hold began, so the object is
                clear of the table and the arm can be taken over.
            from_staged_pose: Start from wherever the arm is, outside the poses
                the policy was trained from. Only for finishing a placement the
                planner already staged above a container; the policy may carry
                the object back toward its trained place instead of releasing.
        """
        if self.model is None:
            raise RuntimeError("vla_grasp requires --am-endpoint")
        instruction = (prompt or "").strip() or self.vla_instruction
        if not instruction:
            raise ValueError(
                "vla_grasp needs a prompt or vla.instruction in the robot config"
            )
        if not 1 <= int(max_chunks) <= 20:
            raise ValueError(f"max_chunks must be between 1 and 20, got {max_chunks}")
        if (
            self._mask_policy_image
            and self._policy_masker is not None
            and not self._policy_masker.ready
        ):
            raise ValueError(
                "this task masks the policy image: call set_policy_target to "
                "name the object to pick before vla_grasp"
            )
        if from_staged_pose:
            self._policy_release_tried = True
        else:
            # A new pick: the release permission starts over with it.
            self._policy_release_tried = False
        start_joints = np.asarray(self._current_joints())
        # Start-pose rules belong to the checkpoint, not to the arm: they apply
        # only when vla.start_pans_rad declares what the policy was trained on.
        start_pan = float(start_joints[0])
        off_anchor: float | None = None
        if self._policy_start_pans is not None:
            if not self._policy_engaged and not from_staged_pose:
                self._check_vla_start_pose(start_joints)
            nearest = min(self._policy_start_pans, key=lambda p: abs(p - start_pan))
            off_anchor = abs(start_pan - nearest)

        chunk_results: list[dict[str, Any]] = []
        historical_len = len(self._gripper_history)
        gripper_trace: list[float] = list(self._gripper_history)
        held_at: float | None = None
        stop_reason = "max_chunks"
        observation = dict(self.env.get_observation())
        joints = np.asarray(observation["states"])[:5]
        start_z = float(self.kinematics.forward(joints)["position"][2])
        if not gripper_trace:
            # Seed an empty trace with the opening at entry: a grasp that opens
            # and closes inside the first chunk then leaves a closure instead
            # of a single mid-width reading. A continuation keeps its history.
            gripper_trace.append(round(float(np.asarray(observation["states"])[-1]), 3))
        gripper_peak = float(np.asarray(observation["states"])[-1])
        still_chunks = 0
        advanced = False
        try:
            for _ in range(int(max_chunks)):
                self._check_cancelled()
                observation["task_descriptions"] = instruction
                policy_input = (
                    self._policy_masker(observation)
                    if self._mask_policy_image and self._policy_masker is not None
                    else observation
                )
                actions = self.model.predict(policy_input, options={"mode": "eval"})
                self._refuse_diverged_actions(actions)
                # The policy can grasp and lift inside one chunk; keep the height
                # at the chunk boundary so that rise is not measured from the
                # already lifted height at the next boundary.
                chunk_start_z = float(self.kinematics.forward(joints)["position"][2])
                try:
                    result = self.env.chunk_step(actions)
                except SO101ChunkExecutionError as exc:
                    self._policy_engaged = True
                    partial = exc.observation
                    if isinstance(partial, dict) and "states" in partial:
                        observation = dict(partial)
                        gripper = float(np.asarray(observation["states"])[-1])
                        gripper_trace.append(round(gripper, 3))
                        gripper_peak = max(gripper_peak, gripper)
                        joints = np.asarray(observation["states"])[:5]
                        advanced = True
                    raise
                self._policy_engaged = True
                chunk_results.append(result)
                observation = dict(result["observation"])
                gripper = float(np.asarray(observation["states"])[-1])
                gripper_trace.append(round(gripper, 3))
                gripper_peak = max(gripper_peak, gripper)
                moved = np.asarray(observation["states"])[:5]
                advanced = True
                if result.get("terminated") or result.get("truncated"):
                    joints = moved
                    stop_reason = "episode_end"
                    break
                if (
                    stop_on_empty_grasp
                    and gripper_peak > GRIPPER_OPENED
                    and gripper < self._gripper_empty
                ):
                    joints = moved
                    stop_reason = "empty_grasp"
                    break
                still_chunks = (
                    still_chunks + 1
                    if float(np.max(np.abs(moved - joints))) < STUCK_JOINT_DELTA_RAD
                    else 0
                )
                joints = moved
                if still_chunks >= STUCK_CHUNKS:
                    stop_reason = "stuck"
                    break
                if stop_when_holding:
                    # An attempt that opened, closed fully and opened again has
                    # missed: letting it run on carries an empty hand to wherever
                    # the policy liked to place things.
                    if _closed_on_nothing(
                        gripper_trace[historical_len:],
                        empty=self._gripper_empty,
                    ):
                        stop_reason = "empty_grasp"
                        break
                    tip = self.kinematics.forward(moved)["position"]
                    if _grip_state(
                        gripper_trace,
                        from_grasp=True,
                        empty=self._gripper_empty,
                        certain=self._gripper_certain,
                    )["holding"]:
                        if held_at is None:
                            # The hold may have started and lifted inside this
                            # chunk, so measure from the chunk boundary, not from
                            # the height at the boundary where the hold is seen.
                            held_at = min(float(tip[2]), chunk_start_z)
                        lifted = float(tip[2]) - held_at
                        if lifted >= LIFT_RISE_M:
                            stop_reason = "lifted"
                            break
                    else:
                        held_at = None
        finally:
            self._gripper_history = gripper_trace[-GRIPPER_HISTORY_MAX:]
            if advanced:
                state_after = _grip_state(
                    gripper_trace,
                    from_grasp=True,
                    empty=self._gripper_empty,
                    certain=self._gripper_certain,
                )
                if state_after.get("holding") is not None:
                    self._holding_verdict = bool(state_after["holding"])

        last = chunk_results[-1]
        masker = self._policy_masker
        policy_mask = (
            {}
            if masker is None or not self._mask_policy_image
            else {
                "policy_mask": {
                    "masked_chunks": masker.masked,
                    "unmasked_chunks": masker.unmasked,
                }
            }
        )
        grip = _grip_state(
            gripper_trace,
            from_grasp=True,
            empty=self._gripper_empty,
            certain=self._gripper_certain,
        )
        if grip.get("holding") is not None:
            self._holding_verdict = bool(grip["holding"])
        lifted = float(self.kinematics.forward(joints)["position"][2]) - (
            held_at if held_at is not None else start_z
        )
        data: dict[str, Any] = {
            **policy_mask,
            "ok": True,
            "instruction": instruction,
            "stop_reason": stop_reason,
            "diagnosis": _grasp_diagnosis(stop_reason, grip, lifted),
            "gripper_peak": gripper_peak,
            "gripper_end": round(
                float(np.asarray(last["observation"]["states"])[-1]), 3
            ),
            "gripper_trace": gripper_trace,
            **grip,
            "lifted_m": round(lifted, 3),
            **(
                {}
                if off_anchor is None
                else {"start_pan_off_trained_rad": round(off_anchor, 3)}
            ),
            "chunks_executed": len(chunk_results),
            "actions_executed": sum(
                int(item.get("steps_executed", 0)) for item in chunk_results
            ),
            "terminated": bool(last.get("terminated", False)),
            "truncated": bool(last.get("truncated", False)),
            "robot_state": self.env.get_robot_state(),
        }
        if off_anchor is not None and off_anchor > 0.1:
            data["warning"] = (
                f"this grasp started at pan {start_pan:+.2f} rad, "
                f"{off_anchor:.2f} rad away from the nearest trained heading: "
                f"the policy saw only {list(self._policy_start_pans)}. Start "
                "the next grasp from a cell scan_table returns."
            )
        return ToolResult(data=data)


def dump_state(
    primitives: SO101Primitives,
    state: EnvState,
    *,
    command: dict[str, Any] | None,
    result: dict[str, Any] | None,
    elapsed_s: float | None,
) -> StepRecord:
    """Capture the joint state and every configured camera in ``EnvState``.

    ``wrist_1`` is the policy camera: ``wrist.png`` is the policy crop exactly
    as the VLA receives it, and ``wrist_raw.png`` is the same camera at native
    resolution for the planner only. The crop throws away most of the frame,
    which matters on a white object over a white table. Additional cameras are
    stored as ``view_<n>.png`` at native resolution when the server provides
    raw frames and as the cropped ``extra_view_images`` otherwise.

    RLinf cameras deliver BGR arrays. The PNGs exist only for the planner and
    Dashboard, so they are flipped to RGB here; the VLA keeps the raw order it
    was trained on.
    """
    observation = primitives.env.get_observation()
    # One raw-frame read per step: it ships every camera at native resolution,
    # and reading it twice doubles that transfer for no new pixels.
    raw_frames = _raw_frames(primitives.env)
    with state.record_step(
        state=robot_state(observation["states"]),
        command=command,
        result=result,
        elapsed_s=elapsed_s,
    ) as step:
        main_image = observation.get("main_images")
        if main_image is not None:
            state.save("wrist.png", np.asarray(main_image)[..., ::-1], step=step)
        raw_main = _raw_main_frame(primitives.env, raw_frames)
        if raw_main is not None:
            state.save(
                "wrist_raw.png",
                _draw_crop_box(raw_main[..., ::-1], main_image),
                step=step,
            )
        extra_views = observation.get("extra_view_images")
        if extra_views is not None:
            views = list(
                np.asarray(extra_views).reshape(-1, *np.shape(extra_views)[-3:])
            )
            views = (
                _native_external_views(primitives.env, len(views), raw_frames) or views
            )
            for index, view in enumerate(views):
                state.save(f"view_{index + 1}.png", view[..., ::-1], step=step)
    return state.get(step)


def _draw_crop_box(raw: np.ndarray, crop: Any) -> np.ndarray:
    """Mark the policy's crop on the native frame so the planner can see it.

    The policy sees only the centred square of the wrist frame, scaled to
    its input size. Without the box drawn, judging "is the object inside the crop"
    from two images of different sizes is guesswork, and a grasp started with
    the object outside it runs blind.
    """
    if crop is None:
        return raw
    marked = np.array(raw, dtype=np.uint8, copy=True)
    height, width = marked.shape[:2]
    side = min(height, width)
    left = (width - side) // 2
    top = (height - side) // 2
    colour = np.array([255, 0, 255], dtype=np.uint8)
    thickness = max(2, side // 120)
    marked[top : top + thickness, left : left + side] = colour
    marked[top + side - thickness : top + side, left : left + side] = colour
    marked[top : top + side, left : left + thickness] = colour
    marked[top : top + side, left + side - thickness : left + side] = colour
    return marked


def _raw_frames(env: Any) -> dict[str, np.ndarray]:
    """Every camera at native resolution, from the client's cached frames.

    ``get_raw_frames`` reads the capture thread's cached frames, so it costs no
    extra capture and never moves the arm, but the frames are large: read them
    once per step and pass the result to both helpers below.
    """
    return {name: np.asarray(frame) for name, frame in env.get_raw_frames().items()}


def _raw_main_frame(
    env: Any, frames: dict[str, np.ndarray] | None = None
) -> np.ndarray | None:
    """Return the wrist camera at native resolution, or ``None``."""
    if frames is None:
        frames = _raw_frames(env)
    frame = frames.get(MAIN_CAMERA)
    return None if frame is None else np.asarray(frame)


def _native_external_views(
    env: Any,
    count: int,
    frames: dict[str, np.ndarray] | None = None,
) -> list[np.ndarray] | None:
    """Return the external cameras at native resolution, in observation order.

    ``extra_view_images`` lists the non-main cameras sorted by name, so the raw
    frames are taken in the same order. ``None`` keeps the cropped views when
    the server has no raw-frame RPC.
    """
    if frames is None:
        frames = _raw_frames(env)
    names = sorted(name for name in frames if name != MAIN_CAMERA)
    if len(names) != count:
        logger.warning(
            "SO-101 raw frames name %s but the observation has %d external views",
            names,
            count,
        )
        return None
    return [np.asarray(frames[name]) for name in names]


@tool(readonly=True, exclude=("state",))
def view_env_state(
    step: Annotated[int, Field(json_schema_extra={"default": -1})] = -1,
    *,
    state: EnvState,
) -> ToolResult:
    """Read an SO-101 joint-state snapshot and its camera images.

    The first image is the wrist camera at native resolution; judge positions
    in it. When a second image follows it is the policy crop exactly as the
    VLA policy sees it, so an object outside that crop is invisible to the
    policy. Any later images are external views of the workspace, in
    ``image_views`` order.
    """
    record = state.get(step)
    output = record.to_blob()
    images: list[bytes] = []
    image_views: list[str] = []
    if state.exists("wrist_raw.png", step=record.step_idx):
        output["image_wrist_path"] = str(
            state.artifact_path("wrist_raw.png", step=record.step_idx)
        )
        images.append(state.load_bytes("wrist_raw.png", step=record.step_idx))
        image_views.append("wrist")
    if state.exists("wrist.png", step=record.step_idx):
        if not state.exists("wrist_raw.png", step=record.step_idx):
            output["image_wrist_path"] = str(
                state.artifact_path("wrist.png", step=record.step_idx)
            )
            images.append(state.load_bytes("wrist.png", step=record.step_idx))
            image_views.append("wrist")
        else:
            output["image_vla_path"] = str(
                state.artifact_path("wrist.png", step=record.step_idx)
            )
            images.append(state.load_bytes("wrist.png", step=record.step_idx))
            image_views.append("vla")
    index = 1
    while state.exists(f"view_{index}.png", step=record.step_idx):
        output[f"image_view_{index}_path"] = str(
            state.artifact_path(f"view_{index}.png", step=record.step_idx)
        )
        images.append(state.load_bytes(f"view_{index}.png", step=record.step_idx))
        image_views.append(f"external_{index}")
        index += 1
    if image_views:
        output["image_views"] = image_views
    return ToolResult(data=output, images=images)
