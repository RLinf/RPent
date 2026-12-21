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
"""One LIBERO Flash plan: what it holds, and how it is replayed.

The program supplies the actions; perception supplies the coordinates. Each anchor
is re-read through the interface it was first read through -- a `segment` anchor
is re-segmented, because its offsets are relative to a mask centroid, and a wide
container seen at an angle has that centroid some way from where a pointing
model points. Point-grounded anchors are localized through the grounder.

Localization is two-stage: a coarse survey of the opening frame, then the arm
parks over each point-grounded anchor and asks again from the wrist, where the
object fills the view. The close reading is kept only when it agrees with the
coarse one, so a wrist view that found something else cannot overwrite a
correct answer.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from components.models.molmo.client import MolmoClient
from robots.libero import tools as libero_tools
from robots.libero.flash.prompts import build as prompt_for
from robots.libero.memory import replay_directory
from rpent.session import EnvState

#: ``<family>_<suite>_t<task>_s<seed>``, the tag the CLI builds per cell.
_CELL = re.compile(r"^(10|goal|object|spatial)_(task|swap)_t(\d+)_s(\d+)$")


#: A close reading further than this from the coarse one has found something
#: else, so the coarse one stands.
REFINE_ACCEPT = 0.05
#: Beyond this a waypoint was not written relative to any located object.
MAX_ATTACH = 0.20
#: The reachable workspace. A reading outside it is not a position.
REACH = 0.45
#: How far a held object can plausibly sit from the gripper holding it.
MAX_HELD = 0.06
#: A wrist reading of a held object lands short of its centre, further the
#: taller it is. These coefficients correct that height-dependent parallax.
PARALLAX = {"x": (0.0231, 0.0610), "y": (-0.0029, 0.2056)}
#: How many times a pick that did not take hold is retried by replaying its
#: approach. No reset is involved; the episode continues.
PICK_ATTEMPTS = 3
#: Preserve the Flash Mode replay's established grasp acceptance thresholds,
#: while leaving ``pi0_pick`` as the single owner of the success decision.
FLASH_PICK_THRESHOLDS = {
    "lift_thresh": 0.04,
    "gripper_closed_thresh": 0.07,
    "gripper_open_thresh": 0.003,
    "descent_thresh": 0.0,
}


def profile(
    state: EnvState,
    step: int,
    camera: str,
    col: float,
    row: float,
    spread: int = 45,
    samples: int = 9,
):
    """A phrase's pixel, and what the depth map says along a line through it.

    One reading names a point on a surface; several down the object's own
    height say where its top is and whether the line stayed on one surface at
    all. Readings that fall far below the highest have left the object for the
    table behind it and are dropped.
    """
    points = []
    for offset in np.linspace(-spread, spread, samples):
        found = libero_tools.back_project(
            row=int(round(row + offset)),
            col=int(round(col)),
            step=step,
            camera=camera,
            resolution="high",
            state=state,
        )
        world = found.data.get("world_xyz") if not found.is_error else None
        if isinstance(world, list) and len(world) >= 3 and all(np.isfinite(world[:3])):
            points.append([float(v) for v in world[:3]])
    if not points:
        return None
    array = np.array(points)
    keep = array[array[:, 2] > array[:, 2].max() - 0.03]
    span = float(np.ptp(keep[:, 2]))
    centre = np.median(keep[:, :2], 0)
    return {
        "xy": centre,
        "z_top": float(keep[:, 2].max()),
        "z_span": span,
        "corrected": centre
        - np.array(
            [
                PARALLAX["x"][0] + PARALLAX["x"][1] * span,
                PARALLAX["y"][0] + PARALLAX["y"][1] * span,
            ]
        ),
    }


def locate(molmo: MolmoClient, state: EnvState, step: int, camera: str, query: str):
    image = _image_bytes(state, step, camera)
    if image is None:
        return None
    found = molmo.ground(image, query)
    if not found.found:
        return None
    col, row = found.point_xy
    return profile(state, step, camera, col, row)


def held_body(molmo: MolmoClient, state: EnvState, step: int, query: str):
    """What is in the gripper, sampled on a grid because a line may miss it."""
    image = _image_bytes(state, step, "wrist")
    if image is None:
        return None
    found = molmo.ground(image, query)
    if not found.found:
        return None
    col, row = found.point_xy
    points = []
    for dc in (-40, 0, 40):
        for dr in (-40, 0, 40):
            got = libero_tools.back_project(
                row=int(round(row + dr)),
                col=int(round(col + dc)),
                step=step,
                camera="wrist",
                resolution="high",
                state=state,
            )
            world = got.data.get("world_xyz") if not got.is_error else None
            if (
                isinstance(world, list)
                and len(world) >= 3
                and all(np.isfinite(world[:3]))
            ):
                points.append([float(v) for v in world[:3]])
    if len(points) < 4:
        return None
    array = np.array(points)
    centre = np.median(array[:, :2], 0)
    near = array[np.linalg.norm(array[:, :2] - centre, axis=1) < 0.05]
    if len(near) < 3:
        return None
    span = float(np.ptp(array[:, 2]))
    return {
        "xy": np.median(near[:, :2], 0)
        - np.array(
            [
                PARALLAX["x"][0] + PARALLAX["x"][1] * span,
                PARALLAX["y"][0] + PARALLAX["y"][1] * span,
            ]
        )
    }


def _image_bytes(state: EnvState, step: int, camera: str):
    name = "agentview_high.png" if camera == "agentview" else "wrist_high.png"
    try:
        return state.load_bytes(name, step=step)
    except Exception:
        return None


def action_result(raw):
    if not isinstance(raw, dict):
        return {}
    log = raw.get("log")
    if isinstance(log, dict) and isinstance(log.get("result"), dict):
        return log["result"]
    return raw


def pick_succeeded(raw) -> bool:
    """Return the success decision made by ``pi0_pick`` itself."""
    return action_result(raw).get("success") is True


def execute(toolkit: Any, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Execute one toolkit action and turn its error result into an exception."""
    result = toolkit.execute_tool(name, arguments)
    if result.is_error:
        raise RuntimeError(f"{name} failed: {result.data['error']}")
    return result.data


def _motion_retry(
    name: str, arguments: dict[str, Any], result: dict[str, Any]
) -> tuple[str, dict[str, Any]]:
    """Freeze relative targets so an approach retry cannot accumulate increments."""
    retry = dict(arguments)
    if name == "move_delta":
        for key in ("dxyz", "rotation_vector_world", "delta_pitch", "delta_yaw"):
            retry.pop(key, None)
        retry.update(
            xyz=result["target_xyz"],
            gripper=arguments.get("gripper", "hold"),
            max_steps=result["max_steps"],
            step_clip=arguments.get("step_clip", 0.008),
            tol=arguments.get("tol", 0.003),
        )
        orientation = {
            argument: result[field]
            for field, argument in (
                ("target_quaternion_xyzw", "quaternion_xyzw"),
                ("target_pitch", "target_pitch"),
                ("target_yaw", "target_yaw"),
            )
            if field in result
        }
        retry.update(orientation)
        for key in ("pitch_step", "yaw_step", "ori_tol"):
            if retry.get(key) is None:
                retry.pop(key, None)
        name = "move_pose" if orientation else "move_to"
    elif name == "move_pose" and arguments.get("xyz") is None:
        retry["xyz"] = result["target_xyz"]
    return name, retry


def plans(root: Path) -> Path:
    """Require Flash plans in the selected memory; synchronization belongs to the CLI."""
    if not any(root.glob("*_plan.json")):
        raise FileNotFoundError(
            f"no Flash plans found under {root}; use "
            "python -m robots.libero.memory sync --memory-version GPT_5.5_xhigh "
            "and pass its output as --memory-profile local --memory-dir <root>"
        )
    return root


def load(root: Path, plan_name: str) -> dict:
    """Read one program: its plan, and the anchors its coordinates were written against."""
    plan = json.loads((root / f"{plan_name}_plan.json").read_text())["plan"]
    anchors = json.loads((root / f"{plan_name}_anchors.json").read_text())["anchors"]
    return {
        "plan": plan,
        "reference": {a["phrase"]: np.array(a["median_xy"]) for a in anchors},
        "locator_of": {a["phrase"]: a["locator"] for a in anchors},
    }


def replay(
    toolkit: Any,
    molmo: MolmoClient,
    program: dict,
    note: Callable[[str], None] = lambda _: None,
) -> dict:
    """Run one program against the scene the toolkit is holding open.

    The episode is single-attempt: a pick that does not take hold is retried in
    place by replaying its approach, and its carry is skipped if it still does
    not, but the environment is never reset back to a clean state.
    """
    plan = program["plan"]
    reference = program["reference"]
    locator_of = program["locator_of"]

    state = toolkit.state

    def look() -> int:
        """The step the toolkit recorded for the action just executed.

        Every tool that moves the arm records one on its way out, so this only
        has to name it -- dumping again would file the same observation twice.
        """
        step = state.latest_step
        if step is None:
            raise RuntimeError("Flash Mode replay requires an initialized environment")
        return step

    def finished() -> bool:
        return bool(toolkit.solved())

    # Toolkit initialization resets the environment and records its opening
    # observation before the planner starts.
    opening = look()

    live: dict[str, np.ndarray] = {}
    for phrase in reference:
        if locator_of.get(phrase) == "segment":
            # One phrase the segmenter cannot place must not end the episode:
            # the rest of the anchors, and the actions that hang off them,
            # are still worth running.
            try:
                found = execute(
                    toolkit,
                    "segment",
                    {
                        "prompt": phrase,
                        "camera": "agentview",
                        "step": opening,
                        "min_score": 0.2,
                    },
                )
            except RuntimeError as exc:
                note(f"      {phrase[:26]!r} segmentation failed: {exc}")
                found = {}
            world = found.get("world_xyz")
            xy = (
                np.array(world[:2], dtype=float)
                if isinstance(world, list) and len(world) >= 2
                else None
            )
        else:
            got = locate(
                molmo, state, opening, "agentview", prompt_for("survey", phrase)
            )
            xy = got["xy"] if got else None
        if xy is None or max(abs(xy[0]), abs(xy[1])) > REACH:
            note(f"      {phrase[:26]!r} not located, or out of reach")
            continue
        if any(np.linalg.norm(a - xy) < 0.03 for a in live.values()):
            continue
        live[phrase] = xy
    note(
        "    survey "
        + "  ".join(f"{p[:18]}=({a[0]:+.3f},{a[1]:+.3f})" for p, a in live.items())
    )

    # Park over each point-grounded anchor and read it again from close range,
    # keeping the second reading only when it agrees with the first.
    hover = max(
        (
            s["arguments"]["xyz"][2]
            for s in plan
            if s["action"] in {"move_to", "move_pose"} and s["arguments"].get("xyz")
        ),
        default=0.72,
    )
    for phrase in list(live):
        if locator_of.get(phrase) == "segment":
            continue
        coarse = live[phrase]
        try:
            execute(
                toolkit,
                "move_to",
                {
                    "xyz": [
                        round(float(coarse[0]), 4),
                        round(float(coarse[1]), 4),
                        float(hover),
                    ],
                    "gripper": -1,
                    "step_clip": 0.02,
                    "max_steps": 150,
                    "tol": 0.012,
                },
            )
        except Exception:
            continue
        close = locate(molmo, state, look(), "wrist", prompt_for("refine", phrase))
        if close is None:
            continue
        gap = float(np.linalg.norm(close["xy"] - coarse))
        if gap > REFINE_ACCEPT:
            note(f"      {phrase[:20]!r} close reading {gap:.3f} away, rejected")
            continue
        note(f"      {phrase[:20]!r} refined by {gap:.3f}")
        live[phrase] = close["xy"]

    offset = np.zeros(2)
    gripper_closed = False
    held_phrase = "object"
    recent: list[tuple[str, dict]] = []
    skip_suffix = False
    for entry in plan:
        if finished():
            break
        name = entry["action"]
        arguments = dict(entry["arguments"])
        if skip_suffix:
            # A pick that never took hold must not fall through into its
            # carry: an empty gripper crossing the workspace knocks over
            # whatever an earlier transaction put down.
            if name == "release":
                skip_suffix = False
                recent.clear()
                continue
            if name != "pi0_pick":
                continue
            skip_suffix = False
        if name in {"move_to", "move_pose", "move_delta"}:
            grip = arguments.get("gripper", "hold" if name == "move_delta" else -1)
            closed = gripper_closed if grip in ("hold", 0) else grip > 0
            xyz = arguments.get("xyz")
            if name == "move_to" or (name == "move_pose" and xyz is not None):
                if xyz is None or len(xyz) != 3:
                    continue
                target = np.array(xyz[:2], dtype=float)
                phrase = entry.get("anchor")
                attached = (
                    phrase is not None and entry.get("anchor_distance", 9) <= MAX_ATTACH
                )
                if attached and phrase not in live:
                    note(f"      {phrase[:26]!r} unavailable; stopping replay")
                    break
                if attached:
                    target = live[phrase] + np.array(entry["offset"])
                if closed:
                    target = target - offset
                if max(abs(target[0]), abs(target[1])) > REACH:
                    continue
                arguments["xyz"] = [
                    round(float(target[0]), 4),
                    round(float(target[1]), 4),
                    float(xyz[2]),
                ]
            execute(toolkit, name, arguments)
            motion = state.get(look()).result or {}
            if motion.get("steps_used", 0) > 0:
                gripper_closed = closed
        elif name in {"segment", "segment_point"}:
            continue
        elif name in {"pi0_pick", "pi0_doubled"}:
            prompt = str(arguments.get("prompt", ""))
            stripped = re.sub(r"^(pick up|grasp)\s+the\s+", "", prompt, flags=re.I)
            held_phrase = re.split(r"\b(on|in|into|inside|by|and)\b", stripped)[
                0
            ].strip()
            if name == "pi0_pick":
                arguments.update(FLASH_PICK_THRESHOLDS)
            raw = execute(toolkit, name, arguments)
            look()
            if name == "pi0_pick" and not pick_succeeded(raw):
                for _ in range(PICK_ATTEMPTS - 1):
                    if finished():
                        break
                    for again, again_args in recent:
                        execute(toolkit, again, dict(again_args))
                    raw = execute(toolkit, name, dict(arguments))
                    look()
                    if pick_succeeded(raw):
                        break
                if not pick_succeeded(raw):
                    note("      pick unconfirmed, skipping its carry")
                    skip_suffix = True
            gripper_closed = name == "pi0_pick" and pick_succeeded(raw)
        elif name == "set_gripper":
            execute(toolkit, name, arguments)
            held_step = look()
            record = state.get(held_step)
            result = record.result
            if result and result["steps_used"] > 0 and result["gripper"] != 0:
                gripper_closed = result["gripper"] > 0
            body = held_body(molmo, state, held_step, prompt_for("held", held_phrase))
            eef = np.asarray(record.state["robot0_eef_pos"][:2])
            candidate = body["xy"] - eef if body is not None else None
            if candidate is not None and np.linalg.norm(candidate) <= MAX_HELD:
                offset = candidate
                note(f"      held offset ({offset[0]:+.4f},{offset[1]:+.4f})")
            else:
                offset = np.zeros(2)
        elif name == "release":
            execute(toolkit, name, arguments)
            offset = np.zeros(2)
            gripper_closed = False
            look()
        elif name in {"rotate_wrist", "rotate_pitch"}:
            frame_start = toolkit.primitives.recorded_frame_count()
            execute(toolkit, name, arguments)
            look()
            # Rotation receipts count convergence checks; frames count env steps.
            if toolkit.primitives.recorded_frame_count() > frame_start:
                grip = arguments.get("gripper", 1)
                if grip != 0:
                    gripper_closed = grip > 0
        else:
            execute(toolkit, name, arguments)
            look()
        if name in {"release", "pi0_pick", "pi0_doubled"}:
            recent.clear()
        elif name in {
            "move_to",
            "move_pose",
            "move_delta",
            "set_gripper",
            "rotate_wrist",
        }:
            recent.append(
                _motion_retry(name, arguments, state.get(look()).result or {})
            )
            recent = recent[-6:]

    return {"done": finished(), "anchors": len(live), "plan": len(plan)}


def run_flash(
    toolkit: Any, cell_tag: str, note: Callable[[str], None] = lambda _: None
) -> dict:
    """Replay the program for one cell, named the way the CLI names its cells.

    The ``RobotSpec`` hook behind ``--planner flash``: everything LIBERO
    knows about its own plans -- how a tag maps to a program, and where its
    grounder is -- stays here, so the planner needs to know none of it.
    """
    match = _CELL.match(cell_tag)
    if not match:
        raise ValueError(
            f"cannot read the cell tag {cell_tag!r}; "
            "expected <family>_<suite>_t<task>_s<seed>"
        )
    # The seed selects the layout to solve, not the plan used to solve it.
    family, suite, task, _ = match.groups()
    key = f"{suite}_t{task}"
    root = plans(replay_directory(toolkit.memory.root))
    plan_name = f"{family}_{key}"
    if not all(
        (root / f"{plan_name}_{suffix}.json").is_file()
        for suffix in ("plan", "anchors")
    ):
        raise FileNotFoundError(
            f"no complete Flash plan for {family}/{key} under {root}; "
            "both plan and anchors files are required"
        )

    molmo = toolkit.primitives.molmo_client
    if molmo is None:
        raise RuntimeError(
            "no grounder: Flash plans need a Molmo server named by --molmo-endpoint"
        )
    note(f"replaying the {family}/{key} program")
    return {
        **replay(toolkit, molmo, load(root, plan_name), note),
        "program": f"{family}/{key}",
    }
