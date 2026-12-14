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

"""Cross-benchmark hybrid working-memory compaction for stateless code policy.

Division of labor:
1. Deterministic program layer (benchmark-agnostic, zero ground truth):
   - Epoch 0 zero-drift guarantee (byte-identical to full-feedback prefix before compaction).
   - Holding-aware compaction trigger (soft_cells when not holding, hard_cells ceiling,
     plus projected character-budget guard) and epoch seed bumping.
   - Multi-epoch objective physical ledger across single-arm, bimanual, mobile-base,
     parallel-jaw, and revolute-gripper robots.
   - Deterministic recovery guidance derived strictly from measured outcomes.
2. Multimodal Before-vs-After visual-diff layer (``v19_hybrid``):
   - Compares the epoch-start overview frame (BEFORE) against the current live
     overview frame (AFTER) alongside the objective physical ledger.
   - Emits strictly factual 3-line visual observations (``BEFORE_VS_AFTER``,
     ``EXCLUDED_CANDIDATES``, ``UNTRIED_IN_SCENE``) without action plans or code.
   - Gracefully degrades to the deterministic ledger on any endpoint error.
"""

from __future__ import annotations

import base64
import io
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from PIL import Image

from rpent.stateless.history import project_step_feedback

DEFAULT_SOFT_CELLS = 18
DEFAULT_HARD_CELLS = 24
DEFAULT_SOFT_TEXT_CHARS = 90_000
DEFAULT_HARD_TEXT_CHARS = 120_000
MAX_PRIOR_EPOCH_SUMMARIES = 4

VALID_MODES = frozenset({"off", "v16_deterministic", "v19_hybrid"})

BENCH_DEFAULT_THRESHOLDS: dict[str, tuple[int, int]] = {
    "vlabench": (18, 24),
    "robolab": (18, 24),
    "robodojo": (16, 22),
    "robocasa": (16, 22),
    "robotwin": (14, 20),
    "robocoliseum": (14, 20),
    "libero": (12, 16),
    "robopaint": (16, 22),
}

BENCH_COMPACTION_HINTS: dict[str, str] = {
    "vlabench": (
        "Scene focus: distinguish similar candidate items by color, shape, label, "
        "or symbol, and check beside/around any unmoved target for a nearby "
        "interactive button, switch, or lever."
    ),
    "robolab": (
        "Scene focus: distinguish tabletop candidates and target zones clearly, "
        "and check around any immovable part for an interactive switch, button, "
        "handle, or lever."
    ),
    "robodojo": (
        "Scene focus: report left-arm and right-arm object positions and tabletop "
        "target zones separately, noting which target objects/parts remain untouched."
    ),
    "robocasa": (
        "Scene focus: note mobile base position relative to counters/appliances "
        "and whether doors, drawers, knobs, or faucets visually changed state."
    ),
    "robotwin": (
        "Scene focus: report left-arm and right-arm object positions and handoff "
        "progress separately, noting which target objects/parts remain untouched."
    ),
    "libero": (
        "Scene focus: distinguish similar objects and containers visually, and "
        "note the open/closed state of drawers, microwaves, or stoves and goal alignment."
    ),
    "robocoliseum": (
        "Scene focus: distinguish candidate objects robustly across lighting or "
        "texture variation, and note whether the target visibly entered the goal zone."
    ),
    "robopaint": (
        "Scene focus: compare the painted strokes on the canvas against the target "
        "image; note which strokes or regions are already painted vs still missing or misaligned."
    ),
}

VISUAL_DIFF_SYSTEM_PROMPT = (
    "You are a strictly factual visual-diff memory summarizer for a robotic "
    "manipulation agent. The episode is STILL INCOMPLETE (task_success=False) "
    "and the physical scene is NOT reset.\n"
    "You are given: (1) the task instruction, (2) an OBJECTIVE PHYSICAL LEDGER "
    "from robot sensors (never contradict these facts), (3) the Epoch-start "
    "image (BEFORE), and (4) the current live image (AFTER).\n"
    "Report ONLY factual visual differences and candidate exclusion. "
    "Do NOT write action plans, hypotheses, coordinates, Python code, tool calls, "
    "JSON, or markdown code fences.\n"
    "Strict format: plain English ONLY, <= 85 words total, EXACTLY these 3 lines:\n"
    "BEFORE_VS_AFTER: Concrete visual changes between BEFORE and AFTER (what "
    "moved, whether an object is currently held/suspended in the gripper, where "
    "it landed, door/drawer/switch state, or what did not move).\n"
    "EXCLUDED_CANDIDATES: Only clearly wrong-identity distractor objects already "
    "tested in ambiguous multi-candidate scenes, or a specific failing grasp point. "
    "NEVER exclude any object whose appearance or label matches the specific target "
    "named in the task instruction (if a grasp slipped, dropped, or knocked it over, "
    "state that in BEFORE_VS_AFTER rather than excluding it), and NEVER exclude "
    "the task's required target container/destination (bin/plate/bowl/box).\n"
    "UNTRIED_IN_SCENE: Other visible candidate objects, graspable parts, or "
    "nearby interactive controls (buttons/switches/levers/handles) in AFTER not yet tried."
)


def _pair_has_bilateral_contact(contacts: Any) -> bool:
    if not isinstance(contacts, Mapping):
        return False
    left_tokens = {
        c.get("token")
        for c in (contacts.get("left") or ())
        if isinstance(c, Mapping) and c.get("token")
    }
    right_tokens = {
        c.get("token")
        for c in (contacts.get("right") or ())
        if isinstance(c, Mapping) and c.get("token")
    }
    return bool(left_tokens & right_tokens)


def _pair_has_strong_unilateral_contact(
    contacts: Any, *, min_force_n: float = 1.0
) -> bool:
    if not isinstance(contacts, Mapping):
        return False
    for side in ("left", "right"):
        for item in contacts.get(side) or ():
            if not isinstance(item, Mapping):
                continue
            force = item.get("normal_force_n")
            try:
                if force is not None and float(force) >= min_force_n:
                    return True
            except (TypeError, ValueError):
                continue
    return False


def _revolute_gripper_holding(arm_state: Mapping[str, Any]) -> bool:
    """Detect held object on revolute grippers (e.g. Robotiq 2F-85: 0 open, ~0.785 closed)."""
    jpos = arm_state.get("gripper_joint_positions_rad")
    if not isinstance(jpos, list) or not jpos:
        return False
    try:
        vals = [float(x) for x in jpos]
    except (TypeError, ValueError):
        return False
    return any(0.04 <= v <= 0.72 for v in vals)


def _arm_appears_holding(arm_state: Any) -> bool:
    if not isinstance(arm_state, Mapping):
        return False
    c_info = arm_state.get("contact") or {}
    if isinstance(c_info, Mapping):
        contacts = c_info.get("contacts") or {}
        if _pair_has_bilateral_contact(contacts):
            return True
        if _pair_has_strong_unilateral_contact(contacts):
            return True
        if c_info.get("available"):
            return False
    target = arm_state.get("gripper_target_m")
    qpos = arm_state.get("gripper_qpos_m")
    if (
        isinstance(target, list)
        and target
        and isinstance(qpos, list)
        and qpos
        and float(target[0]) < 0.015
        and (sum(float(x) for x in qpos) / len(qpos)) > 0.003
    ):
        return True
    native_target = arm_state.get("native_gripper_target")
    if (
        isinstance(native_target, (int, float))
        and float(native_target) > 0.5
        and isinstance(qpos, list)
        and qpos
        and (sum(float(x) for x in qpos) / len(qpos)) > 0.003
    ):
        return True
    if (not isinstance(qpos, list) or not qpos) and _revolute_gripper_holding(arm_state):
        return True
    return False


def robot_appears_holding(state: Mapping[str, Any] | None) -> bool:
    """Benchmark-agnostic hold check across single-arm and bimanual schemas."""
    if not isinstance(state, Mapping):
        return False
    # Accept either raw state dict or context envelope {"state": {...}}.
    root = state.get("state") if isinstance(state.get("state"), Mapping) else state
    robot = root.get("robot") if isinstance(root, Mapping) else None
    if not isinstance(robot, Mapping):
        return False
    if _arm_appears_holding(robot):
        return True
    arms = robot.get("arms")
    if isinstance(arms, Mapping):
        for arm_state in arms.values():
            if _arm_appears_holding(arm_state):
                return True
    return False


def estimate_window_chars(records_slice: Sequence[Mapping[str, Any]]) -> int:
    """Estimate actual model-facing prompt chars (projected history + step_feedback)."""
    if not records_slice:
        return 0
    try:
        projected_history = [
            {
                k: v
                for k, v in (row or {}).items()
                if k not in ("state", "calls", "last_tool_result", "stdout", "stderr")
            }
            for row in records_slice
        ]
        projected_steps = project_step_feedback(records_slice)
        return len(
            json.dumps(
                {"h": projected_history, "s": projected_steps},
                ensure_ascii=False,
                default=str,
            )
        )
    except Exception:
        return 0


def _extract_query(act: Mapping[str, Any], res: Mapping[str, Any]) -> str | None:
    target = act.get("target")
    if isinstance(target, Mapping) and target.get("query"):
        return " ".join(str(target["query"]).split())[:72]
    if act.get("query"):
        return " ".join(str(act["query"]).split())[:72]
    grounding = res.get("grounding")
    if isinstance(grounding, Mapping) and grounding.get("query"):
        return " ".join(str(grounding["query"]).split())[:72]
    return None


def _is_close_cmd(gcmd: Any) -> bool:
    return gcmd in (1, 1.0, "close", "closed")


def _is_open_cmd(gcmd: Any) -> bool:
    return gcmd in (-1, -1.0, "open", "opened")


def _extract_arm_snapshots(
    rob: Mapping[str, Any], act: Mapping[str, Any]
) -> list[tuple[str, Any, bool, int, int, bool, Any]]:
    arms = rob.get("arms")
    if isinstance(arms, Mapping) and arms:
        out = []
        for arm_name, av in sorted(arms.items()):
            if not isinstance(av, Mapping):
                continue
            c_info = av.get("contact") or {}
            contacts = c_info.get("contacts") or {} if isinstance(c_info, Mapping) else {}
            lc = len(contacts.get("left") or ()) if isinstance(contacts, Mapping) else 0
            rc = len(contacts.get("right") or ()) if isinstance(contacts, Mapping) else 0
            bilat = _pair_has_bilateral_contact(contacts)
            c_avail = bool(isinstance(c_info, Mapping) and c_info.get("available"))
            if not bilat and not c_avail:
                bilat = _arm_appears_holding(av)
            out.append(
                (
                    str(arm_name),
                    av.get("eef_position_world_m"),
                    bilat,
                    lc,
                    rc,
                    c_avail,
                    av.get("gripper_qpos_m"),
                )
            )
        if out:
            return out
    c_info = rob.get("contact") or {}
    contacts = c_info.get("contacts") or {} if isinstance(c_info, Mapping) else {}
    lc = len(contacts.get("left") or ()) if isinstance(contacts, Mapping) else 0
    rc = len(contacts.get("right") or ()) if isinstance(contacts, Mapping) else 0
    bilat = _pair_has_bilateral_contact(contacts)
    c_avail = bool(isinstance(c_info, Mapping) and c_info.get("available"))
    if not bilat and not c_avail:
        bilat = _arm_appears_holding(rob)
    arm_key = str(act.get("arm") or rob.get("selected_arm") or "main")
    return [
        (
            arm_key,
            rob.get("eef_position_world_m"),
            bilat,
            lc,
            rc,
            c_avail,
            rob.get("gripper_qpos_m"),
        )
    ]


def summarize_epoch_facts(
    records_slice: Sequence[Mapping[str, Any]],
    *,
    epoch_index: int,
    start_cell: int,
    end_cell: int,
    max_lines: int = 24,
) -> tuple[dict[str, Any], dict[str, Any], str]:
    """Extract deterministic epoch summary, objective stats, and compact action trace."""
    query_counts: dict[str, list[Any]] = {}
    query_order: list[str] = []
    lines: list[str] = []
    total_acts = 0
    close_attempts = 0
    bilateral_grasps = 0
    successful_transports = 0
    releases_after_transport = 0
    base_moves = 0
    stalls = 0
    arm_trackers: dict[str, dict[str, Any]] = {}

    for rel_c, row in enumerate(records_slice):
        cell_idx = start_cell + rel_c
        for a_idx, call in enumerate(row.get("calls") or ()):
            if not isinstance(call, Mapping):
                continue
            total_acts += 1
            raw_act = call.get("act")
            if isinstance(raw_act, Mapping):
                act: dict[str, Any] = dict(raw_act)
            else:
                args = call.get("arguments")
                act = {
                    "primitive": call.get("tool") or "act",
                    **(dict(args) if isinstance(args, Mapping) else {}),
                }
            raw_env = call.get("result")
            if isinstance(raw_env, Mapping) and isinstance(raw_env.get("result"), Mapping):
                res: Mapping[str, Any] = raw_env["result"]
                rob_cand = res.get("robot")
                if not isinstance(rob_cand, Mapping) and isinstance(
                    raw_env.get("state"), Mapping
                ):
                    rob_cand = raw_env["state"].get("robot")
            elif isinstance(raw_env, Mapping):
                res = raw_env
                rob_cand = res.get("robot")
            else:
                res = {}
                rob_cand = None
            rob: Mapping[str, Any] = rob_cand if isinstance(rob_cand, Mapping) else {}

            prim = str(act.get("primitive") or "act")
            gcmd = act.get("gripper")
            act_arm = act.get("arm")
            if prim == "move_base":
                base_moves += 1
            q = _extract_query(act, res)
            if q:
                qk = q.lower()
                if qk not in query_counts:
                    query_counts[qk] = [0, q]
                    query_order.append(qk)
                query_counts[qk][0] += 1

            ex = res.get("execution") if isinstance(res.get("execution"), Mapping) else {}
            stop = (ex.get("stop_reason") if isinstance(ex, Mapping) else None) or res.get(
                "status"
            ) or ""
            if stop == "stalled" or res.get("status") == "execution_failed":
                stalls += 1
            if prim == "set_gripper" and _is_close_cmd(gcmd):
                close_attempts += 1

            arm_snaps = _extract_arm_snapshots(rob, act)
            any_bilat = False
            for arm_key, eef, bilat, _lc, _rc, _c_avail, _qpos in arm_snaps:
                tr = arm_trackers.setdefault(
                    arm_key,
                    {
                        "holding": False,
                        "hold_start_xyz": None,
                        "had_transport_in_hold": False,
                    },
                )
                if bilat:
                    any_bilat = True
                    if not tr["holding"]:
                        tr["holding"] = True
                        tr["had_transport_in_hold"] = False
                        tr["hold_start_xyz"] = (
                            eef if isinstance(eef, list) and len(eef) == 3 else None
                        )
                    elif (
                        tr["hold_start_xyz"] is not None
                        and isinstance(eef, list)
                        and len(eef) == 3
                    ):
                        dz = float(eef[2]) - float(tr["hold_start_xyz"][2])
                        dxy = (
                            (float(eef[0]) - float(tr["hold_start_xyz"][0])) ** 2
                            + (float(eef[1]) - float(tr["hold_start_xyz"][1])) ** 2
                        ) ** 0.5
                        if (dz > 0.04 or dxy > 0.06) and not tr[
                            "had_transport_in_hold"
                        ]:
                            tr["had_transport_in_hold"] = True
                            successful_transports += 1
                else:
                    arm_matches_release = (act_arm is None) or (str(act_arm) == arm_key)
                    if (
                        tr["holding"]
                        and arm_matches_release
                        and _is_open_cmd(gcmd)
                        and tr["had_transport_in_hold"]
                    ):
                        releases_after_transport += 1
                    tr["holding"] = False
                    tr["had_transport_in_hold"] = False
                    tr["hold_start_xyz"] = None
            if any_bilat:
                bilateral_grasps += 1

            parts = [f"c{cell_idx}.{a_idx} {prim}"]
            if act_arm:
                parts.append(f"arm={act_arm}")
            if q:
                parts.append(f'q="{q}"')
            elif prim == "move_delta" and act.get("dxyz") is not None:
                parts.append(f"dxyz={act.get('dxyz')}")
            if gcmd is not None:
                parts.append(f"g={gcmd}")
            if stop:
                parts.append(f"->{stop}")
            primary_snap = arm_snaps[0]
            if isinstance(primary_snap[1], list) and len(primary_snap[1]) == 3:
                e = primary_snap[1]
                parts.append(f"eef=[{e[0]:.2f},{e[1]:.2f},{e[2]:.2f}]")
            if primary_snap[5]:
                parts.append(f"pad=({primary_snap[3]},{primary_snap[4]})")
            elif isinstance(primary_snap[6], list) and primary_snap[6]:
                mq = sum(float(x) for x in primary_snap[6]) / len(primary_snap[6])
                parts.append(f"q={mq:.3f}")
            lines.append(" ".join(parts))

    if len(lines) > max_lines:
        keep_head = max_lines // 2
        keep_tail = max_lines - keep_head
        lines = (
            lines[:keep_head]
            + [f"... ({len(lines) - max_lines} intermediate acts omitted) ..."]
            + lines[-keep_tail:]
        )

    ranked = sorted(
        query_order,
        key=lambda key: (-query_counts[key][0], query_order.index(key)),
    )
    top_queries = [str(query_counts[key][1]) for key in ranked[:3]]
    if releases_after_transport > 0:
        outcome = "moved_and_released_without_completion"
    elif bilateral_grasps > 0:
        outcome = "grasped_without_completed_placement"
    else:
        outcome = "no_movable_grasp_achieved"

    epoch_summary = {
        "epoch": int(epoch_index),
        "cells": [int(start_cell), int(end_cell)],
        "targets_tried": top_queries,
        "outcome": outcome,
    }
    stats = {
        "epoch": int(epoch_index),
        "cells": [int(start_cell), int(end_cell)],
        "total_acts": total_acts,
        "close_attempts": close_attempts,
        "bilateral_contact_acts": bilateral_grasps,
        "successful_transports": successful_transports,
        "moved_and_released": releases_after_transport,
        "base_moves": base_moves,
        "stalls_or_failures": stalls,
        "total_queries": sum(int(v[0]) for v in query_counts.values()),
        "repeated_query_count": sum(
            max(0, int(v[0]) - 1) for v in query_counts.values()
        ),
        "max_query_repeats": max((int(v[0]) for v in query_counts.values()), default=0),
        "outcome": outcome,
        "top_queries": top_queries,
    }
    digest_text = (
        f"OBJECTIVE PHYSICAL LEDGER (Epoch {epoch_index}, cells {start_cell}-{end_cell}, "
        f"task_success=False):\n"
        f"- outcome: {outcome}\n"
        f"- total_acts={total_acts}, close_attempts={close_attempts}, "
        f"bilateral_contact_acts={bilateral_grasps}, "
        f"successful_transports={successful_transports}, "
        f"moved_and_released={releases_after_transport}, "
        f"base_moves={base_moves}, stalls_or_failures={stalls}\n"
        f"- targets_tried: {top_queries}\n"
        "Action trace:\n" + "\n".join(lines)
    )
    return epoch_summary, stats, digest_text


def prior_attempts_guidance(summaries: Sequence[Mapping[str, Any]]) -> str:
    """Select domain-agnostic recovery directive from measured prior outcomes."""
    outcomes = {item.get("outcome") for item in summaries}
    if "moved_and_released_without_completion" in outcomes:
        return (
            "Prior attempts already moved/placed objects matching targets_tried above, "
            "yet task_success is STILL false. Do NOT repeat the exact same object and "
            "placement: re-read the instruction carefully—either try a DIFFERENT "
            "candidate object in the scene (move any wrong item aside if blocking) "
            "or verify exact target container/zone alignment and placement height."
        )
    if "grasped_without_completed_placement" in outcomes:
        return (
            "Prior attempts grasped a target but could not complete transport/placement, "
            "and task_success is still false. Do NOT repeat the exact same failing motion: "
            "re-inspect the scene freshly, clear obstacles before moving horizontally, "
            "and adjust grasp point, height, or orientation."
        )
    return (
        "Prior attempts achieved no movable grasp on targets_tried above and "
        "task_success is still false. Do NOT repeat the exact same ungraspable or "
        "fixed target: re-inspect the entire scene carefully—if the object is fixed "
        "or attached, look for an associated interactive control (such as a nearby "
        "button, switch, or lever) to press/activate, or try a different graspable "
        "object/part."
    )


def _resize_png_for_summary(png_bytes: bytes | None, max_side: int = 512) -> bytes | None:
    if not png_bytes:
        return None
    try:
        img = Image.open(io.BytesIO(png_bytes))
        if max(img.size) > max_side:
            img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        out = io.BytesIO()
        img.save(out, format="PNG", compress_level=1)
        return out.getvalue()
    except Exception:
        return png_bytes


def select_overview_png(turn_images: Sequence[Any]) -> tuple[bytes | None, str | None]:
    """Select the primary overview camera PNG from the current turn's ``TurnImage`` list."""
    if not turn_images:
        return None, None
    chosen = None
    for img in turn_images:
        meta = getattr(img, "meta", None) or {}
        cam = str(meta.get("camera") or getattr(img, "label", "") or "").lower()
        if "wrist" in cam or "eye_in_hand" in cam or "target" in cam:
            continue
        if any(
            k in cam
            for k in ("agentview", "front", "head", "main", "overview", "canvas", "scene")
        ):
            chosen = img
            break
    if chosen is None:
        for img in turn_images:
            meta = getattr(img, "meta", None) or {}
            cam = str(meta.get("camera") or getattr(img, "label", "") or "").lower()
            if "wrist" not in cam and "eye_in_hand" not in cam and "target" not in cam:
                chosen = img
                break
    if chosen is None:
        chosen = turn_images[0]
    meta = getattr(chosen, "meta", None) or {}
    return getattr(chosen, "png_bytes", None), str(meta.get("camera") or "overview")


def build_visual_diff_messages(
    *,
    task: str,
    benchmark: str,
    epoch_digest: str,
    prior_epochs: Sequence[Mapping[str, Any]] | None = None,
    previous_visual_summary: str | None = None,
    before_png_bytes: bytes | None = None,
    after_png_bytes: bytes | None = None,
    image_camera: str = "overview",
) -> list[dict[str, Any]]:
    """Build multimodal Before-vs-After chat messages for factual visual-diff compaction."""
    sys_prompt = VISUAL_DIFF_SYSTEM_PROMPT
    bench_hint = BENCH_COMPACTION_HINTS.get(str(benchmark or "").lower())
    if bench_hint:
        sys_prompt = sys_prompt + "\n" + bench_hint

    user_parts = [f"Task instruction: {task}"]
    if prior_epochs:
        user_parts.append(
            "Cumulative prior epochs: "
            + json.dumps(list(prior_epochs), ensure_ascii=False)
        )
    if previous_visual_summary:
        user_parts.append(
            f"Previous visual-diff note (preserve excluded items):\n{previous_visual_summary}"
        )
    user_parts.append(epoch_digest)
    user_parts.append(
        "Now output ONLY the 3 factual plain-text lines "
        "(BEFORE_VS_AFTER:, EXCLUDED_CANDIDATES:, UNTRIED_IN_SCENE:), <= 85 words, "
        "no code, no action plan."
    )
    content: list[dict[str, Any]] = [{"type": "text", "text": "\n\n".join(user_parts)}]

    before_resized = _resize_png_for_summary(before_png_bytes)
    after_resized = _resize_png_for_summary(after_png_bytes)
    if before_resized and after_resized:
        content.append(
            {"type": "text", "text": f"Image 1 — BEFORE (start of epoch, {image_camera}):"}
        )
        content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": "data:image/png;base64,"
                    + base64.b64encode(before_resized).decode()
                },
            }
        )
        content.append(
            {
                "type": "text",
                "text": f"Image 2 — AFTER (current live scene, {image_camera}):",
            }
        )
        content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": "data:image/png;base64,"
                    + base64.b64encode(after_resized).decode()
                },
            }
        )
    elif after_resized:
        content.append(
            {"type": "text", "text": f"Current live scene ({image_camera}):"}
        )
        content.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": "data:image/png;base64,"
                    + base64.b64encode(after_resized).decode()
                },
            }
        )

    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": content},
    ]


def sanitize_visual_diff_text(text: Any) -> str | None:
    """Accept only compact, strictly factual 3-line visual summaries without plans/code."""
    if not isinstance(text, str):
        return None
    cleaned = text.strip()
    if not cleaned:
        return None
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>", 1)[1].strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 2 and lines[-1].strip().startswith("```"):
            cleaned = "\n".join(lines[1:-1]).strip()
    lower = cleaned.lower()
    if (
        "<tool_call>" in lower
        or "move_pose(" in lower
        or "set_gripper(" in lower
        or "move_delta(" in lower
        or "import " in lower
        or cleaned.startswith("def ")
    ):
        return None
    kept_lines = []
    for raw_line in cleaned.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        upper = line.upper()
        if upper.startswith(("NEW_HYPOTHESIS:", "NEXT_ACTION:", "PLAN:", "STRATEGY:")):
            continue
        kept_lines.append(line)
    cleaned = "\n".join(kept_lines).strip()
    if len(cleaned) > 700:
        cleaned = cleaned[:700].rsplit(" ", 1)[0].rstrip() + "..."
    return cleaned if len(cleaned) >= 20 else None


def request_visual_diff_compaction(
    *,
    base_url: str | None,
    api_key: str | None,
    model: str | None,
    task: str,
    benchmark: str,
    epoch_digest: str,
    prior_epochs: Sequence[Mapping[str, Any]] | None = None,
    previous_visual_summary: str | None = None,
    before_png_bytes: bytes | None = None,
    after_png_bytes: bytes | None = None,
    image_camera: str = "overview",
    chat_template_kwargs: Mapping[str, Any] | None = None,
    epoch_index: int = 0,
    timeout_s: float = 90.0,
    max_attempts: int = 2,
) -> tuple[str | None, str | None]:
    """Ask the VLM for a strictly factual Before-vs-After visual diff; returns (text, error)."""
    if not base_url or not model:
        return None, "missing_endpoint"
    messages = build_visual_diff_messages(
        task=task,
        benchmark=benchmark,
        epoch_digest=epoch_digest,
        prior_epochs=prior_epochs,
        previous_visual_summary=previous_visual_summary,
        before_png_bytes=before_png_bytes,
        after_png_bytes=after_png_bytes,
        image_camera=image_camera,
    )
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": 160,
        "temperature": 0.2,
        "top_p": 0.85,
        "presence_penalty": 0.2,
        "seed": int(epoch_index) + 2000,
    }
    if "qwen" in str(model).lower():
        body["chat_template_kwargs"] = (
            dict(chat_template_kwargs)
            if chat_template_kwargs is not None
            else {"enable_thinking": False}
        )
    attempts = max(1, int(max_attempts))
    raw = None
    last_err: str | None = None
    encoded = json.dumps(body, ensure_ascii=False).encode()
    headers = {
        "Authorization": "Bearer " + str(api_key or "EMPTY"),
        "Content-Type": "application/json",
    }
    for _attempt in range(attempts):
        try:
            req = Request(
                base_url.rstrip("/") + "/chat/completions",
                data=encoded,
                headers=headers,
            )
            with urlopen(req, timeout=timeout_s) as resp:
                payload = json.load(resp)
            choices = payload.get("choices") or []
            raw = (choices[0].get("message") or {}).get("content") if choices else None
            last_err = None
            break
        except (HTTPError, OSError, ValueError, KeyError, TypeError) as exc:
            last_err = str(exc)
    if last_err is not None:
        return None, last_err

    summary = sanitize_visual_diff_text(raw)
    if not summary:
        return None, "sanitized_empty"
    return summary, None


def resolve_working_memory_mode(
    *,
    explicit_mode: str | None = None,
    default_mode: str = "off",
) -> str:
    raw = explicit_mode
    if raw is None:
        raw = os.environ.get("RPENT_WORKING_MEMORY_MODE")
    if raw is None:
        raw = default_mode
    mode = str(raw).strip().lower()
    if mode not in VALID_MODES:
        raise ValueError(
            f"Unknown working_memory_mode {mode!r}; expected one of {sorted(VALID_MODES)}"
        )
    return mode


def resolve_working_memory_thresholds(
    *,
    benchmark: str = "",
    soft_cells: int | None = None,
    hard_cells: int | None = None,
    soft_chars: int | None = None,
    hard_chars: int | None = None,
) -> tuple[int, int, int, int]:
    default_soft, default_hard = BENCH_DEFAULT_THRESHOLDS.get(
        str(benchmark or "").lower(), (DEFAULT_SOFT_CELLS, DEFAULT_HARD_CELLS)
    )
    env_soft = os.environ.get("RPENT_WORKING_MEMORY_SOFT_CELLS")
    env_hard = os.environ.get("RPENT_WORKING_MEMORY_HARD_CELLS")
    resolved_soft = int(
        soft_cells
        if soft_cells is not None
        else (env_soft if env_soft is not None else default_soft)
    )
    resolved_hard = int(
        hard_cells
        if hard_cells is not None
        else (env_hard if env_hard is not None else default_hard)
    )
    if resolved_soft > 0 and resolved_hard < resolved_soft:
        resolved_hard = resolved_soft
    env_soft_chars = os.environ.get("RPENT_WORKING_MEMORY_SOFT_CHARS")
    env_hard_chars = os.environ.get("RPENT_WORKING_MEMORY_HARD_CHARS")
    resolved_soft_chars = int(
        soft_chars
        if soft_chars is not None
        else (env_soft_chars if env_soft_chars is not None else DEFAULT_SOFT_TEXT_CHARS)
    )
    resolved_hard_chars = int(
        hard_chars
        if hard_chars is not None
        else (env_hard_chars if env_hard_chars is not None else DEFAULT_HARD_TEXT_CHARS)
    )
    return resolved_soft, resolved_hard, resolved_soft_chars, resolved_hard_chars


class WorkingMemoryManager:
    """Stateful cross-benchmark hybrid working-memory controller for ``StatelessCodeLoop``."""

    def __init__(
        self,
        *,
        benchmark: str = "",
        task: str = "",
        mode: str | None = None,
        default_mode: str = "off",
        soft_cells: int | None = None,
        hard_cells: int | None = None,
        soft_chars: int | None = None,
        hard_chars: int | None = None,
        output_dir: Path | None = None,
    ) -> None:
        self.benchmark = str(benchmark or "").lower()
        self.task = str(task or "")
        self.mode = resolve_working_memory_mode(
            explicit_mode=mode,
            default_mode=default_mode,
        )
        (
            self.soft_cells,
            self.hard_cells,
            self.soft_chars,
            self.hard_chars,
        ) = resolve_working_memory_thresholds(
            benchmark=self.benchmark,
            soft_cells=soft_cells,
            hard_cells=hard_cells,
            soft_chars=soft_chars,
            hard_chars=hard_chars,
        )
        self.output_dir = Path(output_dir) if output_dir is not None else None
        self.anchor = 0
        self.epoch = 0
        self.prior_epoch_summaries: list[dict[str, Any]] = []
        self.visual_diff_summary: str | None = None
        self._epoch_start_png: bytes | None = None
        self._epoch_start_cam: str | None = None

    @property
    def enabled(self) -> bool:
        return self.mode != "off" and self.soft_cells > 0

    def maybe_capture_epoch_start(self, turn_images: Sequence[Any]) -> None:
        if not self.enabled or self._epoch_start_png is not None:
            return
        png, cam = select_overview_png(turn_images)
        if png:
            self._epoch_start_png = png
            self._epoch_start_cam = cam

    def prior_attempts_payload(self) -> dict[str, Any] | None:
        if not self.prior_epoch_summaries:
            return None
        payload: dict[str, Any] = {
            "epochs": list(self.prior_epoch_summaries),
            "guidance": prior_attempts_guidance(self.prior_epoch_summaries),
        }
        if self.visual_diff_summary:
            payload["visual_diff_summary"] = self.visual_diff_summary
        return payload

    def maybe_compact(
        self,
        *,
        cell_records: Sequence[Mapping[str, Any]],
        obs_state: Mapping[str, Any],
        turn_images: Sequence[Any],
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        chat_template_kwargs: Mapping[str, Any] | None = None,
    ) -> bool:
        """Compact the active window when soft/hard triggers fire; returns True if compacted."""
        if not self.enabled:
            return False
        self.maybe_capture_epoch_start(turn_images)
        if not self.task and isinstance(obs_state.get("task"), str):
            self.task = str(obs_state["task"])
        window = cell_records[self.anchor :]
        since = len(window)
        if since <= 0:
            return False
        min_cells_for_char = max(4, self.soft_cells // 2)
        window_chars = (
            estimate_window_chars(window) if since >= min_cells_for_char else 0
        )
        soft_hit = (self.soft_cells > 0 and since >= self.soft_cells) or (
            since >= min_cells_for_char
            and self.soft_chars > 0
            and window_chars >= self.soft_chars
        )
        hard_hit = (self.hard_cells > 0 and since >= self.hard_cells) or (
            since >= min_cells_for_char
            and self.hard_chars > 0
            and window_chars >= self.hard_chars
        )
        if not (hard_hit or (soft_hit and not robot_appears_holding(obs_state))):
            return False

        start_cell = self.anchor
        end_cell = len(cell_records)
        epoch_summary, stats, digest_text = summarize_epoch_facts(
            window,
            epoch_index=self.epoch,
            start_cell=start_cell,
            end_cell=end_cell,
        )
        self.prior_epoch_summaries.append(epoch_summary)
        if len(self.prior_epoch_summaries) > MAX_PRIOR_EPOCH_SUMMARIES:
            self.prior_epoch_summaries = self.prior_epoch_summaries[
                -MAX_PRIOR_EPOCH_SUMMARIES :
            ]

        before_png = self._epoch_start_png
        after_png, after_cam = select_overview_png(turn_images)
        visual_summary = None
        visual_error = None
        if self.mode == "v19_hybrid":
            visual_summary, visual_error = request_visual_diff_compaction(
                base_url=base_url,
                api_key=api_key,
                model=model,
                task=self.task,
                benchmark=self.benchmark,
                epoch_digest=digest_text,
                prior_epochs=list(self.prior_epoch_summaries),
                previous_visual_summary=self.visual_diff_summary,
                before_png_bytes=before_png,
                after_png_bytes=after_png,
                image_camera=after_cam or self._epoch_start_cam or "overview",
                chat_template_kwargs=chat_template_kwargs,
                epoch_index=self.epoch,
            )
            if visual_summary:
                self.visual_diff_summary = visual_summary

        if after_png:
            self._epoch_start_png = after_png
            self._epoch_start_cam = after_cam

        self.anchor = end_cell
        self.epoch += 1

        if self.output_dir is not None:
            try:
                comp_dir = self.output_dir / "compactions"
                comp_dir.mkdir(parents=True, exist_ok=True)
                audit = {
                    "mode": self.mode,
                    "benchmark": self.benchmark,
                    "epoch": self.epoch,
                    "compacted_cells": [int(start_cell), int(end_cell)],
                    "epoch_summary": epoch_summary,
                    "stats": stats,
                    "visual_diff_summary": visual_summary,
                    "retained_visual_diff_summary": self.visual_diff_summary,
                    "visual_error": visual_error,
                    "had_before_image": before_png is not None,
                    "had_after_image": after_png is not None,
                }
                (comp_dir / f"epoch_{self.epoch:02d}.json").write_text(
                    json.dumps(audit, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            except Exception:
                pass
        return True
