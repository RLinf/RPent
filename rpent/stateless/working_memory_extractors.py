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

"""Built-in state and epoch fact extractors for stateless working memory.

All holding checks return a tri-state ``bool | None``:
- ``True``: sensor telemetry confirms an object is held.
- ``False``: sensor telemetry confirms the gripper is open or empty.
- ``None``: holding state is unknown or the robot does not expose grasp telemetry
  (for example non-grasping robots with ``gripper_available=False`` or robots
  whose state schema is supplied via a custom ``WorkingMemoryProfile`` hook).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal

_UNILATERAL_HOLD_FORCE_N = 1.0
_PARALLEL_JAW_CLOSED_TARGET_M = 0.015
_PARALLEL_JAW_NATIVE_CLOSED_TARGET = 0.5
_PARALLEL_JAW_MIN_HELD_OPENING_M = 0.003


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
    contacts: Any, *, min_force_n: float = _UNILATERAL_HOLD_FORCE_N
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


def _arm_has_positive_grasp_telemetry(arm_state: Any) -> bool:
    """Return True when arm telemetry can positively confirm a held object."""
    if not isinstance(arm_state, Mapping):
        return False
    if arm_state.get("gripper_available") is False:
        return False
    if isinstance(arm_state.get("gripper_holding"), bool):
        return True
    c_info = arm_state.get("contact")
    if isinstance(c_info, Mapping):
        contacts = c_info.get("contacts")
        if (
            c_info.get("available") is True
            or _pair_has_bilateral_contact(contacts)
            or _pair_has_strong_unilateral_contact(contacts)
        ):
            return True
    qpos = arm_state.get("gripper_qpos_m")
    if isinstance(qpos, list) and qpos:
        try:
            _ = [float(x) for x in qpos]
        except (TypeError, ValueError):
            return False
        target = arm_state.get("gripper_target_m")
        if isinstance(target, list) and target:
            try:
                float(target[0])
                return True
            except (TypeError, ValueError):
                pass
        native_target = arm_state.get("native_gripper_target")
        if not isinstance(native_target, bool) and isinstance(
            native_target, (int, float)
        ):
            return True
    return False


def _arm_holding_state(arm_state: Any) -> bool | None:
    """Return tri-state holding status for one arm (``True``/``False``/``None``)."""
    if not isinstance(arm_state, Mapping):
        return None
    if arm_state.get("gripper_available") is False:
        return None
    explicit_hold = arm_state.get("gripper_holding")
    if isinstance(explicit_hold, bool):
        return explicit_hold

    c_info = arm_state.get("contact")
    if isinstance(c_info, Mapping):
        contacts = c_info.get("contacts")
        if _pair_has_bilateral_contact(contacts):
            return True
        if _pair_has_strong_unilateral_contact(contacts):
            return True
        if c_info.get("available") is True:
            return False

    qpos = arm_state.get("gripper_qpos_m")
    if isinstance(qpos, list) and qpos:
        try:
            mean_opening = sum(abs(float(x)) for x in qpos) / len(qpos)
        except (TypeError, ValueError):
            mean_opening = None
        if mean_opening is not None:
            target = arm_state.get("gripper_target_m")
            if isinstance(target, list) and target:
                try:
                    closed_cmd = float(target[0]) < _PARALLEL_JAW_CLOSED_TARGET_M
                except (TypeError, ValueError):
                    closed_cmd = None
                if closed_cmd is not None:
                    return bool(
                        closed_cmd and mean_opening > _PARALLEL_JAW_MIN_HELD_OPENING_M
                    )
            native_target = arm_state.get("native_gripper_target")
            if not isinstance(native_target, bool) and isinstance(
                native_target, (int, float)
            ):
                closed_cmd = float(native_target) < _PARALLEL_JAW_NATIVE_CLOSED_TARGET
                return bool(
                    closed_cmd and mean_opening > _PARALLEL_JAW_MIN_HELD_OPENING_M
                )

    gripper_open = arm_state.get("gripper_open")
    if gripper_open is True:
        return False
    # gripper_open=False without contact/width telemetry cannot distinguish
    # holding an object from closing on empty air.
    return None


def detect_manipulation_holding(state: Mapping[str, Any] | None) -> bool | None:
    """Detect tri-state object holding across single-arm and bimanual robot states.

    Returns ``True`` if any arm reports a confirmed hold, ``False`` if grasp
    telemetry is present and no arm is holding, or ``None`` when holding cannot
    be determined (including non-grasping robots with ``gripper_available=False``).
    """
    if not isinstance(state, Mapping):
        return None
    root = state.get("state") if isinstance(state.get("state"), Mapping) else state
    robot = root.get("robot") if isinstance(root, Mapping) else None
    if not isinstance(robot, Mapping):
        return None
    if robot.get("gripper_available") is False:
        return None

    arm_states: list[bool | None] = []
    arms = robot.get("arms")
    if isinstance(arms, Mapping) and arms:
        for arm_state in arms.values():
            arm_states.append(_arm_holding_state(arm_state))
    else:
        arm_states.append(_arm_holding_state(robot))

    if any(st is True for st in arm_states):
        return True
    if any(st is False for st in arm_states):
        return False
    return None


def classify_gripper_command(act: Mapping[str, Any]) -> Literal["close", "open"] | None:
    """Classify a tool call's gripper intent across continuous and boolean APIs.

    Supports signed ``gripper`` values across ``[-1.0, 1.0]`` (positive closes,
    negative opens, ``0`` / ``"hold"`` holds), string literals (``"close"`` /
    ``"open"``), and boolean/mode gripper arguments (``mode="open"|"close"``,
    ``open=True|False``).
    """
    gcmd = act.get("gripper")
    if isinstance(gcmd, str):
        low = gcmd.strip().lower()
        if low in ("close", "closed"):
            return "close"
        if low in ("open", "opened"):
            return "open"
        return None
    if not isinstance(gcmd, bool) and isinstance(gcmd, (int, float)):
        val = float(gcmd)
        if val > 0.0:
            return "close"
        if val < 0.0:
            return "open"
        return None

    mode = act.get("mode")
    if isinstance(mode, str):
        low = mode.strip().lower()
        if low in ("close", "closed"):
            return "close"
        if low in ("open", "opened"):
            return "open"

    open_flag = act.get("open")
    if isinstance(open_flag, bool):
        return "open" if open_flag else "close"
    return None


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


def _extract_arm_snapshots(
    rob: Mapping[str, Any], act: Mapping[str, Any]
) -> list[tuple[str, Any, bool | None, int, int, bool, Any, bool]]:
    if not rob:
        return []
    if rob.get("gripper_available") is False:
        return [
            (
                str(act.get("arm") or rob.get("selected_arm") or "main"),
                rob.get("eef_position_world_m"),
                None,
                0,
                0,
                False,
                None,
                False,
            )
        ]
    arms = rob.get("arms")
    if isinstance(arms, Mapping) and arms:
        out = []
        for arm_name, av in sorted(arms.items()):
            if not isinstance(av, Mapping):
                continue
            c_info = av.get("contact")
            contacts = (
                c_info.get("contacts") if isinstance(c_info, Mapping) else None
            )
            lc = len(contacts.get("left") or ()) if isinstance(contacts, Mapping) else 0
            rc = (
                len(contacts.get("right") or ()) if isinstance(contacts, Mapping) else 0
            )
            c_avail = bool(isinstance(c_info, Mapping) and c_info.get("available"))
            holding = _arm_holding_state(av)
            can_confirm = _arm_has_positive_grasp_telemetry(av)
            out.append(
                (
                    str(arm_name),
                    av.get("eef_position_world_m"),
                    holding,
                    lc,
                    rc,
                    c_avail,
                    av.get("gripper_qpos_m"),
                    can_confirm,
                )
            )
        if out:
            return out

    c_info = rob.get("contact")
    contacts = c_info.get("contacts") if isinstance(c_info, Mapping) else None
    lc = len(contacts.get("left") or ()) if isinstance(contacts, Mapping) else 0
    rc = len(contacts.get("right") or ()) if isinstance(contacts, Mapping) else 0
    c_avail = bool(isinstance(c_info, Mapping) and c_info.get("available"))
    holding = _arm_holding_state(rob)
    can_confirm = _arm_has_positive_grasp_telemetry(rob)
    arm_key = str(act.get("arm") or rob.get("selected_arm") or "main")
    return [
        (
            arm_key,
            rob.get("eef_position_world_m"),
            holding,
            lc,
            rc,
            c_avail,
            rob.get("gripper_qpos_m"),
            can_confirm,
        )
    ]


def summarize_epoch_facts(
    records_slice: Sequence[Mapping[str, Any]],
    *,
    epoch_index: int,
    start_cell: int,
    end_cell: int,
    max_lines: int = 24,
    use_manipulation_extractor: bool = True,
) -> tuple[dict[str, Any], dict[str, Any], str]:
    """Extract deterministic epoch summary, objective stats, and compact action trace.

    Emits neutral non-grasp outcomes whenever ``use_manipulation_extractor`` is
    ``False``, the robot declares ``gripper_available=False``, or grasp telemetry
    is unavailable across the epoch.
    """
    query_counts: dict[str, list[Any]] = {}
    query_order: list[str] = []
    lines: list[str] = []
    total_acts = 0
    close_attempts = 0
    open_attempts = 0
    grasp_contact_acts = 0
    successful_transports = 0
    releases_after_transport = 0
    stalls = 0
    exceptions_count = 0
    observer_alert_count = 0
    grasp_telemetry_available = False
    non_grasping_declared = False
    arm_trackers: dict[str, dict[str, Any]] = {}

    first_cell: int | None = None
    last_cell: int | None = None
    for rel_c, row in enumerate(records_slice):
        raw_cell = row.get("cell")
        cell_idx = (
            int(raw_cell)
            if isinstance(raw_cell, int) and not isinstance(raw_cell, bool)
            else start_cell + rel_c + 1
        )
        if first_cell is None:
            first_cell = cell_idx
        last_cell = cell_idx
        if isinstance(row.get("exception"), Mapping) and row["exception"].get("type"):
            exceptions_count += 1
        alerts = row.get("observer_alerts")
        if isinstance(alerts, Sequence) and not isinstance(alerts, (str, bytes)):
            observer_alert_count += len(alerts)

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
            if isinstance(raw_env, Mapping) and isinstance(
                raw_env.get("result"), Mapping
            ):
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
            if rob.get("gripper_available") is False:
                non_grasping_declared = True

            prim = str(act.get("primitive") or "act")
            act_arm = act.get("arm")
            q = _extract_query(act, res)
            if q:
                qk = q.lower()
                if qk not in query_counts:
                    query_counts[qk] = [0, q]
                    query_order.append(qk)
                query_counts[qk][0] += 1

            ex = (
                res.get("execution")
                if isinstance(res.get("execution"), Mapping)
                else {}
            )
            stop = (
                (ex.get("stop_reason") if isinstance(ex, Mapping) else None)
                or res.get("status")
                or ""
            )
            if stop == "stalled" or res.get("status") == "execution_failed":
                stalls += 1

            grip_intent = (
                classify_gripper_command(act) if use_manipulation_extractor else None
            )
            if grip_intent == "close":
                close_attempts += 1
            elif grip_intent == "open":
                open_attempts += 1

            arm_snaps = _extract_arm_snapshots(rob, act)
            any_holding = False
            if use_manipulation_extractor and not non_grasping_declared:
                for (
                    arm_key,
                    eef,
                    holding,
                    _lc,
                    _rc,
                    _c_avail,
                    _qpos,
                    can_confirm_grasp,
                ) in arm_snaps:
                    if can_confirm_grasp:
                        grasp_telemetry_available = True
                    if holding is None:
                        continue
                    tr = arm_trackers.setdefault(
                        arm_key,
                        {
                            "holding": False,
                            "hold_start_xyz": None,
                            "had_transport_in_hold": False,
                        },
                    )
                    if holding is True:
                        any_holding = True
                        if not tr["holding"]:
                            tr["holding"] = True
                            tr["had_transport_in_hold"] = False
                            tr["hold_start_xyz"] = (
                                eef
                                if isinstance(eef, list) and len(eef) == 3
                                else None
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
                        arm_matches_release = (act_arm is None) or (
                            str(act_arm) == arm_key
                        )
                        if (
                            tr["holding"]
                            and arm_matches_release
                            and grip_intent == "open"
                            and tr["had_transport_in_hold"]
                        ):
                            releases_after_transport += 1
                        tr["holding"] = False
                        tr["had_transport_in_hold"] = False
                        tr["hold_start_xyz"] = None
            if any_holding:
                grasp_contact_acts += 1

            parts = [f"c{cell_idx}.{a_idx} {prim}"]
            if act_arm:
                parts.append(f"arm={act_arm}")
            if q:
                parts.append(f'q="{q}"')
            elif act.get("dxyz") is not None:
                parts.append(f"dxyz={act.get('dxyz')}")
            if grip_intent is not None:
                parts.append(f"g={grip_intent}")
            elif act.get("gripper") is not None:
                parts.append(f"g={act.get('gripper')}")
            if stop:
                parts.append(f"->{stop}")
            if arm_snaps:
                primary_snap = (
                    next((s for s in arm_snaps if s[0] == str(act_arm)), arm_snaps[0])
                    if act_arm
                    else arm_snaps[0]
                )
                if isinstance(primary_snap[1], list) and len(primary_snap[1]) == 3:
                    e = primary_snap[1]
                    parts.append(f"eef=[{e[0]:.2f},{e[1]:.2f},{e[2]:.2f}]")
                if primary_snap[5]:
                    parts.append(f"pad=({primary_snap[3]},{primary_snap[4]})")
                elif isinstance(primary_snap[6], list) and primary_snap[6]:
                    mq = sum(abs(float(x)) for x in primary_snap[6]) / len(
                        primary_snap[6]
                    )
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

    if (
        not use_manipulation_extractor
        or non_grasping_declared
        or not grasp_telemetry_available
    ):
        outcome = (
            "actions_attempted_without_completion"
            if total_acts > 0
            else "no_actions_recorded"
        )
    elif releases_after_transport > 0:
        outcome = "moved_and_released_without_completion"
    elif grasp_contact_acts > 0:
        outcome = "grasped_without_completed_placement"
    else:
        outcome = "no_movable_grasp_achieved"

    range_start = int(first_cell) if first_cell is not None else int(start_cell) + 1
    range_end = int(last_cell) if last_cell is not None else int(end_cell)

    summary_stats: dict[str, int] = {
        "acts": total_acts,
        "stalls_or_failures": stalls,
    }
    if exceptions_count:
        summary_stats["exceptions"] = exceptions_count
    if observer_alert_count:
        summary_stats["observer_alerts"] = observer_alert_count
    if use_manipulation_extractor and not non_grasping_declared:
        if close_attempts or open_attempts:
            summary_stats["close_attempts"] = close_attempts
        if grasp_telemetry_available:
            summary_stats["grasp_acts"] = grasp_contact_acts
            summary_stats["transports"] = successful_transports
            summary_stats["releases"] = releases_after_transport

    epoch_summary = {
        "epoch": int(epoch_index),
        "cells": [range_start, range_end],
        "targets_tried": top_queries,
        "outcome": outcome,
        "stats": summary_stats,
    }
    stats = {
        "epoch": int(epoch_index),
        "cells": [range_start, range_end],
        "total_acts": total_acts,
        "close_attempts": close_attempts,
        "open_attempts": open_attempts,
        "grasp_telemetry_available": grasp_telemetry_available,
        "grasp_contact_acts": grasp_contact_acts,
        "successful_transports": successful_transports,
        "moved_and_released": releases_after_transport,
        "stalls_or_failures": stalls,
        "exceptions": exceptions_count,
        "observer_alerts": observer_alert_count,
        "total_queries": sum(int(v[0]) for v in query_counts.values()),
        "repeated_query_count": sum(
            max(0, int(v[0]) - 1) for v in query_counts.values()
        ),
        "max_query_repeats": max((int(v[0]) for v in query_counts.values()), default=0),
        "outcome": outcome,
        "top_queries": top_queries,
    }
    digest_text = (
        f"OBJECTIVE PHYSICAL LEDGER (Epoch {epoch_index}, cells {range_start}-{range_end}, "
        f"episode incomplete):\n"
        f"- outcome: {outcome}\n"
        f"- stats: {summary_stats}\n"
        f"- targets_tried: {top_queries}\n"
        "Action trace:\n" + "\n".join(lines)
    )
    return epoch_summary, stats, digest_text


def prior_attempts_guidance(summaries: Sequence[Mapping[str, Any]]) -> str:
    """Select recovery directive strictly from measured epoch outcomes."""
    outcomes = {item.get("outcome") for item in summaries}
    if "moved_and_released_without_completion" in outcomes:
        return (
            "Prior attempts already moved/placed objects matching targets_tried above, "
            "yet no completion signal has been received. Do NOT repeat the exact same "
            "object and placement: re-read the instruction carefully—either try a "
            "DIFFERENT candidate object in the scene (move any wrong item aside if "
            "blocking) or verify exact target container/zone alignment and placement height."
        )
    if "grasped_without_completed_placement" in outcomes:
        return (
            "Prior attempts grasped a target but could not complete transport/placement, "
            "and no completion signal has been received. Do NOT repeat the exact same "
            "failing motion: re-inspect the scene freshly, clear obstacles before moving "
            "horizontally, and adjust grasp point, height, or orientation."
        )
    if "no_movable_grasp_achieved" in outcomes:
        return (
            "Prior attempts achieved no movable grasp on targets_tried above and no "
            "completion signal has been received. Do NOT repeat the exact same ungraspable "
            "or fixed target: re-inspect the entire scene carefully and try a different "
            "graspable object, part, or nearby interactive control."
        )
    return (
        "Prior attempts executed actions without reaching a completion signal. "
        "Do NOT repeat the exact same failing sequence: re-read the instruction "
        "and current state, inspect current camera images freshly, and try a "
        "different approach, target, or adjustment."
    )
