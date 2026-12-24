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

"""Optimal DP move compiler for R2 dual-arm top + side Rubik's cube solving.

Searches over all ``24 (orientations) x 2 (holders) x 2 (free-arm parks) = 96``
discrete manipulation states to minimize handoffs by exploiting:
  * **Zero-handoff multi-face twists**: while one hand holds the cube, the free
    hand can twist both the world-top face (``+z``) and the outer side face
    (``-y`` when left holds; ``+y`` when right holds).
  * **Single-handoff reorients & holder switches**: cube rotations and holder
    swaps transfer the hold directly to the receiving hand in 1 handoff instead
    of handing back.
  * **Disjoint opposite-layer commutation** (optional, enabled by default):
    adjacent moves on parallel opposite faces (``U/D``, ``L/R``, ``F/B``)
    commute in the Rubik's cube group and are ordered to minimize handoffs.
"""

from __future__ import annotations

import datetime as dt
import heapq
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from robots.r2.cube_state import (
    SINGMASTER_FACE_NORMALS,
    parse_moves,
)
from rpent.utils.logging import get_logger

if TYPE_CHECKING:
    from robots.r2.cube import R2CubeReal

__all__ = ["CompiledOp", "MoveToArmCompiler"]

_OPPOSITE_FACE = {"U": "D", "D": "U", "L": "R", "R": "L", "F": "B", "B": "F"}


def _rot90_mat(axis: str, k: int) -> np.ndarray:
    """3x3 integer rotation matrix for ``k * 90 deg`` about ``axis``."""
    k = k % 4
    if k == 0:
        return np.eye(3, dtype=np.int64)
    if axis == "x":
        step = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.int64)
    elif axis == "y":
        step = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], dtype=np.int64)
    else:
        step = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.int64)
    mat = np.eye(3, dtype=np.int64)
    for _ in range(k):
        mat = step @ mat
    return mat


def _snap_to_int_rot(rot: np.ndarray) -> np.ndarray:
    """Snap an arbitrary 3x3 rotation matrix to the nearest signed permutation matrix."""
    out = np.zeros((3, 3), dtype=np.int64)
    used_rows: set[int] = set()
    for col in range(3):
        order = np.argsort(-np.abs(rot[:, col]))
        for r in order:
            r_int = int(r)
            if r_int not in used_rows:
                out[r_int, col] = 1 if rot[r_int, col] >= 0 else -1
                used_rows.add(r_int)
                break
    return out


def _mat_key(mat: np.ndarray) -> tuple[int, ...]:
    return tuple(int(v) for v in mat.reshape(-1))


def _enumerate_so3_int() -> tuple[list[np.ndarray], dict[tuple[int, ...], int]]:
    mats: list[np.ndarray] = []
    lookup: dict[tuple[int, ...], int] = {}
    queue = [np.eye(3, dtype=np.int64)]
    while queue:
        cur = queue.pop(0)
        k = _mat_key(cur)
        if k in lookup:
            continue
        lookup[k] = len(mats)
        mats.append(cur)
        for ax in ("x", "y", "z"):
            nxt = _rot90_mat(ax, 1) @ cur
            if _mat_key(nxt) not in lookup:
                queue.append(nxt)
    return mats, lookup


_SO3_MATS, _SO3_INDEX = _enumerate_so3_int()


@dataclass(frozen=True)
class CompiledOp:
    """One low-level dual-arm operation emitted by :class:`MoveToArmCompiler`."""

    kind: str  # "twist_top", "twist_side", "switch_holder", or "reorient_handoff"
    axis: str
    quarter_turns: int
    pinch_axis: str = "x"
    source_move: str = ""


StateKey = tuple[int, str, str]  # (rot_idx, holder, free_park)


def _build_transition_graph() -> dict[
    StateKey, list[tuple[float, StateKey, CompiledOp]]
]:
    graph: dict[StateKey, list[tuple[float, StateKey, CompiledOp]]] = {}
    for r_idx, r_mat in enumerate(_SO3_MATS):
        for holder in ("left", "right"):
            other = "right" if holder == "left" else "left"
            for park in ("top", "side"):
                s: StateKey = (r_idx, holder, park)
                edges: list[tuple[float, StateKey, CompiledOp]] = []
                # Pure holder switch (0-deg rotation, 1 handoff, ends at side park)
                sw_cost = 1.00 + (0.02 if park != "side" else 0.0)
                edges.append(
                    (
                        sw_cost,
                        (r_idx, other, "side"),
                        CompiledOp(kind="switch_holder", axis="", quarter_turns=0),
                    )
                )
                # 1-handoff 90-deg reorients (end at top park)
                candidates = (
                    (("y", 1), ("x", 1)) if holder == "left" else (("y", 1), ("x", -1))
                )
                for ax, qt in candidates:
                    r_next = _SO3_INDEX[_mat_key(_rot90_mat(ax, qt) @ r_mat)]
                    # Prefer y-axis reorients (elbow wide outboard: J1 ~ -1.07, |J2| ~ 0.63,
                    # completely clear of head_link and head_camera) over overhead x-axis
                    # reorients (J1 ~ -1.90, |J2| ~ 0.14). All 6 Singmaster faces are 100%
                    # reachable via y-reorients + switch_holder (<= 3 y-reorients = 3.15 < 5.0).
                    base_re_cost = 1.05 if ax == "y" else 100.0
                    re_cost = base_re_cost + (0.02 if park != "side" else 0.0)
                    edges.append(
                        (
                            re_cost,
                            (r_next, other, "top"),
                            CompiledOp(
                                kind="reorient_handoff", axis=ax, quarter_turns=qt
                            ),
                        )
                    )
                graph[s] = edges
    return graph


_TRANSITION_GRAPH = _build_transition_graph()


def _shortest_transitions(
    start: StateKey,
) -> tuple[dict[StateKey, float], dict[StateKey, list[CompiledOp]]]:
    dist: dict[StateKey, float] = {start: 0.0}
    paths: dict[StateKey, list[CompiledOp]] = {start: []}
    pq: list[tuple[float, StateKey]] = [(0.0, start)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist.get(u, float("inf")) + 1e-12:
            continue
        for w, v, op in _TRANSITION_GRAPH[u]:
            nd = d + w
            if nd + 1e-12 < dist.get(v, float("inf")):
                dist[v] = nd
                paths[v] = paths[u] + [op]
                heapq.heappush(pq, (nd, v))
    return dist, paths


_ALL_PAIRS: dict[
    StateKey, tuple[dict[StateKey, float], dict[StateKey, list[CompiledOp]]]
] = {s: _shortest_transitions(s) for s in _TRANSITION_GRAPH}


def _executable_twist_for_state(
    r_idx: int, holder: str, park: str, move_tok: str
) -> tuple[float, StateKey, CompiledOp] | None:
    """If ``move_tok`` is directly twistable in ``(r_idx, holder)``, return ``(cost, next_state, op)``."""
    face = move_tok[0]
    suffix = move_tok[1:]
    q_turns = {"": -1, "'": 1, "2": 2}[suffix]
    n_local = np.array(SINGMASTER_FACE_NORMALS[face], dtype=np.int64)
    w_dir = tuple(int(v) for v in (_SO3_MATS[r_idx] @ n_local))

    if w_dir == (0, 0, 1):
        swing_cost = 0.0 if park == "top" else 0.03
        return (
            swing_cost,
            (r_idx, holder, "top"),
            CompiledOp(
                kind="twist_top",
                axis="z",
                quarter_turns=q_turns,
                source_move=move_tok,
            ),
        )
    if holder == "left" and w_dir == (0, -1, 0):
        swing_cost = 0.0 if park == "side" else 0.03
        return (
            swing_cost,
            (r_idx, holder, "side"),
            CompiledOp(
                kind="twist_side",
                axis="y",
                quarter_turns=q_turns,
                source_move=move_tok,
            ),
        )
    if holder == "right" and w_dir == (0, 1, 0):
        swing_cost = 0.0 if park == "side" else 0.03
        return (
            swing_cost,
            (r_idx, holder, "side"),
            CompiledOp(
                kind="twist_side",
                axis="y",
                quarter_turns=q_turns,
                source_move=move_tok,
            ),
        )
    return None


def _group_commuting_stages(
    tokens: list[str], allow_commute: bool
) -> list[list[list[str]]]:
    """Partition tokens into stages; adjacent opposite-face pairs expose both orderings."""
    if not allow_commute:
        return [[[tok]] for tok in tokens]
    stages: list[list[list[str]]] = []
    i = 0
    while i < len(tokens):
        if i + 1 < len(tokens) and _OPPOSITE_FACE[tokens[i][0]] == tokens[i + 1][0]:
            a, b = tokens[i], tokens[i + 1]
            stages.append([[a, b], [b, a]])
            i += 2
        else:
            stages.append([[tokens[i]]])
            i += 1
    return stages


class MoveToArmCompiler:
    """Compile Singmaster moves into minimum-handoff R2 dual-arm operations."""

    def __init__(
        self,
        r_cube: np.ndarray | None = None,
        holder: str = "left",
        free_park: str = "top",
    ) -> None:
        self.r_cube = (
            np.eye(3, dtype=np.int64)
            if r_cube is None
            else _snap_to_int_rot(np.asarray(r_cube, dtype=np.float64))
        )
        self.holder = holder
        self.free_park = free_park
        self.last_execution_trace: list[dict[str, object]] = []
        self.last_move_timing_trace: list[dict[str, object]] = []

    def compile_moves(
        self,
        moves: str | list[str],
        allow_opposite_commute: bool = True,
        *,
        initial_holder: str | None = None,
        initial_free_park: str | None = None,
    ) -> list[CompiledOp]:
        """Find the globally minimum-handoff operation sequence via dynamic programming."""
        if initial_holder is not None:
            self.holder = initial_holder
        if initial_free_park is not None:
            self.free_park = initial_free_park
        tokens = parse_moves(moves)
        if not tokens:
            return []

        start_key: StateKey = (
            _SO3_INDEX[_mat_key(self.r_cube)],
            self.holder,
            self.free_park,
        )
        stages = _group_commuting_stages(tokens, allow_opposite_commute)

        # dp maps StateKey -> (cost, compiled_ops)
        dp: dict[StateKey, tuple[float, list[CompiledOp]]] = {start_key: (0.0, [])}

        for orderings in stages:
            next_dp: dict[StateKey, tuple[float, list[CompiledOp]]] = {}
            for prev_state, (prev_cost, prev_ops) in dp.items():
                for ordering in orderings:
                    # Run sub-DP across the 1 or 2 moves in this stage ordering.
                    sub_dp: dict[StateKey, tuple[float, list[CompiledOp]]] = {
                        prev_state: (prev_cost, prev_ops)
                    }
                    for tok in ordering:
                        new_sub: dict[StateKey, tuple[float, list[CompiledOp]]] = {}
                        for cur_s, (cur_c, cur_o) in sub_dp.items():
                            dists, paths = _ALL_PAIRS[cur_s]
                            for mid_s, trans_cost in dists.items():
                                ex = _executable_twist_for_state(
                                    mid_s[0], mid_s[1], mid_s[2], tok
                                )
                                if ex is None:
                                    continue
                                tw_cost, end_s, tw_op = ex
                                total_c = cur_c + trans_cost + tw_cost
                                prev_best = new_sub.get(end_s)
                                if prev_best is None or total_c + 1e-12 < prev_best[0]:
                                    tagged_trans = [
                                        CompiledOp(
                                            kind=p.kind,
                                            axis=p.axis,
                                            quarter_turns=p.quarter_turns,
                                            source_move=tok,
                                        )
                                        for p in paths[mid_s]
                                    ]
                                    new_sub[end_s] = (
                                        total_c,
                                        cur_o + tagged_trans + [tw_op],
                                    )
                        sub_dp = new_sub
                    for end_s, cand in sub_dp.items():
                        best = next_dp.get(end_s)
                        if best is None or cand[0] + 1e-12 < best[0]:
                            next_dp[end_s] = cand
            dp = next_dp

        _, best_ops = min(dp.values(), key=lambda item: item[0])
        return best_ops

    @staticmethod
    def _active_faces_summary(r_mat: np.ndarray) -> dict[str, str]:
        """Map world directions ``+z``, ``-y``, ``+y`` to current Singmaster face names."""
        inv_map: dict[tuple[int, int, int], str] = {}
        for face, n_loc in SINGMASTER_FACE_NORMALS.items():
            w = tuple(int(v) for v in (r_mat @ np.array(n_loc, dtype=np.int64)))
            inv_map[w] = face
        return {
            "top(+z)": inv_map[(0, 0, 1)],
            "right_side(-y)": inv_map[(0, -1, 0)],
            "left_side(+y)": inv_map[(0, 1, 0)],
        }

    def execute_moves(
        self,
        primitives: R2CubeReal,
        moves: str | list[str],
        allow_opposite_commute: bool = True,
        verbose: bool = False,
    ) -> list[CompiledOp]:
        """Compile and execute ``moves`` in MuJoCo, recording per-op and per-move timing & intervals."""
        self.holder = primitives.holder
        self.free_park = primitives.free_park
        ops = self.compile_moves(moves, allow_opposite_commute=allow_opposite_commute)
        self.last_execution_trace = []
        self.last_move_timing_trace = []

        if hasattr(primitives, "control_period_s"):
            control_dt = float(primitives.control_period_s())
        else:
            control_dt = float(primitives.env._task._timestep) * int(
                primitives.env.config.physics_substeps
            )
        exec_wall_start = time.monotonic()
        prev_op_wall_end = exec_wall_start

        for idx, op in enumerate(ops, start=1):
            op_wall_start = time.monotonic()
            start_utc = dt.datetime.now(dt.timezone.utc).strftime("%H:%M:%S.%f")[:-3]
            wall_gap_s = op_wall_start - prev_op_wall_end

            holder_before = primitives.holder
            park_before = primitives.free_park
            steps_before = primitives.stats.control_steps
            retries_before = primitives.stats.retries
            faces_before = self._active_faces_summary(self.r_cube)

            if op.kind == "switch_holder":
                primitives.switch_holder()
            elif op.kind == "reorient_handoff":
                primitives.reorient_handoff(op.axis, op.quarter_turns)
                self.r_cube = _rot90_mat(op.axis, op.quarter_turns) @ self.r_cube
            elif op.kind == "twist_top":
                primitives.twist_top(op.quarter_turns)
            elif op.kind == "twist_side":
                primitives.twist_side(op.quarter_turns)
            else:
                raise ValueError(f"Unknown compiled op kind: {op.kind!r}.")

            op_wall_end = time.monotonic()
            end_utc = dt.datetime.now(dt.timezone.utc).strftime("%H:%M:%S.%f")[:-3]
            wall_dur_s = op_wall_end - op_wall_start
            wall_interval_s = op_wall_end - prev_op_wall_end
            wall_cum_s = op_wall_end - exec_wall_start
            prev_op_wall_end = op_wall_end

            self.holder = primitives.holder
            self.free_park = primitives.free_park
            if hasattr(primitives, "cube_pose"):
                pos_after, _ = primitives.cube_pose()
            else:
                pos_after, _ = primitives.env.cube_pose()
            faces_after = self._active_faces_summary(self.r_cube)
            steps_used = primitives.stats.control_steps - steps_before
            cum_steps = primitives.stats.control_steps
            sim_dur_s = steps_used * control_dt
            sim_cum_s = cum_steps * control_dt

            rec = {
                "op_index": idx,
                "kind": op.kind,
                "source_move": op.source_move,
                "axis": op.axis,
                "quarter_turns": op.quarter_turns,
                "start_utc": start_utc,
                "end_utc": end_utc,
                "wall_duration_s": round(wall_dur_s, 3),
                "wall_gap_since_prev_s": round(wall_gap_s, 4),
                "wall_step_interval_s": round(wall_interval_s, 3),
                "wall_cumulative_s": round(wall_cum_s, 3),
                "sim_duration_s": round(sim_dur_s, 3),
                "sim_cumulative_s": round(sim_cum_s, 3),
                "holder_before": holder_before,
                "holder_after": self.holder,
                "park_before": park_before,
                "park_after": self.free_park,
                "faces_before": faces_before,
                "faces_after": faces_after,
                "control_steps_used": steps_used,
                "cumulative_control_steps": cum_steps,
                "retries_used": primitives.stats.retries - retries_before,
                "cube_pos_after": [round(float(v), 4) for v in pos_after],
                "facelet_after": primitives.env.visual_sync.state.to_facelet_string(),
            }
            self.last_execution_trace.append(rec)
            if verbose:
                get_logger("r2").info(
                    f"[R2 Op {idx:2d}/{len(ops)}] {start_utc}->{end_utc} | "
                    f"move={op.source_move or '-':3s} | {op.kind}({op.axis},{op.quarter_turns}) | "
                    f"wall_dt={wall_dur_s:.2f}s (cum={wall_cum_s:.2f}s) | "
                    f"steps={steps_used} | holder={holder_before}->{self.holder} | "
                    f"park={park_before}->{self.free_park}"
                )

        # Group consecutive ops into Singmaster-move-level execution & interval records
        cur_group: list[dict[str, object]] = []
        move_idx = 0
        prev_move_wall_end = 0.0
        for rec in self.last_execution_trace:
            cur_group.append(rec)
            if rec["kind"] in ("twist_top", "twist_side"):
                move_idx += 1
                m_start_utc = str(cur_group[0]["start_utc"])
                m_end_utc = str(cur_group[-1]["end_utc"])
                m_wall_dur = sum(float(r["wall_duration_s"]) for r in cur_group)
                m_wall_cum = float(cur_group[-1]["wall_cumulative_s"])
                m_wall_interval = m_wall_cum - prev_move_wall_end
                prev_move_wall_end = m_wall_cum
                m_steps = sum(int(r["control_steps_used"]) for r in cur_group)
                m_sim_dur = sum(float(r["sim_duration_s"]) for r in cur_group)
                m_sim_cum = float(cur_group[-1]["sim_cumulative_s"])
                self.last_move_timing_trace.append(
                    {
                        "move_index": move_idx,
                        "move": rec["source_move"],
                        "ops": [
                            f"{r['kind']}({r['axis']},{r['quarter_turns']})"
                            for r in cur_group
                        ],
                        "num_ops": len(cur_group),
                        "handoffs_in_move": sum(
                            1
                            for r in cur_group
                            if r["kind"] in ("reorient_handoff", "switch_holder")
                        ),
                        "start_utc": m_start_utc,
                        "end_utc": m_end_utc,
                        "wall_duration_s": round(m_wall_dur, 3),
                        "wall_interval_from_prev_move_s": round(m_wall_interval, 3),
                        "wall_cumulative_s": round(m_wall_cum, 3),
                        "control_steps": m_steps,
                        "sim_duration_s": round(m_sim_dur, 3),
                        "sim_cumulative_s": round(m_sim_cum, 3),
                        "holder_after": rec["holder_after"],
                        "cube_pos_after": rec["cube_pos_after"],
                    }
                )
                cur_group = []
        return ops
