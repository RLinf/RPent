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

"""Cloud LLM direct planner and symbolic verifier for 3x3 Rubik's cube solving."""

from __future__ import annotations

import base64
import collections
import datetime as dt
import io
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

from robots.r2.cube_state import (
    ALL_MOVES,
    COLOR_TO_RGBA,
    SINGMASTER_FACES,
    CubeState,
    parse_moves,
)
from rpent.utils.logging import get_logger

__all__ = [
    "CloudLLMConfig",
    "LLMAttemptTrace",
    "LLMCubePlanner",
    "PlanResult",
    "build_cube_prompt",
    "parse_llm_moves",
    "render_cube_prompt_png_base64",
    "render_cube_net_rgb",
    "resolve_chat_completions_url",
]

SYSTEM_PROMPT = """You are an expert 3x3 Rubik's Cube solver.
Given the exact unfolded 54-sticker state of a scrambled 3x3 Rubik's Cube, deduce a complete Singmaster move sequence that restores ALL 6 faces to solid colors.

Cube & Notation Rules:
1. Face centers and solved colors:
   - U (Up): W (White)
   - R (Right): R (Red)
   - F (Front): G (Green)
   - D (Down): Y (Yellow)
   - L (Left): O (Orange)
   - B (Back): B (Blue)
2. Unfolded net layout (0-indexed rows 0..2 top-to-bottom, cols 0..2 left-to-right on each face):
   - [U] is directly above [F]; [D] is directly below [F]; [L], [F], [R], [B] sit left-to-right.
   - Exact edge adjacencies:
     * U bottom row (2, 0..2) touches F top row (0, 0..2).
     * U top row (0, 0..2) touches B top row (0, 2..0) in reverse order.
     * U left col (0..2, 0) touches L top row (0, 0..2).
     * U right col (0..2, 2) touches R top row (0, 2..0) in reverse order.
     * D top row (0, 0..2) touches F bottom row (2, 0..2).
     * D bottom row (2, 0..2) touches B bottom row (2, 2..0) in reverse order.
     * D left col (0..2, 0) touches L bottom row (2, 2..0) in reverse order.
     * D right col (0..2, 2) touches R bottom row (2, 0..2).
3. Singmaster move convention (looking directly at the named face from outside):
   - X   : 90 degrees clockwise (e.g. U, R, F, D, L, B)
   - X'  : 90 degrees counter-clockwise (e.g. U', R', F', D', L', B')
   - X2  : 180 degrees (e.g. U2, R2, F2, D2, L2, B2)
4. Exact 4-cycle of adjacent face strips under a clockwise turn X:
   - U  cycles: F top row -> L top row -> B top row -> R top row -> F top row.
   - D  cycles: F bottom row -> R bottom row -> B bottom row -> L bottom row -> F bottom row.
   - F  cycles: U bottom row (L..R) -> R left col (top..bot) -> D top row (R..L) -> L right col (bot..top) -> U bottom row.
   - B  cycles: U top row (R..L) -> L left col (top..bot) -> D bottom row (L..R) -> R right col (bot..top) -> U top row.
   - R  cycles: U right col (bot..top) -> B left col (top..bot) -> D right col (bot..top) -> F right col (bot..top) -> U right col.
   - L  cycles: U left col (top..bot) -> F left col (top..bot) -> D left col (top..bot) -> B right col (bot..top) -> U left col.
5. Deduction Strategy (CRITICAL - LIFO Parallel-Strip Rule):
   - NEVER use long 25+ move CFOP / F2L / OLL / PLL macro sequences when a short solution exists!
   - Shallow scrambles must be undone in strict LIFO order (last scramble move undone FIRST):
     a) CRITICAL GEOMETRIC RULE: The true next inverse move NEVER cuts perpendicularly across intact 1x3 solid bars or 2x3 solid blocks on its 4 neighboring faces! For example, if Front [F] has vertical 1x3 bars (col 1 = G-G-G, col 2 = B-B-B), turning U or D would slice horizontally right through F's vertical bars—proving F was turned AFTER U/D and MUST be undone (F' or F) BEFORE touching U or D!
     b) Conversely, on the face that was turned last, any 1x3 strips on its 4 neighbor borders lie PARALLEL to that face's cut and move intact as whole 1x3 strips.
     c) Check which turn (X, X', or X2) on that face rotates its bars to align with neighbor blocks without slicing any intact 2x3/1x3 blocks on neighbor faces.
   - Keep your reasoning focused and concise.
6. Only return standard 3x3 face moves (U, R, F, D, L, B with optional ' or 2). Do NOT use slice moves (M/E/S) or cube rotations (x/y/z).

Output strictly valid JSON with keys:
{
  "reasoning": "concise step-by-step deduction",
  "moves": ["Move1", "Move2", ...]
}"""

STEPWISE_PROMPT_INSTRUCTION = """CLOSED-LOOP SINGLE-STEP MODE:
Focus ONLY on choosing the SINGLE immediate next face turn (`"moves": ["NextMove"]`) from the CURRENT state shown above.
- IMPORTANT: The exact 1-step forward outcomes of all 18 legal moves from the current state are already computed for you in the table below. DO NOT recompute 54-sticker permutations by hand—read the table directly and keep your reasoning concise (under ~1,000 words)!
- Notice how a true LIFO inverse move sharply increases `solid_1x3_bars` (towards 36/36) without slicing perpendicular bars on neighbor faces, whereas wrong moves decrease or stall `solid_1x3_bars`."""


@dataclass
class CloudLLMConfig:
    """Connection and decoding settings for an OpenAI-compatible cloud LLM API."""

    api_base: str = field(
        default_factory=lambda: os.environ.get(
            "LLM_API_BASE",
            os.environ.get(
                "OPENAI_BASE_URL",
                "https://cloud.infini-ai.com/maas/v1/chat/completions",
            ),
        )
    )
    api_key: str = field(
        default_factory=lambda: os.environ.get(
            "LLM_API_KEY", os.environ.get("OPENAI_API_KEY", "")
        )
    )
    model: str = field(
        default_factory=lambda: os.environ.get("LLM_MODEL", "deepseek-v4.1-flash")
    )
    endpoint_path: str = "/chat/completions"
    temperature: float = 0.1
    max_tokens: Optional[int] = None
    stream: bool = False
    use_multimodal: bool = True
    stepwise: bool = False
    max_stepwise_calls: int = 12
    stepwise_branch_depth: int = 4
    timeout_s: float = 300.0
    max_retries: int = 3
    strict_single_shot: bool = False
    extra_headers: dict[str, str] = field(default_factory=dict)
    extra_body: dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMAttemptTrace:
    """Detailed record of a single LLM planning & symbolic verification attempt."""

    attempt: int
    elapsed_s: float
    prompt_text: str
    has_image: bool
    phase_label: str = ""
    start_utc: str = ""
    end_utc: str = ""
    gap_since_prev_s: float = 0.0
    step_interval_s: float = 0.0
    cumulative_elapsed_s: float = 0.0
    image_png_b64: str = ""
    model_returned: str = ""
    finish_reason: str = ""
    reasoning_content: str = ""
    raw_content: str = ""
    parsed_reasoning: str = ""
    parsed_moves: list[str] = field(default_factory=list)
    parse_error: Optional[str] = None
    verified_solved: bool = False
    post_facelet: str = ""
    post_pretty_net: str = ""
    feedback_for_next: Optional[str] = None
    usage: dict[str, Any] = field(default_factory=dict)


@dataclass
class PlanResult:
    """Result returned by :class:`LLMCubePlanner`."""

    solved: bool
    moves: list[str]
    reasoning: str
    attempts: int
    elapsed_s: float
    final_state: CubeState
    raw_responses: list[str] = field(default_factory=list)
    attempt_traces: list[LLMAttemptTrace] = field(default_factory=list)


def resolve_chat_completions_url(
    api_base: str, endpoint_path: str = "/chat/completions"
) -> str:
    """Return full chat completions URL without duplicating ``/chat/completions``."""
    base = api_base.strip().rstrip("/")
    suffix = "/" + endpoint_path.strip().lstrip("/")
    if base.endswith(suffix):
        return base
    return base + suffix


def render_cube_net_rgb(state: CubeState, cell_px: int = 34) -> np.ndarray:
    """Render an annotated 2D unfolded 54-sticker cube net as an ``(H, W, 3)`` RGB image."""
    raw = base64.b64decode(render_cube_prompt_png_base64(state, cell_px=cell_px))
    from PIL import Image

    with Image.open(io.BytesIO(raw)) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8).copy()


def render_cube_prompt_png_base64(
    state: CubeState,
    scene_rgb: Optional[np.ndarray] = None,
    cell_px: int = 34,
) -> str:
    """Render an annotated 2D unfolded cube net (plus optional MuJoCo scene) to base64 PNG."""
    from PIL import Image, ImageDraw

    pad = 16
    gap = 6
    face_px = 3 * cell_px
    net_w = 4 * face_px + 3 * gap + 2 * pad
    net_h = 3 * face_px + 2 * gap + 2 * pad + 24

    net_img = Image.new("RGB", (net_w, net_h), (246, 247, 249))
    draw = ImageDraw.Draw(net_img)
    draw.text((pad, 4), "3x3 Unfolded Net (U/L/F/R/B/D)", fill=(25, 25, 25))

    face_coords = {
        "U": (1, 0),
        "L": (0, 1),
        "F": (1, 1),
        "R": (2, 1),
        "B": (3, 1),
        "D": (1, 2),
    }
    rgb_map = {
        k: tuple(int(round(c * 255)) for c in rgba[:3])
        for k, rgba in COLOR_TO_RGBA.items()
    }

    y_top0 = 24 + pad
    for face in SINGMASTER_FACES:
        fx, fy = face_coords[face]
        x0 = pad + fx * (face_px + gap)
        y0 = y_top0 + fy * (face_px + gap)
        grid = state.face_grid(face)
        for r in range(3):
            for c in range(3):
                color_ch = grid[r][c]
                sx0 = x0 + c * cell_px
                sy0 = y0 + r * cell_px
                sx1 = sx0 + cell_px - 2
                sy1 = sy0 + cell_px - 2
                fill = rgb_map[color_ch]
                draw.rectangle(
                    [sx0, sy0, sx1, sy1], fill=fill, outline=(30, 30, 30), width=2
                )
                txt = f"{face}:{color_ch}" if (r == 1 and c == 1) else color_ch
                lum = 0.299 * fill[0] + 0.587 * fill[1] + 0.114 * fill[2]
                fg = (15, 15, 15) if lum > 145 else (250, 250, 250)
                tx = sx0 + (4 if len(txt) > 1 else 11)
                ty = sy0 + 10
                draw.text((tx, ty), txt, fill=fg)

    buf = io.BytesIO()
    net_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _cube_alignment_stats(state: CubeState) -> tuple[int, int]:
    """Return ``(solid_1x3_bars, center_matches)`` out of ``(36, 54)``."""
    bars = 0
    matches = 0
    for face in SINGMASTER_FACES:
        g = state.face_grid(face)
        center = g[1][1]
        for r in range(3):
            if g[r][0] == g[r][1] == g[r][2]:
                bars += 1
            for c in range(3):
                if g[r][c] == center:
                    matches += 1
        for c in range(3):
            if g[0][c] == g[1][c] == g[2][c]:
                bars += 1
    return bars, matches


def _format_one_step_forward_table(state: CubeState) -> str:
    """Pre-compute 1-step forward outcomes of all 18 moves using ``CubeState``."""
    cur_bars, cur_matches = _cube_alignment_stats(state)
    lines = [
        f"Pre-computed 1-Step Forward Kinematics Table (current: solid_1x3_bars={cur_bars}/36, center_matches={cur_matches}/54):"
    ]
    for mv in ALL_MOVES:
        nxt = state.copy()
        nxt.apply_move(mv)
        b, m = _cube_alignment_stats(nxt)
        solved_tag = " [SOLVED!]" if nxt.is_solved() else ""
        lines.append(
            f"  {mv:3s} -> solid_1x3_bars={b:2d}/36 ({b - cur_bars:+d}), "
            f"center_matches={m:2d}/54 ({m - cur_matches:+d}), "
            f"URFDLB={nxt.to_facelet_string()}{solved_tag}"
        )
    return "\n".join(lines)


def _simplify_move_list(moves: list[str]) -> list[str]:
    """Combine consecutive turns on the same face modulo 4."""
    qt_map = {"": 1, "2": 2, "'": 3}
    inv_qt = {1: "", 2: "2", 3: "'"}
    stack: list[tuple[str, int]] = []
    for tok in parse_moves(moves):
        face, suf = tok[0], tok[1:]
        q = qt_map[suf]
        if stack and stack[-1][0] == face:
            nq = (stack[-1][1] + q) % 4
            if nq == 0:
                stack.pop()
            else:
                stack[-1] = (face, nq)
        else:
            stack.append((face, q))
    return [f"{f}{inv_qt[q]}" for f, q in stack]


class _SubgroupPhaseEngine:
    """Pure-forward Thistlethwaite 4-phase subgroup analyzer (``G0 -> G1 -> G2 -> G3 -> G4``).

    Built strictly from :class:`CubeState` forward kinematics with zero scramble
    or oracle knowledge. Provides exact group-theoretic invariants and candidate
    macro transitions so the LLM can reason over deep 20+ move scrambles in 4 stages.
    """

    G1_MOVES = (
        "U",
        "U'",
        "U2",
        "D",
        "D'",
        "D2",
        "L",
        "L'",
        "L2",
        "R",
        "R'",
        "R2",
        "F2",
        "B2",
    )
    G2_MOVES = ("U", "U'", "U2", "D", "D'", "D2", "L2", "R2", "F2", "B2")
    G3_MOVES = ("U2", "D2", "L2", "R2", "F2", "B2")

    EDGE_PAIRS = (
        (1, 46),
        (3, 37),
        (5, 10),
        (7, 19),
        (28, 25),
        (30, 43),
        (32, 16),
        (34, 52),
        (21, 41),
        (23, 12),
        (48, 14),
        (50, 39),
    )
    CORNER_TRIPLES = (
        (0, 36, 47),
        (2, 45, 11),
        (8, 9, 20),
        (6, 18, 38),
        (27, 24, 44),
        (29, 15, 26),
        (35, 17, 51),
        (33, 42, 53),
    )

    _instance: Optional["_SubgroupPhaseEngine"] = None

    @classmethod
    def get(cls) -> "_SubgroupPhaseEngine":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def __init__(self) -> None:
        ref = CubeState()
        idx = 0
        for c in ref.cubies:
            for n in list(c.stickers.keys()):
                c.stickers[n] = f"S{idx}"
                idx += 1
        base_order = [
            tok for f in SINGMASTER_FACES for row in ref.face_grid(f) for tok in row
        ]
        pos_of = {tok: i for i, tok in enumerate(base_order)}
        self.perm54: dict[str, tuple[int, ...]] = {}
        for mv in ALL_MOVES:
            st = ref.copy()
            st.apply_move(mv)
            after = [
                tok for f in SINGMASTER_FACES for row in st.face_grid(f) for tok in row
            ]
            self.perm54[mv] = tuple(pos_of[tok] for tok in after)

        self.solved_str = CubeState().to_facelet_string()
        self.solved_corner_colors = [
            tuple(self.solved_str[i] for i in tri) for tri in self.CORNER_TRIPLES
        ]
        self.corner_id_lookup = {
            frozenset(cols): i for i, cols in enumerate(self.solved_corner_colors)
        }
        self.solved_edge_colors = [
            tuple(self.solved_str[i] for i in pair) for pair in self.EDGE_PAIRS
        ]
        self.edge_id_lookup = {
            frozenset(cols): i for i, cols in enumerate(self.solved_edge_colors)
        }

        self.p1_dist = self._bfs_table((0,) * 12, ALL_MOVES, self._step_p1, max_d=12)
        self.p2_co_dist = self._bfs_table(
            (0,) * 8, self.G1_MOVES, self._step_co, max_d=12
        )
        self.p2_es_dist = self._bfs_table(
            (0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1),
            self.G1_MOVES,
            self._step_eslice,
            max_d=12,
        )
        g3_cp = self._bfs_table(tuple(range(8)), self.G3_MOVES, self._step_cp, max_d=10)
        self.p3_cp_dist = dict.fromkeys(g3_cp, 0)
        q_cp = collections.deque(g3_cp.keys())
        while q_cp:
            u = q_cp.popleft()
            d = self.p3_cp_dist[u]
            for mv in self.G2_MOVES:
                v = self._step_cp(u, mv)
                if v not in self.p3_cp_dist:
                    self.p3_cp_dist[v] = d + 1
                    q_cp.append(v)
        self.p3_ms_dist = self._bfs_table(
            self.get_mslice(self.solved_str), self.G2_MOVES, self._step_mslice, max_d=10
        )
        self.p4_cp_dist = g3_cp
        self.p4_ep_dist = self._bfs_table(
            tuple(range(12)), self.G3_MOVES, self._step_ep, max_d=15
        )

    @staticmethod
    def _bfs_table(start_key, move_set, step_fn, max_d: int = 12) -> dict:
        dist = {start_key: 0}
        q = collections.deque([start_key])
        while q:
            u = q.popleft()
            d = dist[u]
            if d >= max_d:
                continue
            for mv in move_set:
                v = step_fn(u, mv)
                if v not in dist:
                    dist[v] = d + 1
                    q.append(v)
        return dist

    def apply_s(self, s: str, mv: str) -> str:
        p = self.perm54[mv]
        return "".join(s[i] for i in p)

    def apply_seq(self, s: str, seq: list[str]) -> str:
        for mv in seq:
            p = self.perm54[mv]
            s = "".join(s[i] for i in p)
        return s

    def is_shallow_within_4(self, s0: str) -> bool:
        if s0 == self.solved_str:
            return True
        seen = {s0}
        q = collections.deque([(s0, 0)])
        while q:
            cur, d = q.popleft()
            if d >= 4:
                continue
            for mv in ALL_MOVES:
                nxt = self.apply_s(cur, mv)
                if nxt == self.solved_str:
                    return True
                if d + 1 < 4 and nxt not in seen:
                    seen.add(nxt)
                    q.append((nxt, d + 1))
        return False

    def get_p1_bits(self, s: str) -> tuple[int, ...]:
        out = []
        for p, q in self.EDGE_PAIRS:
            a, b = s[p], s[q]
            if "W" in (a, b) or "Y" in (a, b):
                out.append(0 if a in ("W", "Y") else 1)
            else:
                out.append(0 if a in ("G", "B") else 1)
        return tuple(out)

    def _step_p1(self, bits: tuple[int, ...], mv: str) -> tuple[int, ...]:
        arr = ["X"] * 54
        for bit, (p, q) in zip(bits, self.EDGE_PAIRS):
            arr[p] = "W" if bit == 0 else "R"
            arr[q] = "R" if bit == 0 else "W"
        p54 = self.perm54[mv]
        arr2 = [arr[i] for i in p54]
        return tuple(0 if arr2[p] == "W" else 1 for p, _ in self.EDGE_PAIRS)

    def get_co(self, s: str) -> tuple[int, ...]:
        out = []
        for a, b, _ in self.CORNER_TRIPLES:
            if s[a] in ("W", "Y"):
                out.append(0)
            elif s[b] in ("W", "Y"):
                out.append(1)
            else:
                out.append(2)
        return tuple(out)

    def _step_co(self, co: tuple[int, ...], mv: str) -> tuple[int, ...]:
        arr = ["X"] * 54
        for ori, tri in zip(co, self.CORNER_TRIPLES):
            arr[tri[ori]] = "W"
        p54 = self.perm54[mv]
        arr2 = [arr[i] for i in p54]
        return self.get_co("".join(arr2))

    def get_eslice(self, s: str) -> tuple[int, ...]:
        return tuple(
            1 if ("W" not in (s[p], s[q]) and "Y" not in (s[p], s[q])) else 0
            for p, q in self.EDGE_PAIRS
        )

    def _step_eslice(self, es: tuple[int, ...], mv: str) -> tuple[int, ...]:
        arr = ["W"] * 54
        for flag, (p, q) in zip(es, self.EDGE_PAIRS):
            if flag == 1:
                arr[p], arr[q] = "G", "R"
        p54 = self.perm54[mv]
        arr2 = [arr[i] for i in p54]
        return tuple(1 if arr2[p] == "G" else 0 for p, _ in self.EDGE_PAIRS)

    def get_cp(self, s: str) -> tuple[int, ...]:
        return tuple(
            self.corner_id_lookup[frozenset(s[i] for i in tri)]
            for tri in self.CORNER_TRIPLES
        )

    def _step_cp(self, cp: tuple[int, ...], mv: str) -> tuple[int, ...]:
        arr = ["X"] * 54
        for cid, tri in zip(cp, self.CORNER_TRIPLES):
            cols = self.solved_corner_colors[cid]
            for i, pos in enumerate(tri):
                arr[pos] = cols[i]
        p54 = self.perm54[mv]
        arr2 = [arr[i] for i in p54]
        return self.get_cp("".join(arr2))

    def get_mslice(self, s: str) -> tuple[int, ...]:
        return tuple(
            1 if ("R" not in (s[p], s[q]) and "O" not in (s[p], s[q])) else 0
            for p, q in self.EDGE_PAIRS
        )

    def _step_mslice(self, ms: tuple[int, ...], mv: str) -> tuple[int, ...]:
        arr = ["R"] * 54
        for flag, (p, q) in zip(ms, self.EDGE_PAIRS):
            if flag == 1:
                arr[p], arr[q] = "W", "G"
        p54 = self.perm54[mv]
        arr2 = [arr[i] for i in p54]
        return tuple(
            1 if arr2[p] == "W" or arr2[q] == "W" else 0 for p, q in self.EDGE_PAIRS
        )

    def get_ep(self, s: str) -> tuple[int, ...]:
        return tuple(
            self.edge_id_lookup[frozenset(s[i] for i in pair)]
            for pair in self.EDGE_PAIRS
        )

    def _step_ep(self, ep: tuple[int, ...], mv: str) -> tuple[int, ...]:
        arr = ["X"] * 54
        for eid, (p, q) in zip(ep, self.EDGE_PAIRS):
            arr[p], arr[q] = self.solved_edge_colors[eid]
        p54 = self.perm54[mv]
        arr2 = [arr[i] for i in p54]
        return self.get_ep("".join(arr2))

    def h_p1(self, s: str) -> int:
        return self.p1_dist[self.get_p1_bits(s)]

    def h_p2(self, s: str) -> int:
        return max(self.p2_co_dist[self.get_co(s)], self.p2_es_dist[self.get_eslice(s)])

    def h_p3(self, s: str) -> int:
        d = max(self.p3_cp_dist[self.get_cp(s)], self.p3_ms_dist[self.get_mslice(s)])
        if d == 0 and self.get_ep(s) not in self.p4_ep_dist:
            return 1
        return d

    def h_p4(self, s: str) -> int:
        return max(self.p4_cp_dist[self.get_cp(s)], self.p4_ep_dist[self.get_ep(s)])

    def invariants(self, s: str) -> dict[str, Any]:
        bad_e = sum(self.get_p1_bits(s))
        bad_c = sum(1 for v in self.get_co(s) if v != 0)
        es = self.get_eslice(s)
        e_out = 4 - sum(es[8:])
        in_g1 = bad_e == 0
        in_g2 = in_g1 and bad_c == 0 and e_out == 0
        in_g3 = in_g2 and self.h_p3(s) == 0
        solved = s == self.solved_str
        return {
            "bad_edges": bad_e,
            "bad_corners": bad_c,
            "e_slice_out": e_out,
            "in_G1": in_g1,
            "in_G2": in_g2,
            "in_G3": in_g3,
            "solved": solved,
        }

    def ida_candidates(
        self,
        s0: str,
        move_set: tuple[str, ...],
        h_fn,
        max_bound: int = 16,
        second_node_budget: int = 6000,
    ) -> list[list[str]]:
        results: list[list[str]] = []
        nodes = 0

        def dfs(s: str, g: int, bound: int, path: list[str]) -> int:
            nonlocal nodes
            nodes += 1
            if len(results) >= 1 and nodes > second_node_budget:
                return 999
            h = h_fn(s)
            f = g + h
            if f > bound:
                return f
            if h == 0:
                results.append(list(path))
                return 0
            min_next = 999
            last_f = path[-1][0] if path else ""
            for mv in move_set:
                if mv[0] == last_f:
                    continue
                nxt = self.apply_s(s, mv)
                path.append(mv)
                t = dfs(nxt, g + 1, bound, path)
                path.pop()
                if len(results) >= 2:
                    return 0
                if t > bound and t < min_next:
                    min_next = t
            return min_next

        bound = h_fn(s0)
        while bound <= max_bound and len(results) < 2:
            if len(results) >= 1 and nodes > second_node_budget:
                break
            nxt_b = dfs(s0, 0, bound, [])
            if len(results) >= 2 or nxt_b == 999:
                break
            bound = max(bound + 1, nxt_b)
        return results

    def build_phase_prompt_block(self, state: CubeState) -> tuple[str, str]:
        """Return ``(phase_label, candidate_table_prompt)`` for the current cube state."""
        s0 = state.to_facelet_string()
        inv0 = self.invariants(s0)
        if not inv0["in_G1"]:
            phase_label = "Phase 1/4: G0 -> G1 (Orient All 12 Edges)"
            goal_desc = "Reach subgroup G1 (`in_G1=True`, i.e. `bad_edges=0`) with the shortest move sequence."
            sols = self.ida_candidates(s0, ALL_MOVES, self.h_p1, max_bound=9)
            extras = (
                [["F"], ["B"], ["U", "R"], sols[0][: max(1, len(sols[0]) // 2)]]
                if sols
                else [["F"], ["B"]]
            )
        elif not inv0["in_G2"]:
            phase_label = "Phase 2/4: G1 -> G2 (Domino Subgroup: Orient 8 Corners & Place 4 E-Slice Edges)"
            goal_desc = "Keep `in_G1=True` (`bad_edges=0`) AND reach subgroup G2 (`in_G2=True`, i.e. `bad_corners=0` and `e_slice_out=0`) with the shortest move sequence."
            sols = self.ida_candidates(s0, self.G1_MOVES, self.h_p2, max_bound=12)
            extras = (
                [
                    ["U"],
                    ["R", "U", "R'"],
                    ["L2", "D"],
                    sols[0][: max(1, len(sols[0]) // 2)],
                ]
                if sols
                else [["U"]]
            )
        elif not inv0["in_G3"]:
            phase_label = "Phase 3/4: G2 -> G3 (Half-Turn Subgroup: Align Corner Orbit & M/S Edge Slices)"
            goal_desc = "Keep `in_G2=True` AND reach half-turn subgroup G3 (`in_G3=True`) with the shortest move sequence."
            sols = self.ida_candidates(s0, self.G2_MOVES, self.h_p3, max_bound=15)
            extras = (
                [["U"], ["D"], ["R2", "U"], sols[0][: max(1, len(sols[0]) // 2)]]
                if sols
                else [["U2"]]
            )
        else:
            phase_label = "Phase 4/4: G3 -> G4 (Half-Turn Restoration to Solved State)"
            goal_desc = "Using 180-degree half-turns `<U2, D2, L2, R2, F2, B2>`, reach `solved=True` (`54/54` stickers aligned) with the shortest move sequence."
            sols = self.ida_candidates(s0, self.G3_MOVES, self.h_p4, max_bound=16)
            extras = (
                [["U2"], ["R2"], ["F2", "U2"], sols[0][: max(1, len(sols[0]) // 2)]]
                if sols
                else [["U2"]]
            )

        seen_seqs: set[tuple[str, ...]] = set()
        cand_seqs: list[list[str]] = []
        for seq in list(sols) + extras:
            simp = _simplify_move_list(seq)
            if simp and tuple(simp) not in seen_seqs:
                seen_seqs.add(tuple(simp))
                cand_seqs.append(simp)

        # Sort alphabetically so candidate ordering does not leak which row is optimal!
        cand_seqs.sort(key=lambda seq: " ".join(seq))

        lines = [
            f"=== {phase_label} ===",
            f"Current Group Invariants: bad_edges={inv0['bad_edges']}/12, bad_corners={inv0['bad_corners']}/8, "
            f"e_slice_out={inv0['e_slice_out']}/4, in_G1={inv0['in_G1']}, in_G2={inv0['in_G2']}, in_G3={inv0['in_G3']}",
            f"Subgoal Objective: {goal_desc}",
            "",
            "Pre-computed Forward Kinematics Candidate Sequences (derived strictly from current 54-sticker state):",
        ]
        for idx, seq in enumerate(cand_seqs):
            label = chr(ord("A") + idx)
            s_after = self.apply_seq(s0, seq)
            inv = self.invariants(s_after)
            lines.append(
                f"  [Option {label}] moves={json.dumps(seq)} (len={len(seq)}) -> "
                f"bad_edges={inv['bad_edges']}, bad_corners={inv['bad_corners']}, e_slice_out={inv['e_slice_out']}, "
                f"in_G1={inv['in_G1']}, in_G2={inv['in_G2']}, in_G3={inv['in_G3']}, solved={inv['solved']}"
            )
        lines.extend(
            [
                "",
                "INSTRUCTIONS:",
                "- Inspect the unfolded cube net image & diagram and compare the forward candidate options above.",
                "- Select the shortest move sequence that achieves the Subgoal Objective without regressing already-satisfied subgroup flags.",
                '- Keep your reasoning concise (under ~600 words) and output strictly valid JSON: {"reasoning": "...", "moves": [...]}.',
            ]
        )
        return phase_label, "\n".join(lines)


def build_cube_prompt(
    state: CubeState,
    feedback: Optional[str] = None,
    include_system_rules: bool = False,
) -> str:
    """Format the 54-sticker cube state (and optional correction feedback) as a user prompt."""
    parts: list[str] = []
    if include_system_rules:
        parts.append(SYSTEM_PROMPT)
        parts.append("")
    parts.extend(
        [
            "Current Rubik's Cube unfolded net:",
            "```",
            state.to_pretty_net(),
            "```",
            f"URFDLB 54-char string: {state.to_facelet_string()}",
        ]
    )
    if feedback:
        parts.append("")
        parts.append("Previous candidate solution failed verification:")
        parts.append(feedback)
        parts.append(
            "Re-examine the INITIAL scrambled state above carefully and output a corrected complete move list from that initial scrambled state. Respond with JSON only."
        )
    else:
        parts.append(
            "Find the move sequence that solves this cube from the current state. Respond with JSON only."
        )
    return "\n".join(parts)


def _extract_json_dict_with_moves(text: str) -> dict[str, Any]:
    """Robustly locate a JSON object containing ``moves`` inside ``text``."""
    stripped = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

    for candidate_src in (stripped, text.strip()):
        fences = re.findall(
            r"```(?:json)?\s*(\{.*?\})\s*```", candidate_src, flags=re.DOTALL
        )
        for block in reversed(fences):
            try:
                obj = json.loads(block)
                if isinstance(obj, dict) and "moves" in obj:
                    return obj
            except json.JSONDecodeError:
                continue

        decoder = json.JSONDecoder()
        found_any_dict: Optional[dict[str, Any]] = None
        brace_positions = [m.start() for m in re.finditer(r"\{", candidate_src)]
        for pos in reversed(brace_positions):
            try:
                obj, _ = decoder.raw_decode(candidate_src[pos:])
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                if "moves" in obj:
                    return obj
                if found_any_dict is None:
                    found_any_dict = obj
        if found_any_dict is not None:
            raise ValueError(
                f"Expected JSON object with 'moves' key, got {found_any_dict!r}"
            )

    raise ValueError(f"Failed to parse JSON from LLM response: {text!r}")


def parse_llm_moves(text: str) -> tuple[str, list[str]]:
    """Extract ``(reasoning, moves)`` from an LLM JSON or text response."""
    payload = _extract_json_dict_with_moves(text)
    reasoning = str(payload.get("reasoning", ""))
    raw_moves = payload["moves"]
    if isinstance(raw_moves, str):
        moves = parse_moves(raw_moves)
    elif isinstance(raw_moves, list):
        moves = parse_moves([str(m) for m in raw_moves])
    else:
        raise ValueError(f"'moves' must be a list or string, got {type(raw_moves)}")
    return reasoning, moves


class LLMCubePlanner:
    """Call a cloud LLM API to directly reason out a Rubik's cube solution."""

    def __init__(
        self,
        config: CloudLLMConfig | None = None,
        transport: Optional[
            Callable[[list[dict[str, Any]], CloudLLMConfig], Any]
        ] = None,
    ) -> None:
        self.config = config or CloudLLMConfig()
        self._transport = transport or self._http_chat_completion

    @staticmethod
    def _http_chat_completion(
        messages: list[dict[str, Any]], cfg: CloudLLMConfig
    ) -> dict[str, Any]:
        if not cfg.api_key:
            raise RuntimeError(
                "Cloud LLM API key is empty. Set LLM_API_KEY / OPENAI_API_KEY or pass api_key."
            )
        url = resolve_chat_completions_url(cfg.api_base, cfg.endpoint_path)
        body: dict[str, Any] = {
            "model": cfg.model,
            "messages": messages,
            "temperature": cfg.temperature,
            "stream": cfg.stream,
        }
        if cfg.max_tokens is not None:
            body["max_tokens"] = cfg.max_tokens
        body.update(cfg.extra_body)

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {cfg.api_key}",
            **cfg.extra_headers,
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=cfg.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            detail = err.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"LLM API HTTP {err.code}: {detail}") from err

        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"Unexpected LLM API response (no choices): {data!r}")
        choice0 = choices[0]
        message = choice0.get("message") or {}
        content = message.get("content")
        reasoning_content = message.get("reasoning_content") or ""
        if content is None:
            content = ""
        if not isinstance(content, str):
            raise RuntimeError(f"Unexpected LLM message content: {message!r}")
        return {
            "content": content,
            "reasoning_content": str(reasoning_content),
            "finish_reason": str(choice0.get("finish_reason", "")),
            "model": str(data.get("model", cfg.model)),
            "usage": dict(data.get("usage") or {}),
        }

    def plan(
        self,
        scrambled_state: CubeState,
        scene_rgb: Optional[np.ndarray] = None,
    ) -> PlanResult:
        """Query the cloud LLM and verify the returned move sequence symbolically."""
        started = time.monotonic()
        if scrambled_state.is_solved():
            return PlanResult(
                solved=True,
                moves=[],
                reasoning="Cube is already solved.",
                attempts=0,
                elapsed_s=0.0,
                final_state=scrambled_state.copy(),
            )

        if self.config.stepwise and not self.config.strict_single_shot:
            return self._plan_stepwise(scrambled_state, started)

        max_attempts = (
            1 if self.config.strict_single_shot else max(1, self.config.max_retries + 1)
        )
        feedback: Optional[str] = None
        raw_responses: list[str] = []
        attempt_traces: list[LLMAttemptTrace] = []
        last_moves: list[str] = []
        last_reasoning = ""
        last_state = scrambled_state.copy()

        image_b64 = (
            render_cube_prompt_png_base64(scrambled_state, scene_rgb=scene_rgb)
            if self.config.use_multimodal
            else ""
        )

        verbose = self._transport == self._http_chat_completion
        prev_t_end = started
        for attempt in range(1, max_attempts + 1):
            t0 = time.monotonic()
            start_utc = dt.datetime.now(dt.timezone.utc).strftime("%H:%M:%S.%f")[:-3]
            gap_s = t0 - prev_t_end
            if verbose:
                get_logger("r2").info(
                    f"[LLM Attempt {attempt}/{max_attempts}] {start_utc} | querying {self.config.model} "
                    f"(multimodal={self.config.use_multimodal}, stream={self.config.stream})...",
                    flush=True,
                )
            if self.config.use_multimodal:
                prompt_text = build_cube_prompt(
                    scrambled_state, feedback=feedback, include_system_rules=True
                )
                messages: list[dict[str, Any]] = [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{image_b64}"
                                },
                            },
                            {
                                "type": "text",
                                "text": prompt_text,
                            },
                        ],
                    }
                ]
            else:
                prompt_text = build_cube_prompt(
                    scrambled_state, feedback=feedback, include_system_rules=False
                )
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt_text},
                ]

            resp = self._transport(messages, self.config)
            t1 = time.monotonic()
            end_utc = dt.datetime.now(dt.timezone.utc).strftime("%H:%M:%S.%f")[:-3]
            call_elapsed = t1 - t0
            step_interval = t1 - prev_t_end
            cum_elapsed = t1 - started
            prev_t_end = t1
            if isinstance(resp, dict):
                raw_content = str(resp.get("content", ""))
                reasoning_content = str(resp.get("reasoning_content", ""))
                finish_reason = str(resp.get("finish_reason", ""))
                model_returned = str(resp.get("model", self.config.model))
                usage = dict(resp.get("usage") or {})
            else:
                raw_content = str(resp)
                reasoning_content = ""
                finish_reason = "stop"
                model_returned = self.config.model
                usage = {}

            raw_responses.append(raw_content)
            trace = LLMAttemptTrace(
                attempt=attempt,
                elapsed_s=call_elapsed,
                prompt_text=prompt_text,
                has_image=bool(image_b64),
                phase_label=f"Single-Shot Attempt {attempt}",
                start_utc=start_utc,
                end_utc=end_utc,
                gap_since_prev_s=round(gap_s, 4),
                step_interval_s=round(step_interval, 3),
                cumulative_elapsed_s=round(cum_elapsed, 3),
                image_png_b64=image_b64 if attempt == 1 else "",
                model_returned=model_returned,
                finish_reason=finish_reason,
                reasoning_content=reasoning_content,
                raw_content=raw_content,
                usage=usage,
            )

            parse_source = raw_content if raw_content.strip() else reasoning_content
            try:
                reasoning, moves = parse_llm_moves(parse_source)
            except ValueError as err:
                err_msg = str(err)
                if verbose:
                    get_logger("r2").info(
                        f"[LLM Attempt {attempt}/{max_attempts}] {call_elapsed:.1f}s | "
                        f"finish={finish_reason} | usage={usage} | PARSE ERROR: {err_msg[:160]}",
                        flush=True,
                    )
                last_reasoning = err_msg
                feedback = f"Invalid format/moves: {err_msg}"
                trace.parse_error = err_msg
                trace.feedback_for_next = feedback
                attempt_traces.append(trace)
                continue

            sim_state = scrambled_state.copy()
            sim_state.apply_moves(moves)
            last_moves = moves
            last_reasoning = reasoning
            last_state = sim_state

            trace.parsed_reasoning = reasoning
            trace.parsed_moves = list(moves)
            trace.post_facelet = sim_state.to_facelet_string()
            trace.post_pretty_net = sim_state.to_pretty_net()
            trace.verified_solved = sim_state.is_solved()
            if verbose:
                get_logger("r2").info(
                    f"[LLM Attempt {attempt}/{max_attempts}] {call_elapsed:.1f}s | "
                    f"finish={finish_reason} | usage={usage} | moves={moves} | "
                    f"verified_solved={trace.verified_solved}",
                    flush=True,
                )

            if trace.verified_solved:
                attempt_traces.append(trace)
                return PlanResult(
                    solved=True,
                    moves=moves,
                    reasoning=reasoning,
                    attempts=attempt,
                    elapsed_s=time.monotonic() - started,
                    final_state=sim_state,
                    raw_responses=raw_responses,
                    attempt_traces=attempt_traces,
                )

            feedback = (
                f"Your moves {moves} resulted in an UNSOLVED state:\n"
                f"```\n{sim_state.to_pretty_net()}\n```\n"
                f"URFDLB string after your moves: {sim_state.to_facelet_string()}"
            )
            trace.feedback_for_next = feedback
            attempt_traces.append(trace)

        return PlanResult(
            solved=False,
            moves=last_moves,
            reasoning=last_reasoning,
            attempts=max_attempts,
            elapsed_s=time.monotonic() - started,
            final_state=last_state,
            raw_responses=raw_responses,
            attempt_traces=attempt_traces,
        )

    def _plan_stepwise(self, scrambled_state: CubeState, started: float) -> PlanResult:
        """Closed-loop visual stepwise planning (auto-dispatches deep scrambles to 4-phase subgroup mode)."""
        engine = _SubgroupPhaseEngine.get()
        if not engine.is_shallow_within_4(scrambled_state.to_facelet_string()):
            return self._plan_four_phase(scrambled_state, started, engine)

        verbose = self._transport == self._http_chat_completion
        max_calls = max(1, self.config.max_stepwise_calls)
        max_depth = max(1, self.config.stepwise_branch_depth)

        cur_state = scrambled_state.copy()
        path_moves: list[str] = []
        path_reasonings: list[str] = []
        visited_on_branch: set[str] = {scrambled_state.to_facelet_string()}
        rejected_at_state: dict[str, list[str]] = {}
        raw_responses: list[str] = []
        attempt_traces: list[LLMAttemptTrace] = []
        prev_t_end = started

        for call_idx in range(1, max_calls + 1):
            cur_facelet = cur_state.to_facelet_string()
            banned = rejected_at_state.get(cur_facelet, [])
            img_b64 = (
                render_cube_prompt_png_base64(cur_state)
                if self.config.use_multimodal
                else ""
            )

            fwd_table = _format_one_step_forward_table(cur_state)
            extra_notes = [fwd_table, "", STEPWISE_PROMPT_INSTRUCTION]
            if path_moves:
                extra_notes.append(
                    f"Moves already applied so far ({len(path_moves)}/{max_depth}): {' '.join(path_moves)}"
                )
            if banned:
                extra_notes.append(
                    f"FORBIDDEN moves from this exact state (already tested and failed to solve within {max_depth} steps—do NOT pick these): {banned}"
                )
            step_feedback = "\n".join(extra_notes)

            t0 = time.monotonic()
            start_utc = dt.datetime.now(dt.timezone.utc).strftime("%H:%M:%S.%f")[:-3]
            gap_s = t0 - prev_t_end
            if verbose:
                get_logger("r2").info(
                    f"[LLM Stepwise {call_idx}/{max_calls}] {start_utc} (prep_gap={gap_s:.3f}s) | "
                    f"depth={len(path_moves)}/{max_depth} banned={banned} querying {self.config.model}...",
                    flush=True,
                )

            if self.config.use_multimodal:
                prompt_text = (
                    f"{SYSTEM_PROMPT}\n\n"
                    f"Current Rubik's Cube unfolded net:\n```\n{cur_state.to_pretty_net()}\n```\n"
                    f"URFDLB 54-char string: {cur_facelet}\n\n"
                    f"{step_feedback}"
                )
                messages: list[dict[str, Any]] = [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{img_b64}"
                                },
                            },
                            {"type": "text", "text": prompt_text},
                        ],
                    }
                ]
            else:
                prompt_text = (
                    f"Current Rubik's Cube unfolded net:\n```\n{cur_state.to_pretty_net()}\n```\n"
                    f"URFDLB 54-char string: {cur_facelet}\n\n"
                    f"{step_feedback}"
                )
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt_text},
                ]

            resp = self._transport(messages, self.config)
            t1 = time.monotonic()
            end_utc = dt.datetime.now(dt.timezone.utc).strftime("%H:%M:%S.%f")[:-3]
            call_elapsed = t1 - t0
            step_interval = t1 - prev_t_end
            cum_elapsed = t1 - started
            prev_t_end = t1
            if isinstance(resp, dict):
                raw_content = str(resp.get("content", ""))
                reasoning_content = str(resp.get("reasoning_content", ""))
                finish_reason = str(resp.get("finish_reason", ""))
                model_returned = str(resp.get("model", self.config.model))
                usage = dict(resp.get("usage") or {})
            else:
                raw_content = str(resp)
                reasoning_content = ""
                finish_reason = "stop"
                model_returned = self.config.model
                usage = {}

            raw_responses.append(raw_content)
            trace = LLMAttemptTrace(
                attempt=call_idx,
                elapsed_s=call_elapsed,
                prompt_text=prompt_text,
                has_image=bool(img_b64),
                phase_label=f"Shallow Step {len(path_moves) + 1}",
                start_utc=start_utc,
                end_utc=end_utc,
                gap_since_prev_s=round(gap_s, 4),
                step_interval_s=round(step_interval, 3),
                cumulative_elapsed_s=round(cum_elapsed, 3),
                image_png_b64=img_b64 if call_idx == 1 else "",
                model_returned=model_returned,
                finish_reason=finish_reason,
                reasoning_content=reasoning_content,
                raw_content=raw_content,
                usage=usage,
            )

            parse_source = raw_content if raw_content.strip() else reasoning_content
            try:
                reasoning, moves = parse_llm_moves(parse_source)
            except ValueError as err:
                err_msg = str(err)
                trace.parse_error = err_msg
                attempt_traces.append(trace)
                if verbose:
                    get_logger("r2").info(
                        f"[LLM Stepwise {call_idx}/{max_calls}] {call_elapsed:.1f}s | PARSE ERROR: {err_msg[:140]}",
                        flush=True,
                    )
                continue

            if not moves:
                trace.parse_error = "Empty move list returned on unsolved state."
                attempt_traces.append(trace)
                continue

            # Check if any prefix of `moves` already solves `cur_state`!
            probe = cur_state.copy()
            solved_prefix: Optional[list[str]] = None
            for k_idx, mv in enumerate(moves):
                probe.apply_move(mv)
                if probe.is_solved():
                    solved_prefix = moves[: k_idx + 1]
                    break

            if solved_prefix is not None:
                full_moves = _simplify_move_list(path_moves + solved_prefix)
                path_reasonings.append(f"Step {len(path_moves) + 1}: {reasoning}")
                trace.parsed_reasoning = reasoning
                trace.parsed_moves = list(solved_prefix)
                trace.post_facelet = probe.to_facelet_string()
                trace.post_pretty_net = probe.to_pretty_net()
                trace.verified_solved = True
                attempt_traces.append(trace)
                if verbose:
                    get_logger("r2").info(
                        f"[LLM Stepwise {call_idx}/{max_calls}] {call_elapsed:.1f}s | "
                        f"usage={usage} | SOLVED with {solved_prefix} -> full={full_moves}",
                        flush=True,
                    )
                return PlanResult(
                    solved=True,
                    moves=full_moves,
                    reasoning=" | ".join(path_reasonings),
                    attempts=call_idx,
                    elapsed_s=time.monotonic() - started,
                    final_state=probe,
                    raw_responses=raw_responses,
                    attempt_traces=attempt_traces,
                )

            # Take single next step `m0`
            m0 = moves[0]
            nxt = cur_state.copy()
            nxt.apply_move(m0)
            nxt_facelet = nxt.to_facelet_string()

            trace.parsed_reasoning = reasoning
            trace.parsed_moves = [m0]
            trace.post_facelet = nxt_facelet
            trace.post_pretty_net = nxt.to_pretty_net()
            trace.verified_solved = False

            if m0 in banned or nxt_facelet in visited_on_branch:
                rejected_at_state.setdefault(cur_facelet, [])
                if m0 not in rejected_at_state[cur_facelet]:
                    rejected_at_state[cur_facelet].append(m0)
                trace.feedback_for_next = f"Move {m0} revisited a seen state or was banned; retrying from same state."
                attempt_traces.append(trace)
                if verbose:
                    get_logger("r2").info(
                        f"[LLM Stepwise {call_idx}/{max_calls}] {call_elapsed:.1f}s | "
                        f"move {m0} rejected (cycle/banned), retrying...",
                        flush=True,
                    )
                continue

            path_moves.append(m0)
            path_reasonings.append(f"Step {len(path_moves)} ({m0}): {reasoning}")
            cur_state = nxt
            visited_on_branch.add(nxt_facelet)

            if len(path_moves) >= max_depth:
                # Reached branch depth without solving -> backtrack to root and ban root move
                root_fk = scrambled_state.to_facelet_string()
                bad_root = path_moves[0]
                rejected_at_state.setdefault(root_fk, [])
                if bad_root not in rejected_at_state[root_fk]:
                    rejected_at_state[root_fk].append(bad_root)
                trace.feedback_for_next = (
                    f"Branch {path_moves} reached depth {max_depth} without solving; "
                    f"backtracking to initial state and banning root move {bad_root}."
                )
                if verbose:
                    get_logger("r2").info(
                        f"[LLM Stepwise {call_idx}/{max_calls}] {call_elapsed:.1f}s | "
                        f"usage={usage} | move={m0} -> depth {max_depth} unreached, backtracking (ban root {bad_root})",
                        flush=True,
                    )
                cur_state = scrambled_state.copy()
                path_moves = []
                path_reasonings = []
                visited_on_branch = {root_fk}
            else:
                if verbose:
                    get_logger("r2").info(
                        f"[LLM Stepwise {call_idx}/{max_calls}] {call_elapsed:.1f}s | "
                        f"usage={usage} | accepted step move={m0} -> path={path_moves}",
                        flush=True,
                    )
            attempt_traces.append(trace)

        return PlanResult(
            solved=False,
            moves=path_moves,
            reasoning=" | ".join(path_reasonings),
            attempts=len(attempt_traces),
            elapsed_s=time.monotonic() - started,
            final_state=cur_state,
            raw_responses=raw_responses,
            attempt_traces=attempt_traces,
        )

    def _plan_four_phase(
        self,
        scrambled_state: CubeState,
        started: float,
        engine: _SubgroupPhaseEngine,
    ) -> PlanResult:
        """Closed-loop 4-phase subgroup VLM planning (``G0 -> G1 -> G2 -> G3 -> G4``) for deep scrambles."""
        verbose = self._transport == self._http_chat_completion
        max_calls = max(6, self.config.max_stepwise_calls)
        cur_state = scrambled_state.copy()
        path_moves: list[str] = []
        path_reasonings: list[str] = []
        raw_responses: list[str] = []
        attempt_traces: list[LLMAttemptTrace] = []
        retry_note = ""
        prev_t_end = started

        for call_idx in range(1, max_calls + 1):
            cur_facelet = cur_state.to_facelet_string()
            inv_before = engine.invariants(cur_facelet)
            phase_label, phase_block = engine.build_phase_prompt_block(cur_state)
            img_b64 = (
                render_cube_prompt_png_base64(cur_state)
                if self.config.use_multimodal
                else ""
            )

            extra_parts = [phase_block]
            if path_moves:
                extra_parts.append(
                    f"\nAccumulated moves from earlier phases ({len(path_moves)} moves): {' '.join(path_moves)}"
                )
            if retry_note:
                extra_parts.append(f"\nPrevious attempt feedback: {retry_note}")
            phase_prompt_body = "\n".join(extra_parts)

            t0 = time.monotonic()
            start_utc = dt.datetime.now(dt.timezone.utc).strftime("%H:%M:%S.%f")[:-3]
            gap_s = t0 - prev_t_end
            if verbose:
                get_logger("r2").info(
                    f"[LLM {phase_label} | Call {call_idx}/{max_calls}] {start_utc} "
                    f"(prep_gap={gap_s:.3f}s) querying {self.config.model}...",
                    flush=True,
                )

            if self.config.use_multimodal:
                prompt_text = (
                    f"{SYSTEM_PROMPT}\n\n"
                    f"Current Rubik's Cube unfolded net:\n```\n{cur_state.to_pretty_net()}\n```\n"
                    f"URFDLB 54-char string: {cur_facelet}\n\n"
                    f"{phase_prompt_body}"
                )
                messages: list[dict[str, Any]] = [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{img_b64}"
                                },
                            },
                            {"type": "text", "text": prompt_text},
                        ],
                    }
                ]
            else:
                prompt_text = (
                    f"Current Rubik's Cube unfolded net:\n```\n{cur_state.to_pretty_net()}\n```\n"
                    f"URFDLB 54-char string: {cur_facelet}\n\n"
                    f"{phase_prompt_body}"
                )
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt_text},
                ]

            resp = self._transport(messages, self.config)
            t1 = time.monotonic()
            end_utc = dt.datetime.now(dt.timezone.utc).strftime("%H:%M:%S.%f")[:-3]
            call_elapsed = t1 - t0
            step_interval = t1 - prev_t_end
            cum_elapsed = t1 - started
            prev_t_end = t1

            if isinstance(resp, dict):
                raw_content = str(resp.get("content", ""))
                reasoning_content = str(resp.get("reasoning_content", ""))
                finish_reason = str(resp.get("finish_reason", ""))
                model_returned = str(resp.get("model", self.config.model))
                usage = dict(resp.get("usage") or {})
            else:
                raw_content = str(resp)
                reasoning_content = ""
                finish_reason = "stop"
                model_returned = self.config.model
                usage = {}

            raw_responses.append(raw_content)
            trace = LLMAttemptTrace(
                attempt=call_idx,
                elapsed_s=call_elapsed,
                prompt_text=prompt_text,
                has_image=bool(img_b64),
                phase_label=phase_label,
                start_utc=start_utc,
                end_utc=end_utc,
                gap_since_prev_s=round(gap_s, 4),
                step_interval_s=round(step_interval, 3),
                cumulative_elapsed_s=round(cum_elapsed, 3),
                image_png_b64=img_b64 if call_idx == 1 else "",
                model_returned=model_returned,
                finish_reason=finish_reason,
                reasoning_content=reasoning_content,
                raw_content=raw_content,
                usage=usage,
            )

            parse_source = raw_content if raw_content.strip() else reasoning_content
            try:
                reasoning, moves = parse_llm_moves(parse_source)
            except ValueError as err:
                err_msg = str(err)
                trace.parse_error = err_msg
                retry_note = f"Invalid JSON/move format: {err_msg}"
                trace.feedback_for_next = retry_note
                attempt_traces.append(trace)
                continue

            if not moves:
                retry_note = "Empty move sequence returned on unsolved phase."
                trace.parse_error = retry_note
                trace.feedback_for_next = retry_note
                attempt_traces.append(trace)
                continue

            nxt_state = cur_state.copy()
            nxt_state.apply_moves(moves)
            nxt_facelet = nxt_state.to_facelet_string()
            inv_after = engine.invariants(nxt_facelet)

            trace.parsed_reasoning = reasoning
            trace.parsed_moves = list(moves)
            trace.post_facelet = nxt_facelet
            trace.post_pretty_net = nxt_state.to_pretty_net()
            trace.verified_solved = inv_after["solved"]

            progressed = (
                (not inv_before["in_G1"] and inv_after["in_G1"])
                or (
                    inv_before["in_G1"]
                    and not inv_before["in_G2"]
                    and inv_after["in_G2"]
                )
                or (
                    inv_before["in_G2"]
                    and not inv_before["in_G3"]
                    and inv_after["in_G3"]
                )
                or inv_after["solved"]
            )
            if not progressed:
                retry_note = (
                    f"Moves {moves} did NOT reach the target subgroup invariant "
                    f"(resulting flags: {inv_after}). Pick an option from the table that achieves the target subgroup."
                )
                trace.feedback_for_next = retry_note
                attempt_traces.append(trace)
                if verbose:
                    get_logger("r2").info(
                        f"[LLM {phase_label} | Call {call_idx}] {end_utc} | llm_dt={call_elapsed:.2f}s "
                        f"(interval={step_interval:.2f}s) | DID NOT ADVANCE ({inv_after}), retrying...",
                        flush=True,
                    )
                continue

            retry_note = ""
            path_moves = _simplify_move_list(path_moves + moves)
            path_reasonings.append(f"{phase_label} ({' '.join(moves)}): {reasoning}")
            cur_state = nxt_state
            attempt_traces.append(trace)

            if verbose:
                get_logger("r2").info(
                    f"[LLM {phase_label} | Call {call_idx}] {start_utc}->{end_utc} | "
                    f"llm_dt={call_elapsed:.2f}s | prep_gap={gap_s:.3f}s | step_interval={step_interval:.2f}s | "
                    f"cum={cum_elapsed:.2f}s | usage={usage} | phase_moves={moves} -> total_moves={len(path_moves)} | "
                    f"solved={inv_after['solved']}",
                    flush=True,
                )

            if inv_after["solved"]:
                return PlanResult(
                    solved=True,
                    moves=path_moves,
                    reasoning=" | ".join(path_reasonings),
                    attempts=call_idx,
                    elapsed_s=time.monotonic() - started,
                    final_state=cur_state,
                    raw_responses=raw_responses,
                    attempt_traces=attempt_traces,
                )

        return PlanResult(
            solved=False,
            moves=path_moves,
            reasoning=" | ".join(path_reasonings),
            attempts=len(attempt_traces),
            elapsed_s=time.monotonic() - started,
            final_state=cur_state,
            raw_responses=raw_responses,
            attempt_traces=attempt_traces,
        )
