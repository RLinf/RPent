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

"""Exact 3x3 Rubik's cube group state, Singmaster moves, and scrambler.

Coordinate convention (right-handed, matching the R2 robot's viewpoint):
  * ``F`` (Front, facing the robot): ``(-1, 0, 0)``, Green (``G``)
  * ``B`` (Back, away from the robot): ``(+1, 0, 0)``, Blue (``B``)
  * ``L`` (Left, robot's left): ``(0, +1, 0)``, Orange (``O``)
  * ``R`` (Right, robot's right): ``(0, -1, 0)``, Red (``R``)
  * ``U`` (Up): ``(0, 0, +1)``, White (``W``)
  * ``D`` (Down): ``(0, 0, -1)``, Yellow (``Y``)

Notice that ``n_F x n_R = (-1, 0, 0) x (0, -1, 0) = (0, 0, +1) = n_U``,
so standard Singmaster clockwise face turns (looking at a face from outside)
correspond strictly to a ``-pi/2`` rotation about the face's outward normal.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

__all__ = [
    "ALL_MOVES",
    "COLOR_TO_RGBA",
    "FACE_TO_COLOR",
    "SINGMASTER_FACE_NORMALS",
    "SINGMASTER_FACES",
    "CubeState",
    "invert_move",
    "invert_moves",
    "parse_moves",
]

SINGMASTER_FACES: tuple[str, ...] = ("U", "R", "F", "D", "L", "B")

SINGMASTER_FACE_NORMALS: dict[str, tuple[int, int, int]] = {
    "U": (0, 0, 1),
    "D": (0, 0, -1),
    "F": (-1, 0, 0),
    "B": (1, 0, 0),
    "L": (0, 1, 0),
    "R": (0, -1, 0),
}

FACE_TO_COLOR: dict[str, str] = {
    "U": "W",
    "D": "Y",
    "F": "G",
    "B": "B",
    "L": "O",
    "R": "R",
}

COLOR_TO_RGBA: dict[str, tuple[float, float, float, float]] = {
    "W": (0.95, 0.95, 0.95, 1.0),
    "Y": (1.0, 0.85, 0.0, 1.0),
    "G": (0.0, 0.62, 0.38, 1.0),
    "B": (0.0, 0.27, 0.68, 1.0),
    "O": (1.0, 0.35, 0.0, 1.0),
    "R": (0.72, 0.07, 0.2, 1.0),
}

ALL_MOVES: tuple[str, ...] = tuple(
    f"{face}{suffix}" for face in SINGMASTER_FACES for suffix in ("", "'", "2")
)

# For each face, (row_dir_down, col_dir_right) in 3D coordinates when viewing the
# face from outside in the standard unfolded URFDLB net (with U on top of F,
# and D below F).
_NET_BASES: dict[str, tuple[tuple[int, int, int], tuple[int, int, int]]] = {
    "U": ((-1, 0, 0), (0, -1, 0)),  # top=B(+x), bottom=F(-x), left=L(+y), right=R(-y)
    "R": ((0, 0, -1), (1, 0, 0)),  # top=U(+z), bottom=D(-z), left=F(-x), right=B(+x)
    "F": ((0, 0, -1), (0, -1, 0)),  # top=U(+z), bottom=D(-z), left=L(+y), right=R(-y)
    "D": ((1, 0, 0), (0, -1, 0)),  # top=F(-x), bottom=B(+x), left=L(+y), right=R(-y)
    "L": ((0, 0, -1), (-1, 0, 0)),  # top=U(+z), bottom=D(-z), left=B(+x), right=F(-x)
    "B": ((0, 0, -1), (0, 1, 0)),  # top=U(+z), bottom=D(-z), left=R(-y), right=L(+y)
}

_AXIS_STEPS: dict[str, int] = {"": -1, "'": 1, "2": 2}


def _rot90_int(
    vec: tuple[int, int, int], axis: tuple[int, int, int], k: int
) -> tuple[int, int, int]:
    """Rotate integer 3-vector ``vec`` by ``k * 90 deg`` (right-hand rule) about ``axis``."""
    v = np.array(vec, dtype=np.int64)
    a = np.array(axis, dtype=np.int64)
    k = k % 4
    for _ in range(k):
        v = np.cross(a, v) + a * int(np.dot(a, v))
    return (int(v[0]), int(v[1]), int(v[2]))


def parse_moves(seq: str | Sequence[str]) -> list[str]:
    """Parse a space-separated Singmaster move string or sequence into canonical tokens."""
    tokens = seq.split() if isinstance(seq, str) else list(seq)
    parsed: list[str] = []
    for raw in tokens:
        tok = raw.strip()
        if not tok:
            continue
        tok = tok[0].upper() + tok[1:]
        if tok not in ALL_MOVES:
            raise ValueError(f"Unsupported Singmaster move: {raw!r}.")
        parsed.append(tok)
    return parsed


def invert_move(move: str) -> str:
    """Return the inverse of a single Singmaster move."""
    move = parse_moves([move])[0]
    if move.endswith("'"):
        return move[0]
    if move.endswith("2"):
        return move
    return f"{move}'"


def invert_moves(moves: Sequence[str] | str) -> list[str]:
    """Return the inverse sequence of Singmaster moves."""
    return [invert_move(m) for m in reversed(parse_moves(moves))]


@dataclass
class Cubie:
    """One of the 26 cubies in integer cube coordinates ``{-1, 0, 1}^3 \\ {0}``."""

    pos: tuple[int, int, int]
    stickers: dict[tuple[int, int, int], str]


class CubeState:
    """Exact 3x3 Rubik's cube state tracked by 3D cubie positions and sticker normals."""

    def __init__(self, cubies: list[Cubie] | None = None) -> None:
        if cubies is not None:
            self.cubies = cubies
            return
        self.cubies = []
        for x in (-1, 0, 1):
            for y in (-1, 0, 1):
                for z in (-1, 0, 1):
                    if x == 0 and y == 0 and z == 0:
                        continue
                    stickers: dict[tuple[int, int, int], str] = {}
                    for face, normal in SINGMASTER_FACE_NORMALS.items():
                        axis = int(np.argmax(np.abs(normal)))
                        sign = normal[axis]
                        if (x, y, z)[axis] == sign:
                            stickers[normal] = FACE_TO_COLOR[face]
                    self.cubies.append(Cubie(pos=(x, y, z), stickers=stickers))

    def copy(self) -> CubeState:
        """Return a deep copy of this cube state."""
        return CubeState(
            [Cubie(pos=c.pos, stickers=dict(c.stickers)) for c in self.cubies]
        )

    def apply_move(self, move: str) -> None:
        """Apply one Singmaster move (``U/R/F/D/L/B`` with optional ``'`` or ``2``)."""
        tok = parse_moves([move])[0]
        face = tok[0]
        suffix = tok[1:]
        normal = SINGMASTER_FACE_NORMALS[face]
        axis = int(np.argmax(np.abs(normal)))
        layer_val = normal[axis]
        k = _AXIS_STEPS[suffix]
        for cubie in self.cubies:
            if cubie.pos[axis] == layer_val:
                cubie.pos = _rot90_int(cubie.pos, normal, k)
                cubie.stickers = {
                    _rot90_int(n, normal, k): color
                    for n, color in cubie.stickers.items()
                }

    def apply_moves(self, moves: Iterable[str] | str) -> None:
        """Apply a sequence of Singmaster moves in order."""
        for m in parse_moves(moves if isinstance(moves, str) else list(moves)):
            self.apply_move(m)

    def rotate_whole_cube(self, axis: tuple[int, int, int], k: int) -> None:
        """Rotate all 26 cubies together by ``k * 90 deg`` about ``axis``."""
        for cubie in self.cubies:
            cubie.pos = _rot90_int(cubie.pos, axis, k)
            cubie.stickers = {
                _rot90_int(n, axis, k): color for n, color in cubie.stickers.items()
            }

    def is_solved(self) -> bool:
        """Return whether each of the 6 faces has uniform sticker color."""
        for normal in SINGMASTER_FACE_NORMALS.values():
            axis = int(np.argmax(np.abs(normal)))
            sign = normal[axis]
            colors = {c.stickers[normal] for c in self.cubies if c.pos[axis] == sign}
            if len(colors) != 1:
                return False
        return True

    def face_grid(self, face: str) -> list[list[str]]:
        """Return the 3x3 color matrix of ``face`` in standard net orientation."""
        normal = SINGMASTER_FACE_NORMALS[face]
        row_dir, col_dir = _NET_BASES[face]
        lookup = {
            c.pos: c.stickers[normal] for c in self.cubies if normal in c.stickers
        }
        grid: list[list[str]] = []
        for r in (-1, 0, 1):
            row_colors: list[str] = []
            for col in (-1, 0, 1):
                pos = (
                    normal[0] + r * row_dir[0] + col * col_dir[0],
                    normal[1] + r * row_dir[1] + col * col_dir[1],
                    normal[2] + r * row_dir[2] + col * col_dir[2],
                )
                row_colors.append(lookup[pos])
            grid.append(row_colors)
        return grid

    def to_facelet_string(self) -> str:
        """Return the 54-character ``URFDLB`` color string (``W/R/G/Y/O/B``)."""
        chars: list[str] = []
        for face in SINGMASTER_FACES:
            for row in self.face_grid(face):
                chars.extend(row)
        return "".join(chars)

    def to_pretty_net(self) -> str:
        """Return a human/LLM-readable 2D unfolded cube diagram."""
        grids = {face: self.face_grid(face) for face in SINGMASTER_FACES}

        def fmt_row(row: Sequence[str]) -> str:
            return " ".join(row)

        lines: list[str] = []
        pad = "        "
        lines.append(f"{pad}[U]")
        for r in range(3):
            lines.append(f"{pad}{fmt_row(grids['U'][r])}")
        lines.append("[L]     [F]     [R]     [B]")
        for r in range(3):
            lines.append(
                f"{fmt_row(grids['L'][r])}   "
                f"{fmt_row(grids['F'][r])}   "
                f"{fmt_row(grids['R'][r])}   "
                f"{fmt_row(grids['B'][r])}"
            )
        lines.append(f"{pad}[D]")
        for r in range(3):
            lines.append(f"{pad}{fmt_row(grids['D'][r])}")
        return "\n".join(lines)

    def sticker_slots(
        self,
    ) -> list[tuple[tuple[int, int, int], tuple[int, int, int], str]]:
        """Return all 54 ``(cubie_pos, outward_normal, color)`` triples in deterministic order."""
        slots: list[tuple[tuple[int, int, int], tuple[int, int, int], str]] = []
        for cubie in self.cubies:
            for normal, color in sorted(cubie.stickers.items()):
                slots.append((cubie.pos, normal, color))
        return slots

    @classmethod
    def random_scramble(
        cls, num_steps: int, seed: int | None = None, allow_half_turns: bool = True
    ) -> tuple[CubeState, list[str]]:
        """Generate a non-redundant random scramble of ``num_steps`` moves."""
        if num_steps < 0:
            raise ValueError(f"num_steps must be non-negative, got {num_steps}.")
        rng = random.Random(seed)
        suffixes = ("", "'", "2") if allow_half_turns else ("", "'")
        opposite = {"U": "D", "D": "U", "F": "B", "B": "F", "L": "R", "R": "L"}
        moves: list[str] = []
        last_face: str | None = None
        prev_face: str | None = None
        for _ in range(num_steps):
            candidates = []
            for face in SINGMASTER_FACES:
                if face == last_face:
                    continue
                if prev_face == face and last_face == opposite[face]:
                    continue
                candidates.append(face)
            face = rng.choice(candidates)
            suffix = rng.choice(suffixes)
            moves.append(f"{face}{suffix}")
            prev_face, last_face = last_face, face
        state = cls()
        state.apply_moves(moves)
        return state, moves
