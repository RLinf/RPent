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

"""Check what SAM3 segments in the SO-101 wrist view, before building on it.

Segments each text prompt in one wrist frame (a file, or the live frame from
the env server) and writes one overlay per prompt plus the masked policy
image, so the quality can be judged by eye. Run by hand with the SAM3 server
reachable on 18202; pytest does not collect it::

    python -m tests.e2e_tests.so101.sam3_probe --prompt "red marker" \\
        --prompt "white box" --prompt "white robot gripper"

Name the gripper too: it is in every training frame, so it must stay visible.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import numpy as np

COLORS = ((255, 64, 64), (64, 160, 255), (64, 220, 96), (255, 200, 40))


def crop_to_policy(frame: np.ndarray) -> np.ndarray:
    """Centre-crop to a square, the region the 128x128 policy image comes from."""
    height, width = frame.shape[:2]
    side = min(height, width)
    top, left = (height - side) // 2, (width - side) // 2
    return frame[top : top + side, left : left + side]


def keep_only(
    frame: np.ndarray, masks: Sequence[np.ndarray], fill: int | None
) -> np.ndarray:
    """Return the frame with everything outside the union of ``masks`` filled.

    ``fill`` of None uses the median colour of the pixels being removed, which
    is the table colour in practice; a fixed grey much darker than the table
    is a patch the policy never saw in training.
    """
    keep = np.zeros(frame.shape[:2], dtype=bool)
    for mask in masks:
        keep |= mask.astype(bool)
    if fill is None:
        removed = frame[~keep]
        colour = np.median(removed, axis=0) if len(removed) else 127
        out = np.empty_like(frame)
        out[:] = np.asarray(colour, dtype=frame.dtype)
    else:
        out = np.full_like(frame, fill)
    out[keep] = frame[keep]
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--image", help="RGB image file; default is the live frame")
    parser.add_argument("--env", default="http://127.0.0.1:18200")
    parser.add_argument("--sam3", default="http://127.0.0.1:18202")
    parser.add_argument("--prompt", action="append", default=[])
    parser.add_argument(
        "--keep-point",
        action="append",
        default=[],
        metavar="ROW,COL",
        help="pixel on a part to keep (the gripper jaws); repeatable",
    )
    parser.add_argument(
        "--hide",
        action="append",
        default=[],
        help="part to remove from what is kept, e.g. 'metal shaft'; repeatable",
    )
    parser.add_argument("--min-score", type=float, default=0.2)
    parser.add_argument(
        "--fill",
        type=int,
        default=None,
        help="grey level outside masks; default: table colour",
    )
    parser.add_argument("--out", default="logs/sam3_probe")
    args = parser.parse_args(argv)

    import imageio.v3 as iio

    from components.models.sam3.client import Sam3Client
    from rpent.utils.rpc.http_rpc import HttpRpcClient

    if args.image:
        frame = np.asarray(iio.imread(args.image))[..., :3]
    else:
        from robots.so101.env_client import SO101EnvClient

        env = SO101EnvClient(HttpRpcClient(args.env), reset_on_connect=False)
        # The server keeps native frames as BGR.
        frame = np.asarray(env.get_raw_frames()["wrist_1"])[..., ::-1].copy()

    directory = Path(args.out) / datetime.now().strftime("%Y%m%d-%H%M%S")
    directory.mkdir(parents=True, exist_ok=False)
    iio.imwrite(directory / "frame.png", frame)
    client = Sam3Client(HttpRpcClient(args.sam3))

    if not args.prompt and not args.keep_point:
        parser.error("give at least one --prompt or --keep-point")
    masks: list[np.ndarray] = []
    overlay = frame.astype(np.float32)
    for index, prompt in enumerate(args.prompt):
        started = time.monotonic()
        result = client.segment(frame, text_prompt=prompt, min_score=args.min_score)
        seconds = time.monotonic() - started
        if not result.found:
            print(f"{prompt!r}: not found ({result.reason})  {seconds:.1f}s")
            continue
        mask = np.asarray(result.mask).astype(bool)
        area = mask.mean() * 100
        print(
            f"{prompt!r}: score {result.score:.2f}  area {area:.1f}%  "
            f"box {[round(v) for v in result.box]}  {seconds:.1f}s"
        )
        masks.append(mask)
        colour = np.array(COLORS[index % len(COLORS)], dtype=np.float32)
        overlay[mask] = 0.45 * overlay[mask] + 0.55 * colour
    for text in args.keep_point:
        row, col = (int(value) for value in text.split(","))
        result = client.segment(frame, point=[row, col], min_score=args.min_score)
        if not result.found:
            print(f"point {text}: not found ({result.reason})")
            continue
        mask = np.asarray(result.mask).astype(bool)
        print(f"point {text}: score {result.score:.2f}  area {mask.mean() * 100:.1f}%")
        masks.append(mask)
        overlay[mask] = 0.45 * overlay[mask] + 0.55 * np.array(
            COLORS[len(masks) % len(COLORS)], dtype=np.float32
        )
    for prompt in args.hide:
        result = client.segment(frame, text_prompt=prompt, min_score=args.min_score)
        if not result.found:
            print(f"hide {prompt!r}: not found ({result.reason})")
            continue
        hidden = np.asarray(result.mask).astype(bool)
        print(
            f"hide {prompt!r}: score {result.score:.2f}  area {hidden.mean() * 100:.1f}%"
        )
        masks = [mask & ~hidden for mask in masks]
    iio.imwrite(directory / "overlay.png", overlay.astype(np.uint8))
    if masks:
        masked = keep_only(frame, masks, args.fill)
        iio.imwrite(directory / "masked.png", masked)
        iio.imwrite(directory / "masked_policy_crop.png", crop_to_policy(masked))
    print(f"output: {directory}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
