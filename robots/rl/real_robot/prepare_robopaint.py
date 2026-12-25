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

"""Write a single-reference manifest for a RoboPaint smoke run."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

from PIL import Image

from robots.rl.envs.robopaint import CANVAS_SIZE, MAX_STEPS_PER_ATTEMPT


def main() -> None:
    """Write one JSONL task from an existing image under the shared dataset root."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument(
        "--reference",
        type=Path,
        required=True,
        help="Path relative to the dataset root",
    )
    parser.add_argument("--dataset-version", required=True)
    parser.add_argument("--task-name", default="robopaint_smoke")
    parser.add_argument("--goal", default="Reproduce the reference painting.")
    parser.add_argument("--seed", type=int, default=107)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=32)
    args = parser.parse_args()
    if not 1 <= args.max_steps <= MAX_STEPS_PER_ATTEMPT:
        parser.error(f"--max-steps must be between 1 and {MAX_STEPS_PER_ATTEMPT}")
    if (
        not args.dataset_version.strip()
        or not args.task_name.strip()
        or not args.goal.strip()
    ):
        parser.error("--dataset-version, --task-name, and --goal must be nonempty")
    if args.reference.is_absolute() or ".." in args.reference.parts:
        parser.error("--reference must be relative to the dataset root")
    try:
        root = args.dataset_root.resolve(strict=True)
        reference = (root / args.reference).resolve(strict=True)
        reference.relative_to(root)
        data = reference.read_bytes()
        with Image.open(io.BytesIO(data)) as image:
            if image.format != "PNG" or image.size != CANVAS_SIZE:
                raise ValueError(
                    f"expected a {CANVAS_SIZE[0]}x{CANVAS_SIZE[1]} PNG, found {image.size} {image.format}"
                )
            image.load()
        task = {
            "environment": "robopaint",
            "task_name": args.task_name,
            "goal": args.goal,
            "seed": args.seed,
            "dataset_version": args.dataset_version,
            "reference_image": args.reference.as_posix(),
            "reference_sha256": hashlib.sha256(data).hexdigest(),
            "max_steps_per_attempt": args.max_steps,
        }
        args.output_dir.mkdir(parents=True, exist_ok=True)
        output = args.output_dir / "robopaint-smoke.jsonl"
        payload = (json.dumps(task, ensure_ascii=False) + "\n").encode("utf-8")
        try:
            with output.open("xb") as stream:
                stream.write(payload)
        except FileExistsError:
            if output.read_bytes() != payload:
                raise
    except (OSError, RuntimeError, ValueError, Image.DecompressionBombError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
