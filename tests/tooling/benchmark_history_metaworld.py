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

"""Compare native MetaWorld reach success with a history-dependent scripted model.

Run with the robot-metaworld environment:
    python -m tests.tooling.benchmark_history_metaworld NEW_OUTPUT_DIR
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
from PIL import Image
from pydantic_ai.messages import (
    BinaryContent,
    ModelResponse,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from rpent.cli.main import main


def _reach(messages: list[Any], info: AgentInfo) -> ModelResponse:
    parts = next(p.content for p in messages[-1].parts if isinstance(p, UserPromptPart))
    records = [
        json.loads(line)
        for part in parts
        if isinstance(part, str)
        for line in part.splitlines()
        if line.startswith("{")
    ]
    current = records[-1]
    if current["turn"] == 1:
        image = next(p for p in parts if isinstance(p, BinaryContent))
        rgb = np.asarray(Image.open(io.BytesIO(image.data)))
        red, green, blue = rgb.transpose(2, 0, 1)
        marker = np.argwhere((red > 215) & (green < 15) & (blue < 15))
        if not marker.size:
            raise ValueError("Expected a visible red reach marker")
        selection = {
            "image_shape": list(red.shape),
            "points_rc": [np.median(marker, axis=0).astype(int).tolist()],
        }
        code = f"robo.back_project(camera='primary', selection={selection})"
    elif current["observation"]["terminated"]:
        code = "robo.finish(status='success', summary='Reached the marker')"
    else:
        # Recover the first measurement from history, including after compaction.
        first = records[0]
        calls = first["actions"] if "actions" in first else first["act_feedback"]
        if calls[0]["act"]["primitive"] != "back_project":
            raise ValueError("The prompt lost the original back_project measurement")
        x, y, z = calls[0]["result"]["samples_xyz"][0]
        # Aim the fingers at the marker with short moves to span several turns.
        code = f"robo.move_to(target_xyz={[x, y, z + 0.04]}, gripper=-1.0, max_steps=3)"
    return ModelResponse(parts=[ToolCallPart(tool_name="python", args={"code": code})])


def _episode(output: Path, strategy: str, seed: int) -> bool:
    args = [
        "rpent",
        "--robot=metaworld",
        "--task=reach-v3",
        f"--seed={seed}",
        "--planner=api",
        "--model=scripted-reach",
        "--policy-mode=code",
        f"--context-strategy={strategy}",
        "--max-turns=20",
        "--max-episode-steps=100",
        "--context-window=16384",
        f"--output-dir={output}",
    ]
    with (
        patch.object(sys, "argv", args),
        patch("rpent.planner.base.build_api_model", return_value=FunctionModel(_reach)),
    ):
        if main() != 0:
            raise RuntimeError(f"Episode failed to run in {output}")
    result = json.loads((output / "result.json").read_text())
    if not result["environment_result_available"] or result["agent_error_present"]:
        raise RuntimeError(f"Missing valid simulator verdict in {output}")
    return result["success"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    root = parser.parse_args().output
    root.mkdir(parents=True)
    seeds = range(10)
    successes = {}
    for strategy in ("reconstructed_history", "adaptive_history"):
        wins = {
            seed
            for seed in seeds
            if _episode(root / strategy / str(seed), strategy, seed)
        }
        successes[strategy] = wins
        print(
            f"{strategy}: {len(wins)}/{len(seeds)} ({len(wins) / len(seeds):.0%}), successful seeds {sorted(wins)}"
        )
    if not successes["reconstructed_history"]:
        raise SystemExit("No baseline successes to check for regression")
    lost = successes["reconstructed_history"] - successes["adaptive_history"]
    if lost:
        raise SystemExit(f"Lost baseline successes on seeds {sorted(lost)}")
