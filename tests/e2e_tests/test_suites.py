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

"""Generic pytest entrypoint for declarative GPU E2E suites."""

from __future__ import annotations

import json
import os
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rpent.session.base import EnvState
from tests.e2e_tests.runner import (
    publish_check,
    run_case,
    run_sidecar,
    selected_cuda_ordinals,
)
from tests.e2e_tests.suite import load_suite, resolve_case


def _check_recorded_rgbd(output_dir: Path, tool_args: dict[str, Any]) -> None:
    """Compare the two tool results with the pinned RoboTwin camera artifacts."""
    (trajectory,) = output_dir.glob("trajectories/*/planners.jsonl")
    results = {}
    with trajectory.open() as records:
        for line in records:
            for call in json.loads(line)["tool_calls"]:
                if call["name"] in {"back_project", "segment"}:
                    results[call["name"]] = call["raw_result"]["data"]["data"]

    projected, segmented = results["back_project"], results["segment"]
    camera, step = tool_args["segment"]["camera"], tool_args["segment"]["step"]
    assert projected["camera"] == segmented["camera"] == camera
    assert projected["step"] == segmented["source_step"] == step
    assert projected["world_frame_id"] == segmented["world_frame_id"]
    state = EnvState(output_dir)
    world = state.load(f"{camera}_world_xyz.npy", step=step)
    depth = state.load(f"{camera}_depth.npy", step=step)
    point = tool_args["segment"]["point"]
    assert list(world.shape[:2]) == tool_args["segment"]["image_shape"]
    assert projected["points_rc"] == [point] and segmented["point"] == point
    xyz = world[tuple(point)]
    assert np.isfinite(xyz).all() and depth[tuple(point)] > 0
    np.testing.assert_allclose(projected["samples_xyz"], [xyz], rtol=1e-6)
    assert segmented["found"], segmented.get("reason")
    mask = state.load(segmented["mask_artifact"], step=step)
    assert mask.dtype == np.bool_ and mask.shape == world.shape[:2]
    assert mask[tuple(point)]
    valid = mask & np.isfinite(world).all(axis=-1) & np.isfinite(depth) & (depth > 0)
    assert valid.sum() == segmented["n_valid"] >= 10
    np.testing.assert_allclose(segmented["world_xyz"], np.median(world[valid], axis=0))


def _selected_cases() -> list[Any]:
    suite_name = os.environ.get("RPENT_E2E_SUITE", "").strip()
    if not suite_name:
        return []
    suite = load_suite(suite_name)
    case_filter = os.environ.get("RPENT_E2E_CASE", "").strip()
    cases = suite["cases"]
    if case_filter:
        cases = [c for c in cases if c["name"] == case_filter]
        if not cases:
            available = ", ".join(c["name"] for c in suite["cases"])
            raise ValueError(
                f"Unknown case {case_filter!r} in suite {suite_name!r}; "
                f"available: {available or 'none'}"
            )
    return [
        pytest.param(suite, case, id=f"{suite_name}:{case['name']}") for case in cases
    ]


@pytest.mark.parametrize(("suite", "case"), _selected_cases())
def test_suite_case(
    suite: dict[str, Any],
    case: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    output_root = Path(os.environ.get("RPENT_E2E_OUTPUT_DIR", str(tmp_path)))
    case_output = output_root / case["name"]
    gpus = [str(g) for g in selected_cuda_ordinals()]
    resolved = resolve_case(suite, case, output_dir=case_output, gpu=gpus[0], gpus=gpus)
    if resolved["missing"]:
        pytest.skip("; ".join(resolved["missing"]))

    sidecar = resolved["sidecar"]
    sidecar_ctx = (
        run_sidecar(sidecar, output_dir=case_output)
        if sidecar is not None
        else nullcontext("")
    )
    with sidecar_ctx as sidecar_endpoint:
        robot_argv = [
            arg.replace("{sidecar_endpoint}", sidecar_endpoint)
            for arg in resolved["args"]
        ]
        for key, value in resolved["env"].items():
            resolved_val = value.replace("{sidecar_endpoint}", sidecar_endpoint)
            if (
                resolved_val.startswith(f"{case_output}/")
                and not Path(resolved_val).suffix
            ):
                Path(resolved_val).mkdir(parents=True, exist_ok=True)
            monkeypatch.setenv(key, resolved_val)

        result = run_case(
            robot=resolved["robot"],
            robot_argv=robot_argv,
            output_dir=case_output,
            python=resolved["python"],
            action_tool=resolved["action_tool"],
            action_count_field=resolved["action_count_field"],
            tool_args=resolved["tool_args"],
            skip_tools=resolved["skip_tools"],
            require_post_action_image=resolved["require_post_action_image"],
        )
    assert result["status"] == "passed"
    if case.get("check_recorded_rgbd"):
        _check_recorded_rgbd(case_output, resolved["tool_args"])
    publish_check(f"{suite['suite']}_{case['name']}", result)
