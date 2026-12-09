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

"""Single and nonconsecutive layouts through the official RoboDojo evaluator."""

import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

from tests.unit_tests.rpent.planner.offline_planner_server import (
    OFFLINE_MODEL_NAME,
    OfflinePlannerServer,
    ScriptedToolCall,
)

pytestmark = [
    pytest.mark.timeout(1800),
    pytest.mark.skipif(
        os.environ.get("RPENT_RUN_XPOLICYLAB_INTEGRATION", "").lower()
        not in {"1", "true", "yes"}
        or not os.environ.get("RPENT_XPOLICYLAB_ROOT")
        or not os.environ.get("RPENT_ROBODOJO_VLA_ENDPOINT"),
        reason="requires official runtime, a reserved GPU and a VPP2 endpoint",
    ),
]


@pytest.mark.parametrize("layouts", [(0,), (2, 7)], ids=["single", "multi"])
def test_official_episode(layouts, tmp_path):
    selection = ",".join(map(str, layouts))
    runtime = Path(os.environ["RPENT_XPOLICYLAB_ROOT"])
    output = (
        Path(os.environ.get("RPENT_E2E_OUTPUT_DIR", tmp_path))
        / f"xpolicylab-{selection}"
    )
    memory = output.parent / "offline-memory"
    memory.mkdir(parents=True, exist_ok=True)
    (memory / "MEMORY.md").write_text("# Integration check: no task memory\n")
    sequence = (
        ScriptedToolCall("view_env_state", {"step": -1}),
        ScriptedToolCall("set_gripper", {"arm": "left", "val": 0.5, "steps": 2}),
        ScriptedToolCall(
            "rotate_wrist", {"arm": "left", "delta_yaw_deg": 1, "substeps": 5}
        ),
        ScriptedToolCall(
            "vpp2_act", {"instruction": "Keep both hands above the table.", "chunks": 1}
        ),
        ScriptedToolCall("set_gripper", {"arm": "right", "val": 0.5, "steps": 2}),
        ScriptedToolCall("view_env_state", {"step": -1}),
        ScriptedToolCall(
            "finish",
            {"status": "stuck", "summary": "Bounded integration check completed."},
        ),
    )
    with OfflinePlannerServer(sequence * len(layouts)) as server:
        env = dict(
            os.environ,
            OPENAI_API_KEY=OFFLINE_MODEL_NAME,
            OPENAI_BASE_URL=server.base_url,
        )
        env.update(NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost")
        command = [
            sys.executable,
            "-m",
            "robots.robodojo.xpolicylab",
            "--runtime-root",
            str(runtime),
            "--task",
            "stack_blocks",
            "--seed",
            "1",
            "--layouts",
            selection,
            "--am-endpoint",
            os.environ["RPENT_ROBODOJO_VLA_ENDPOINT"],
            "--memory-dir",
            str(memory),
            "--output-dir",
            str(output),
            "--planner",
            "api",
            "--model",
            f"openai-chat:{OFFLINE_MODEL_NAME}",
            "--timeout",
            "600",
        ]
        process = subprocess.Popen(command, env=env)
        try:
            returncode = process.wait()
        except BaseException:
            process.terminate()
            try:
                process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            raise
        if returncode:
            raise subprocess.CalledProcessError(returncode, command)
        server.assert_complete()
    result = json.loads((output / "result-check.json").read_text())
    manifest = json.loads((output / "manifest.json").read_text())
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
    assert manifest["env_cuda_device"] == manifest["policy_cuda_device"] == gpu
    result_dir = Path(manifest["result_dir"])
    details = json.loads((result_dir / "_result.json").read_text())["details"]
    by_layout = {row["layout_id"]: row for row in details.values()}
    assert sorted(row["layout_id"] for row in details.values()) == list(layouts)
    assert sorted(row["layout"] for row in result["results"]) == list(layouts)
    inventory = runpy.run_path(str(runtime / "scripts/internal/summarize_result.py"))
    cameras, count = inventory["video_inventory"](str(result_dir))
    assert count == 3 * len(layouts)
    assert all(
        cameras[str(int(record))] == inventory["EXPECTED_CAMERAS"] for record in details
    )
    assert any(server.image_digests)
    for episode in result["results"]:
        layout = episode["layout"]
        assert episode["success"] == by_layout[layout]["success"]
        assert episode["score"] == pytest.approx(100 * by_layout[layout]["score"])
        assert (episode["task"], episode["seed"]) == ("stack_blocks", 1)
        assert episode["instruction"] and episode["step"] == 33
        path = output / "episodes" / f"stack_blocks_s1_l{layout}" / episode["attempt"]
        report = json.loads((path / "report.json").read_text())
        assert report["status"] == "completed"
        assert report["native_steps"] == report["history_steps"] == 33
        assert report["inference_count"] == 1
