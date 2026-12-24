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

"""Offline CPU contract tests for the RPent Robbyant R2 integration."""

from __future__ import annotations

import argparse
import contextlib
import json
import threading
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import Mock

import pytest

from robots.r2 import get_robot_spec, get_toolkit
from robots.r2 import robot_spec as r2_robot_spec
from robots.r2.contracts import env_runtime_contract
from robots.r2.cube_state import invert_moves
from robots.r2.env_client import R2EnvClient
from robots.r2.env_server import R2CubeService, R2EnvFacade
from robots.r2.evaluation import finalize_run
from rpent.dashboard.events import NullDashboardEventSink
from rpent.evaluation import RunFinalizationContext
from rpent.robots import enumerate_robots
from rpent.utils.rpc.http_rpc import HttpRpcClient, HttpRpcServer


@contextlib.contextmanager
def _running_http_r2_server(service: R2CubeService) -> Iterator[str]:
    facade = R2EnvFacade(service)
    server = HttpRpcServer(("127.0.0.1", 0), facade._dispatch)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    try:
        yield f"http://{host}:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)
        facade.close()


def test_r2_is_discoverable_and_renders_prompts(tmp_path: Path) -> None:
    assert "r2" in enumerate_robots()
    spec = get_robot_spec()
    assert spec.name == "r2"
    assert spec.is_real_robot is True
    assert spec.supports_exploration is True
    assert spec.supports_no_am is True

    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=str(tmp_path / "out"))
    parser.add_argument("--explore", action="store_true")
    parser.add_argument("--memory-profile", default=None)
    parser.add_argument("--memory-dir", default=str(tmp_path / "mem"))
    spec.add_cli_args(parser, use_dashboard=False)
    args = parser.parse_args(
        ["--task", "solve_held", "--scramble-steps", "3", "--seed", "7", "--dummy"]
    )
    cfg = spec.parse_config(args)
    assert cfg.recipe_tag == "r2_solve_held_k3_s7"
    assert cfg.task_desc["task"] == "solve_held"

    sys_text = spec.prompts.render("system", variables=cfg.prompt_vars)
    usr_text = spec.prompts.render("user", variables=cfg.prompt_vars)
    assert "{{" not in sys_text
    assert "{{" not in usr_text
    assert "apply_moves" in sys_text
    assert "compile_moves" in sys_text


def test_r2_validate_args_rejects_invalid_boundaries() -> None:
    spec = get_robot_spec()
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--explore", action="store_true")
    parser.add_argument("--memory-profile", default=None)
    parser.add_argument("--memory-dir", default=None)
    spec.add_cli_args(parser, use_dashboard=False)

    bad_steps = parser.parse_args(["--scramble-steps", "-1"])
    with pytest.raises(ValueError, match="--scramble-steps must be non-negative"):
        spec.validate_args(bad_steps)

    bad_moves = parser.parse_args(["--scramble-moves", "INVALID_MOVE"])
    with pytest.raises(ValueError, match="Unsupported Singmaster move"):
        spec.validate_args(bad_moves)


def test_r2_borrowed_endpoint_is_not_owned_and_failed_spawn_rolls_back(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    spec = get_robot_spec()
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=str(tmp_path))
    parser.add_argument("--explore", action="store_true")
    parser.add_argument("--memory-profile", default="local")
    parser.add_argument("--memory-dir", default=str(tmp_path / "mem"))
    spec.add_cli_args(parser, use_dashboard=False)

    service = R2CubeService(
        task="solve_held", seed=42, scramble_steps=2, pose_source="encoder", dummy=True
    )
    with _running_http_r2_server(service) as endpoint:
        args = parser.parse_args(
            [
                "--task",
                "solve_held",
                "--seed",
                "42",
                "--scramble-steps",
                "2",
                "--pose-source",
                "encoder",
                "--dummy",
                "--env-endpoint",
                endpoint,
            ]
        )
        daemons, runtime_kwargs = spec.init_runtime(
            args, tmp_path, NullDashboardEventSink(), None
        )
        assert daemons == []
        assert isinstance(runtime_kwargs["env"], R2EnvClient)
        runtime_kwargs["env"]._client.close()

    stopped: list[bool] = []
    fake_daemon = Mock()
    fake_daemon.stop.side_effect = lambda: stopped.append(True)
    fake_rpc = Mock()
    monkeypatch.setattr(
        r2_robot_spec,
        "_spawn_env_server",
        lambda _args, _out: (fake_daemon, fake_rpc),
    )
    monkeypatch.setattr(
        "rpent.robots.runtime.wait_for_ready",
        Mock(side_effect=RuntimeError("boom")),
    )
    args_owned = parser.parse_args(["--dummy"])
    with pytest.raises(RuntimeError, match="wait / client connect failed"):
        spec.init_runtime(args_owned, tmp_path, NullDashboardEventSink(), None)
    assert stopped == [True]


def test_r2_http_rpc_loopback_and_finalize_run(tmp_path: Path) -> None:
    service = R2CubeService(
        task="solve_held",
        seed=11,
        scramble_steps=2,
        pose_source="encoder",
        dummy=True,
    )
    with _running_http_r2_server(service) as endpoint:
        rpc = HttpRpcClient(endpoint)
        try:
            expected = env_runtime_contract(
                task="solve_held",
                seed=11,
                scramble_steps=2,
                pose_source="encoder",
                dummy=True,
            )
            client = R2EnvClient(rpc, expected_meta=expected)
            obs0 = client.observe()
            assert obs0["terminated"] is False
            scramble = obs0["cube_state"]["scramble_moves"]
            assert len(scramble) == 2

            solution = " ".join(invert_moves(scramble))
            preview = client.compile_moves(solution)
            assert preview["preview_is_solved"] is True
            assert preview["num_compiled_ops"] >= 2

            applied = client.apply_moves(solution)
            assert applied["is_solved"] is True
            assert applied["terminated"] is True

            obs1 = client.observe()
            assert obs1["terminated"] is True
            assert client.request_stop() == {"stop_requested": True}
        finally:
            rpc.close()

    result_path = finalize_run(
        RunFinalizationContext(
            output_dir=tmp_path,
            robot_name="r2",
            task_desc={"task": "solve_held", "seed": 11},
            environment_success=False,
            agent_error=None,
            elapsed_s=1.25,
            planner="api",
            model="test-model",
            reasoning_effort="low",
            max_turns=20,
            planner_timeout_s=120,
            finish_result={"status": "success", "summary": "unverified claim"},
            stats={"tool_calls": 2},
        )
    )
    saved = json.loads(result_path.read_text(encoding="utf-8"))
    assert saved["eval_success"] is False
    assert saved["environment_success"] is False
    assert saved["planner_finish_status"] == "success"


def test_r2_toolkit_enforces_native_terminated_and_exports_recipe(
    tmp_path: Path,
) -> None:
    pytest.importorskip("pydantic_ai")
    service = R2CubeService(
        task="solve_held",
        seed=5,
        scramble_steps=2,
        pose_source="encoder",
        dummy=True,
    )
    with _running_http_r2_server(service) as endpoint:
        rpc = HttpRpcClient(endpoint)
        try:
            client = R2EnvClient(
                rpc,
                expected_meta=env_runtime_contract(
                    task="solve_held",
                    seed=5,
                    scramble_steps=2,
                    pose_source="encoder",
                    dummy=True,
                ),
            )
            spec = get_robot_spec()
            parser = argparse.ArgumentParser()
            parser.add_argument("--output-dir", default=str(tmp_path / "run"))
            parser.add_argument("--explore", action="store_true")
            parser.add_argument("--memory-profile", default="local")
            parser.add_argument("--memory-dir", default=str(tmp_path / "memory"))
            spec.add_cli_args(parser, use_dashboard=False)
            cfg = spec.parse_config(
                parser.parse_args(
                    [
                        "--task",
                        "solve_held",
                        "--seed",
                        "5",
                        "--scramble-steps",
                        "2",
                        "--pose-source",
                        "encoder",
                        "--dummy",
                    ]
                )
            )
            toolkit = get_toolkit(
                runtime_kwargs={"env": client},
                dashboard_events=NullDashboardEventSink(),
                config=cfg,
                state_output_dir=tmp_path / "run",
            )
            try:
                view0 = toolkit.execute_tool("view_env_state", {})
                assert view0.data["terminated"] is False
                assert "cube_net.png" in view0.data["artifacts"]

                refused = toolkit.execute_tool(
                    "finish", {"status": "success", "summary": "premature"}
                )
                assert "finish refused" in refused.data["error"]
                assert toolkit.solved() is False

                scramble = view0.data["state"]["cube_state"]["scramble_moves"]
                inv = " ".join(invert_moves(scramble))
                step_res = toolkit.execute_tool("apply_moves", {"moves": inv})
                assert step_res.data["terminated"] is True
                assert toolkit.solved() is True

                accepted = toolkit.execute_tool(
                    "finish", {"status": "success", "summary": "verified solve"}
                )
                assert accepted.data.get("error") is None

                recipe_file = toolkit.write_recipe(cfg.recipe_tag)
                assert recipe_file is not None and Path(recipe_file).is_file()
            finally:
                toolkit.close()
        finally:
            rpc.close()


def test_handoff_waits_for_enter_before_closing_left_gripper_and_keeps_canonical_centers() -> (
    None
):
    pytest.importorskip("pydantic_ai")
    from robots.r2.cube import R2CubeReal, R2CubeRealConfig
    from robots.r2.env_server import DummyR2Connection
    from robots.r2.tools import R2Primitives

    service = R2CubeService(
        task="handoff_and_solve",
        scramble_moves="B F",
        pose_source="encoder",
        dummy=True,
    )
    # Exercise the non-dummy physical scramble & Enter-confirmation path against DummyR2Connection.
    service.dummy = False
    service.connection = DummyR2Connection()
    service.cube = R2CubeReal(
        service.connection,
        R2CubeRealConfig(ik_restarts=8, settle_s=0.001, verify_grip=False),
    )

    events: list[tuple[str, float]] = []

    with _running_http_r2_server(service) as endpoint:
        rpc = HttpRpcClient(endpoint)
        try:
            client = R2EnvClient(
                rpc,
                expected_meta=env_runtime_contract(
                    task="handoff_and_solve",
                    seed=42,
                    scramble_steps=4,
                    pose_source="encoder",
                    dummy=False,
                ),
            )

            def _on_enter_prompt(msg: str) -> bool:
                assert "Enter" in msg
                # At the moment we wait for Enter, move_to_start has finished and left gripper MUST still be open (1.0).
                events.append(
                    ("prompt_before_grip", service.connection.gripper["left"])
                )
                return True

            primitives = R2Primitives(
                env=client,
                check_cancelled=lambda: None,
                no_prompt=False,
                confirm_handoff=_on_enter_prompt,
            )
            res = primitives.handoff_cube(move_start_first=True)
            assert events == [("prompt_before_grip", 1.0)]
            assert res.data["ok"] is True
            assert res.data["scramble_ops_executed"] > 0
            assert service.connection.gripper[service.cube.holder] == pytest.approx(
                service.connection.cube_opening
            )

            snap = client.observe(refresh_pose=False)
            facelets = snap["cube_state"]["facelet_string"]
            assert len(facelets) == 54
            assert [facelets[i * 9 + 4] for i in range(6)] == [
                "W",
                "R",
                "G",
                "Y",
                "O",
                "B",
            ]
            preview = client.compile_moves("F' B'")
            assert preview["preview_is_solved"] is True

            solved_res = client.apply_moves("F' B'")
            assert solved_res["is_solved"] is True
            assert solved_res["terminated"] is True
        finally:
            rpc.close()
