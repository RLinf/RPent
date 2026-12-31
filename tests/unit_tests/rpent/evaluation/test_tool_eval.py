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

"""Replay bundle validation, report contents, and runtime ownership."""

import json
import math
from argparse import Namespace
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from rpent.components.env.client import BaseEnvClient
from rpent.evaluation import (
    CaseResult,
    EvalCase,
    EvalInfrastructureError,
    EvalRuntime,
    ReplayBundle,
    ReplayCaseExtras,
    ToolEvalSpec,
    export_replay_cases,
    load_replay_bundle,
    run_cases,
    run_tool_eval,
    summarize_report,
)
from rpent.robots import ReplaySpec, get_robot_spec
from rpent.session import EnvState, Payload
from rpent.tools import Toolkit, ToolValidationError
from rpent.utils.logging import get_output_dir, scoped_output_dir


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("schema_version", 2, "schema_version"),
        ("schema_version", True, "schema_version"),
        ("tool_name", "", "valid tool_name"),
        ("tool_name", "other", "tool_name must be 'demo'"),
        ("robot", None, "valid robot"),
        ("episodes", [], "'episodes' must be a JSON object"),
        ("cases", {}, "'cases' must be a JSON array"),
        ("cases", [None], "case must be a JSON object"),
        ("case_id", "", "valid case_id"),
        ("episode_id", "missing", "c1.*missing episode 'missing'"),
        ("episode_id", None, "c1.*without an episode_id"),
        ("prefix_start", False, "c1.*prefix_start.*integer"),
        ("prefix_len", 0.5, "c1.*prefix_len.*integer"),
        ("prefix_start", -1, "c1.*non-negative"),
        ("prefix_len", -1, "c1.*non-negative"),
        ("prefix_len", 2, "c1.*out of bounds"),
        ("tool_args", [], "c1.*'tool_args'.*JSON object"),
        ("expected", [], "c1.*'expected'.*JSON object"),
        ("source", [], "c1.*'source'.*JSON object"),
        ("tags", [], "c1.*'tags'.*JSON object"),
    ],
)
def test_rejects_invalid_replay_bundle(tmp_path, field, value, message):
    case = {"case_id": "c1", "episode_id": "ep", "prefix_len": 1}
    bundle = {
        "schema_version": 1,
        "tool_name": "demo",
        "robot": "libero",
        "episodes": {"ep": {"actions": [{"format": "libero.action", "data": [0] * 7}]}},
        "cases": [case],
    }
    target = bundle if field in bundle else case
    target[field] = value
    path = tmp_path / "cases.json"
    path.write_text(json.dumps(bundle))
    with pytest.raises(ValueError, match=message):
        load_replay_bundle(path, expected_tool="demo")


@pytest.mark.parametrize(
    "robot,foreign_format,width",
    [
        ("libero", "robocasa.action", 7),
        ("robocasa", "libero.action", 12),
        ("robodojo", "robotwin.action.qpos", 14),
        ("robotwin", "robodojo.action.joint", 14),
    ],
)
def test_prefix_replay_rejects_foreign_actions_before_execution(
    robot, foreign_format, width
):
    env = Mock()
    action = {"format": foreign_format, "data": [0] * width}
    with pytest.raises(ValueError, match=foreign_format):
        get_robot_spec(robot).replay.replay_actions(env, [action])
    assert not env.method_calls


def test_report_aggregates_only_finite_numeric_metrics():
    results = [
        CaseResult("a", True, metrics={"err": 0.01, "flag": True, "missing": None}),
        CaseResult(
            "b",
            False,
            "not_reached",
            metrics={"err": 0.05, "nan": math.nan, "inf": math.inf},
        ),
    ]
    report = summarize_report("demo", results)
    assert report.success_rate == 0.5
    assert report.failure_breakdown == {"not_reached": 1}
    assert set(report.metrics_summary) == {"err"}
    assert report.metrics_summary["err"]["mean"] == pytest.approx(0.03)


def _evaluator(evaluate):
    return SimpleNamespace(tool_name="demo", metadata=dict, evaluate_case=evaluate)


def test_partial_report_keeps_completed_cases_and_previous_output(tmp_path, caplog):
    output = tmp_path / "experiment.v2.json"
    output.write_text('{"previous": true}')
    error = EvalInfrastructureError("daemon crashed")
    evaluate = Mock(
        side_effect=[CaseResult("ok", True), ValueError("bad argument"), error]
    )
    cases = [
        EvalCase("ok", {}, tags={"bucket": "good"}),
        EvalCase("bad", {}, source={"call": 2}, tags={"bucket": "good"}),
        EvalCase("fatal", {}),
        EvalCase("pending", {}),
    ]
    with pytest.raises(EvalInfrastructureError) as exc:
        run_cases(_evaluator(evaluate), cases, output_path=output)

    assert exc.value is error
    assert output.read_text() == '{"previous": true}'
    partial = tmp_path / "experiment.v2.partial.json"
    assert str(partial) in caplog.text and "2/4" in caplog.text
    saved = json.loads(partial.read_text())
    report = saved.pop("report")
    assert saved == {
        "status": "aborted",
        "planned_total": 4,
        "aborted_case_id": "fatal",
        "error": "daemon crashed",
    }
    assert report["total"] == 2 and report["success_rate"] == 0.5
    assert report["failure_breakdown"] == {"exception:ValueError": 1}
    assert report["by_tag"]["bucket"]["good"]["success_rate"] == 0.5
    assert [case["case_id"] for case in report["cases"]] == ["ok", "bad"]
    assert report["cases"][1]["details"]["source"] == {"call": 2}


def test_run_cases_borrows_a_directly_supplied_runtime():
    runtime = EvalRuntime(toolkit=Mock(spec=Toolkit))
    case = EvalCase("c1", {})
    evaluate = Mock(return_value=CaseResult("c1", True))
    run_cases(_evaluator(evaluate), [case], prepare_case=lambda _: runtime)
    evaluate.assert_called_once_with(case, runtime)
    runtime.toolkit.close.assert_not_called()


def test_run_cases_keeps_structured_tool_validation_errors():
    def evaluate(_case, _runtime):
        raise ToolValidationError(
            "demo", [{"type": "int_type", "loc": ("max_steps",), "msg": "bad"}]
        )

    report = run_cases(_evaluator(evaluate), [EvalCase("bad", {})])
    (case,) = report.cases
    assert case.failure_reason == "exception:ToolValidationError"
    assert case.details["error"] == "bad arguments for demo"
    assert case.details["errors"] == [
        {"type": "int_type", "loc": ["max_steps"], "msg": "bad"}
    ]


def test_partial_report_write_failure_preserves_infrastructure_error(tmp_path, caplog):
    (tmp_path / "report.partial.json").mkdir()
    error = EvalInfrastructureError("env disconnected")
    evaluate = Mock(side_effect=[CaseResult("ok", True), error])
    with pytest.raises(EvalInfrastructureError) as exc:
        run_cases(
            _evaluator(evaluate),
            [EvalCase("ok", {}), EvalCase("fatal", {})],
            output_path=tmp_path / "report.json",
        )
    assert exc.value is error
    assert "Failed to save partial evaluation report" in caplog.text


def _pass(case, _runtime):
    return CaseResult(case.case_id, True)


def _spec(components=("env",), evaluate=_pass, *, requires_toolkit=False):
    return ToolEvalSpec(
        "demo",
        "Demo",
        lambda *_: _evaluator(evaluate),
        runtime_components=components,
        requires_toolkit=requires_toolkit,
    )


@pytest.fixture
def robot():
    return replace(
        get_robot_spec("libero"),
        init_runtime=Mock(),
        replay=None,
        resolve_dashboard=None,
    )


@pytest.fixture
def bundle():
    return ReplayBundle("demo", "libero", {"ep": {}}, (EvalCase("c1", {}, "ep"),))


@pytest.fixture
def env():
    return Mock(spec=BaseEnvClient, close=Mock())


@pytest.mark.parametrize(
    "components,expected_skips", [((), {}), (("env",), {"random": 1})]
)
def test_export_random_scene_without_action_prefix(
    tmp_path, components, expected_skips
):
    state = EnvState(tmp_path)
    config = {"arguments": {"robot_name": "robodojo", "random": True}}
    state.start_task(instruction="Inspect", config=Payload("robodojo.config", config))
    state.register_tool_call(
        planner_id=None,
        name="demo",
        arguments=Payload("json", {"step": 3}),
        status="failed",
    )
    state.end_task(status="completed", stop_reason="finish")
    root = state.save_planner_trajectory()
    (root / "actions.jsonl").unlink()

    spec = replace(
        _spec(components),
        classify_call=lambda call: ("bad_case", call["status"]),
        extract_extras=lambda ctx: ReplayCaseExtras(
            source={"step": ctx.tool_args["step"]}
        ),
    )
    path = tmp_path / "cases.json"
    summary = export_replay_cases(root, path, spec=spec)
    assert summary["skipped_trajectories"] == expected_skips
    cases = load_replay_bundle(path).cases
    if expected_skips:
        assert not cases
        return
    (case,) = cases
    assert case.prefix_actions == ()
    assert case.source["step"] == 3


def test_offline_tool_needs_no_episode_or_runtime(robot, tmp_path, monkeypatch):
    build = Mock()
    monkeypatch.setattr("rpent.robots.get_toolkit", build)
    path = tmp_path / "offline.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "tool_name": "demo",
                "robot": robot.name,
                "episodes": {},
                "cases": [{"case_id": "c1"}],
            }
        )
    )
    bundle = load_replay_bundle(path)
    assert bundle.cases == (EvalCase("c1", {}),)
    report = run_tool_eval(_spec(()), bundle, robot_spec=robot, args=Namespace())
    assert report.succeeded == 1
    robot.init_runtime.assert_not_called()
    build.assert_not_called()


@pytest.mark.parametrize("keep_logs", [False, True])
def test_shared_services_span_episodes_but_env_resets_before_each_case(
    robot, tmp_path, monkeypatch, keep_logs
):
    events = []
    configs = []
    shared = SimpleNamespace(close=lambda: events.append("close shared"))

    def start(args, _dir, _sink, components):
        assert args.no_am
        if components == {"sam3"}:
            events.append("start shared")
            daemon = SimpleNamespace(stop=lambda: events.append("stop shared"))
            return [daemon], {"sam3_client": shared}
        assert components == {"env"}
        seed = args.seed
        events.append(f"start {seed}")
        daemon = SimpleNamespace(stop=lambda: events.append(f"stop {seed}"))
        env = SimpleNamespace(reset=lambda: events.append(f"reset {seed}"))
        session = SimpleNamespace(close=lambda: events.append(f"close session {seed}"))
        return [daemon], {"env": env, "session": session}

    class CaseToolkit(Toolkit):
        def __init__(
            self, *, runtime_kwargs, dashboard_events, config, mode, state_output_dir
        ):
            super().__init__(memory=None, dashboard_events=dashboard_events)
            self.env = runtime_kwargs["env"]
            self.output_dir = state_output_dir
            assert runtime_kwargs["reset_on_init"] is False
            assert runtime_kwargs["sam3_client"] is shared
            assert mode == "evaluation" and not config.use_memory
            assert config.output_dir == state_output_dir == get_output_dir()
            assert state_output_dir.is_dir()
            configs.append(config)
            events.append("build toolkit")

        def close(self):
            assert get_output_dir() == self.output_dir
            events.append("close toolkit")
            super().close()

    monkeypatch.setattr("robots.libero.get_toolkit", CaseToolkit)

    def evaluate(case, runtime):
        assert runtime.toolkit.env is runtime.env
        assert get_output_dir() == runtime.toolkit.output_dir
        events.append(case.case_id)
        return CaseResult(case.case_id, runtime.services["sam3_client"] is shared)

    replay = ReplaySpec(
        replay_actions=lambda env, actions: events.append(
            f"replay {actions[0]['data']}"
        ),
        scene_arg_keys=("seed",),
        toolkit_defaults={"reset_on_init": False, "sam3_client": None},
    )
    episodes = {
        "a": {
            "env_config": {"seed": 1},
            "recipe_tag": "pick",
            "task_desc": {"task": 3},
        },
        "b": {"env_config": {"seed": 2}},
    }
    cases = (
        EvalCase("c1", {}, "a", ({"format": "step", "data": [1]},)),
        EvalCase("c2", {}, "a"),
        EvalCase("c3", {}, "b"),
    )
    logs = tmp_path / "logs" if keep_logs else None
    with scoped_output_dir(tmp_path):
        report = run_tool_eval(
            _spec(("sam3", "env"), evaluate, requires_toolkit=True),
            ReplayBundle("demo", robot.name, episodes, cases),
            robot_spec=replace(robot, init_runtime=start, replay=replay),
            args=Namespace(seed=0),
            log_dir=logs,
        )
        assert get_output_dir() == tmp_path
    assert report.succeeded == 3
    assert [config.recipe_tag for config in configs] == ["pick", "pick", "b"]
    assert [config.task_desc for config in configs] == [{"task": 3}, {"task": 3}, {}]
    dirs = {config.output_dir for config in configs}
    assert len(dirs) == 3
    assert all(path.exists() == keep_logs for path in dirs)
    if keep_logs:
        assert all(path.is_relative_to(logs) for path in dirs)
    assert events == [
        "start shared",
        "start 1",
        "reset 1",
        "replay [1]",
        "build toolkit",
        "c1",
        "close toolkit",
        "reset 1",
        "build toolkit",
        "c2",
        "close toolkit",
        "close session 1",
        "stop 1",
        "start 2",
        "reset 2",
        "build toolkit",
        "c3",
        "close toolkit",
        "close session 2",
        "stop 2",
        "close shared",
        "stop shared",
    ]


@pytest.mark.parametrize("scene_keys,seed", [(None, 1), ((), 1), (("seed",), 17)])
def test_only_declared_scene_arguments_override_local_settings(
    robot, bundle, scene_keys, seed
):
    replay = (
        None if scene_keys is None else ReplaySpec(Mock(), scene_arg_keys=scene_keys)
    )
    robot.init_runtime.return_value = ([], {"env": Mock()})
    host_keys = (
        "sim_python",
        "source_root",
        "xpolicylab_root",
        "robotwin_assets_path",
        "output_dir",
    )
    local = {key: f"/local/{key}" for key in host_keys}
    bundle.episodes["ep"]["env_config"] = {
        "seed": 17,
        "memory_profile": "local",
        **dict.fromkeys(host_keys, "/foreign"),
    }
    run_tool_eval(
        _spec(),
        bundle,
        robot_spec=replace(robot, replay=replay),
        args=Namespace(seed=1, **local),
    )
    runtime = robot.init_runtime.call_args.args[0]
    assert runtime.seed == seed
    assert local.items() <= vars(runtime).items()
    assert "memory_profile" not in vars(runtime)


@pytest.mark.parametrize(
    "recorded,cli_random,pattern",
    [
        ({"random": True}, False, "dynamic.*--random.*Re-export"),
        ({}, True, "--random.*Omit"),
        ({"random": False}, True, "--random.*Omit"),
    ],
)
def test_random_scene_rejected_before_any_startup(recorded, cli_random, pattern):
    robot = replace(get_robot_spec("robodojo"), init_runtime=Mock())
    episodes = {
        "fixed": {"env_config": {"random": False}},
        "dynamic": {"env_config": recorded},
    }
    cases = (EvalCase("c1", {}, "fixed"), EvalCase("c2", {}, "dynamic"))
    with pytest.raises(ValueError, match=f"robodojo.*{pattern}"):
        run_tool_eval(
            _spec(("env", "sam3")),
            ReplayBundle("demo", robot.name, episodes, cases),
            robot_spec=robot,
            args=Namespace(random=cli_random),
        )
    robot.init_runtime.assert_not_called()


def test_reports_use_independent_temporary_workdirs(robot, bundle, tmp_path):
    robot.init_runtime.return_value = ([], {"env": Mock()})
    for name in ("a.json", "b.json"):
        output = tmp_path / name
        run_tool_eval(
            _spec(), bundle, robot_spec=robot, args=Namespace(), output_path=output
        )
        assert json.loads(output.read_text())["succeeded"] == 1

    first, second = (call.args[1] for call in robot.init_runtime.call_args_list)
    assert first != second and not first.exists() and not second.exists()
    assert {p.name for p in tmp_path.iterdir()} == {"a.json", "b.json"}


@pytest.mark.parametrize("failure_at", ["sam3", "env"])
@pytest.mark.parametrize("keep_logs", [False, True])
def test_startup_failure_rolls_back_and_only_keeps_explicit_logs(
    robot, bundle, tmp_path, failure_at, keep_logs, caplog
):
    error = ConnectionError("startup failed")
    shared = Mock()
    client = SimpleNamespace(close=Mock())
    client.close.side_effect = OSError("session disconnected")

    def start(_args, workdir, _sink, components):
        if failure_at in components:
            (workdir / "server.log").write_text("failed")
            raise error
        return [shared], {"sam3_client": client}

    robot.init_runtime.side_effect = start
    logs = tmp_path / "logs" if keep_logs else None
    with pytest.raises(EvalInfrastructureError, match="startup failed") as exc:
        run_tool_eval(
            _spec(("sam3", "env")),
            bundle,
            robot_spec=robot,
            args=Namespace(),
            log_dir=logs,
            output_path=tmp_path / "report.json",
        )
    assert exc.value.__cause__ is error
    assert shared.stop.call_count == (1 if failure_at == "env" else 0)
    if failure_at == "env":
        client.close.assert_called_once_with()
        assert "sam3_client: OSError: session disconnected" in caplog.text
    failed_dir = robot.init_runtime.call_args.args[1]
    if keep_logs:
        assert failed_dir.is_relative_to(logs)
        assert (failed_dir / "server.log").read_text() == "failed"
    else:
        assert not failed_dir.exists()
    assert not list(tmp_path.glob("*.json"))


@pytest.mark.parametrize("failure_at", ["reset", "replay", "toolkit", "evaluate"])
def test_aborted_run_preserves_progress_and_releases_services_in_reverse_order(
    robot, bundle, env, tmp_path, failure_at, monkeypatch
):
    error = ConnectionError("env disconnected")
    events = []

    def daemon(name):
        return SimpleNamespace(stop=lambda: events.append(name))

    session = SimpleNamespace(close=lambda: events.append("close session"))
    shared = SimpleNamespace(close=lambda: events.append("close shared"))
    if failure_at == "reset":
        env.reset.side_effect = [None, error]
    replay = Mock(side_effect=error if failure_at == "replay" else None)
    first = SimpleNamespace(close=lambda: events.append("toolkit1"))
    second = SimpleNamespace(close=lambda: events.append("toolkit2"))
    build = Mock(side_effect=[first, error if failure_at == "toolkit" else second])
    monkeypatch.setattr("rpent.robots.get_toolkit", build)
    robot.init_runtime.side_effect = [
        ([daemon("shared1"), daemon("shared2")], {"sam3_client": shared}),
        ([daemon("env1"), daemon("env2")], {"env": env, "session": session}),
    ]
    evaluate = Mock(
        side_effect=[CaseResult("c1", True), EvalInfrastructureError("service lost")]
    )
    cases = (
        EvalCase("c1", {}, "ep"),
        EvalCase("c2", {}, "ep", ({"format": "step", "data": [1]},)),
        EvalCase("c3", {}, "ep"),
    )
    with pytest.raises(EvalInfrastructureError) as exc:
        run_tool_eval(
            _spec(("env", "sam3"), evaluate, requires_toolkit=True),
            replace(bundle, cases=cases),
            robot_spec=replace(robot, replay=ReplaySpec(replay)),
            args=Namespace(),
            output_path=tmp_path / "report.json",
        )
    if failure_at != "evaluate":
        assert exc.value.__cause__ is error
        assert "ep" in str(exc.value) and "c2" in str(exc.value)
    assert evaluate.call_count == (2 if failure_at == "evaluate" else 1)
    assert env.reset.call_count == 2
    env.close.assert_not_called()
    closed = ["toolkit1", "toolkit2"] if failure_at == "evaluate" else ["toolkit1"]
    assert events == [
        *closed,
        "close session",
        "env2",
        "env1",
        "close shared",
        "shared2",
        "shared1",
    ]
    assert not (tmp_path / "report.json").exists()
    partial = json.loads((tmp_path / "report.partial.json").read_text())
    assert partial["aborted_case_id"] == "c2"
    assert partial["error"] == str(exc.value)
    assert [c["case_id"] for c in partial["report"]["cases"]] == ["c1"]


def test_case_error_closes_only_the_owned_toolkit(robot, bundle, env, monkeypatch):
    robot.init_runtime.return_value = ([], {"env": env})
    toolkit = Mock(spec=Toolkit)
    monkeypatch.setattr("rpent.robots.get_toolkit", Mock(return_value=toolkit))
    spec = _spec(
        evaluate=Mock(side_effect=ValueError("bad call")), requires_toolkit=True
    )
    report = run_tool_eval(spec, bundle, robot_spec=robot, args=Namespace())
    assert report.failure_breakdown == {"exception:ValueError": 1}
    toolkit.close.assert_called_once_with()
    env.close.assert_not_called()


def test_borrowed_env_is_reset_but_not_closed(robot, bundle, env):
    robot.init_runtime.return_value = ([], {"env": env})
    args = Namespace(env_endpoint="http://127.0.0.1:8000")
    report = run_tool_eval(_spec(), bundle, robot_spec=robot, args=args)
    assert report.succeeded == 1
    env.reset.assert_called_once_with()
    env.close.assert_not_called()


@pytest.mark.parametrize(
    "respawn,reason", [(True, "respawning"), (False, "multi-episode")]
)
def test_borrowed_env_cannot_switch_scenes(robot, respawn, reason):
    robot = replace(robot, replay=ReplaySpec(Mock(), respawn_env_per_case=respawn))
    episodes = {"a": {}} if respawn else {"a": {}, "b": {}}
    cases = tuple(EvalCase(name, {}, name) for name in episodes)
    bundle = ReplayBundle("demo", robot.name, episodes, cases)
    with pytest.raises(ValueError, match=reason):
        run_tool_eval(
            _spec(), bundle, robot_spec=robot, args=Namespace(env_endpoint="external")
        )
    robot.init_runtime.assert_not_called()
