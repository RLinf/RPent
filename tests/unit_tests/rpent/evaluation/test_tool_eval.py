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

"""Offline unit tests for :mod:`rpent.evaluation` tool evaluation contracts."""

from __future__ import annotations

import argparse
import json
import math
import tracemalloc
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest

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
from rpent.robots import get_robot_spec
from rpent.robots.prompt_bundle import PromptBundle
from rpent.robots.robot_spec import ReplaySpec, RobotSpec, RunConfig
from rpent.session import EnvState, Payload


class _FakeDaemon:
    def __init__(self, name: str, events: list[str]) -> None:
        self.name = name
        self._events = events

    def stop(self) -> None:
        self._events.append(f"stop:{self.name}")


class _FakeEnv:
    def __init__(self, name: str, events: list[str]) -> None:
        self.name = name
        self._events = events

    def reset(self) -> None:
        self._events.append(f"reset:{self.name}")

    def close(self) -> None:
        self._events.append(f"close:{self.name}")


def _make_robot_spec(
    *,
    name: str = "demo",
    init_runtime: Any = None,
    replay: ReplaySpec | None = None,
    dashboard_components: tuple[dict[str, Any], ...] | None = None,
) -> RobotSpec:
    return RobotSpec(
        name=name,
        prompts=PromptBundle(system=lambda **_: "", user=lambda **_: ""),
        add_cli_args=lambda p, _d: p.add_argument("--env-endpoint", default=None),
        parse_config=lambda _a: RunConfig("demo", Path("out"), {}, {}),
        init_runtime=init_runtime or (lambda *_a: ([], {})),
        resolve_dashboard=(
            (lambda _a: {"runtime_components": dashboard_components})
            if dashboard_components is not None
            else None
        ),
        replay=replay,
    )


def _make_spec(
    evaluate_fn: Any,
    *,
    tool_name: str = "demo",
    runtime_components: tuple[str, ...] = ("env",),
) -> ToolEvalSpec:
    class _Eval:
        def __init__(self) -> None:
            self.tool_name = tool_name

        def metadata(self) -> dict[str, Any]:
            return {}

        def evaluate_case(self, case: EvalCase, runtime: EvalRuntime) -> CaseResult:
            return evaluate_fn(case, runtime)

    return ToolEvalSpec(
        tool_name=tool_name,
        description=tool_name,
        create_evaluator=lambda _r, _a: _Eval(),
        runtime_components=runtime_components,
    )


def _record_trajectory(
    root: Path,
    *,
    robot_name: str = "libero",
    recipe_tag: str = "ep",
    include_reset: bool = False,
    observation: int | str = 1,
) -> Path:
    state = EnvState(root)
    state.start_task(
        instruction="Demo",
        config=Payload(
            "demo.config",
            {
                "arguments": {
                    "robot_name": robot_name,
                    "suite": "libero_object",
                    "task": 0,
                    "seed": 0,
                    "memory_profile": "local",
                    "env_endpoint": "http://127.0.0.1:9999",
                },
                "run": {"recipe_tag": recipe_tag, "task_desc": {"seed": 0}},
            },
        ),
    )
    planner = state.register_planner(backend="api")
    obs = state.register_observation(payload=Payload("demo.obs", {"v": observation}))

    def _step(name: str, vec: list[float]) -> None:
        cid = state.register_tool_call(
            planner_id=planner, name=name, arguments=Payload("json", {})
        )
        state.register_action(
            tool_call_id=cid,
            source="tool_computed",
            action=Payload(
                "demo.action", np.array(vec, dtype=np.float32), inline_array_paths=("",)
            ),
            before_observation_id=obs,
            after_observation_id=obs,
        )
        state.update_tool_call(cid, status="completed")

    _step("step_tool", [1.0, 2.0])
    if include_reset:
        c_rst = state.register_tool_call(
            planner_id=planner, name="reset", arguments=Payload("json", {})
        )
        state.update_tool_call(c_rst, status="completed")
        _step("step_tool", [9.0, 8.0])

    c_bad = state.register_tool_call(
        planner_id=planner, name="demo_tool", arguments=Payload("json", {"k": 1})
    )
    state.update_tool_call(
        c_bad,
        status="completed",
        raw_result=Payload("json", {"data": {"ok": False}}),
    )
    c_good = state.register_tool_call(
        planner_id=planner, name="demo_tool", arguments=Payload("json", {"k": 2})
    )
    state.update_tool_call(
        c_good,
        status="completed",
        raw_result=Payload("json", {"data": {"ok": True}}),
    )
    state.end_task(status="completed", stop_reason="finish")
    return state.save_planner_trajectory()


def test_summarize_report_aggregates_finite_metrics_and_saves_json(
    tmp_path: Path,
) -> None:
    report = summarize_report(
        "demo_tool",
        [
            CaseResult(
                case_id="c1",
                success=True,
                metrics={"err": 0.01, "flag": True, "missing": None},
                tags={"bucket": "bad_case"},
            ),
            CaseResult(
                case_id="c2",
                success=False,
                failure_reason="not_reached",
                metrics={"err": 0.05, "nan": math.nan, "inf": math.inf},
                tags={"bucket": "bad_case"},
            ),
        ],
        metadata={"robot": "libero"},
    )
    assert report.success_rate == pytest.approx(0.5)
    assert report.failure_breakdown == {"not_reached": 1}
    assert set(report.metrics_summary) == {"err"}
    assert report.metrics_summary["err"]["mean"] == pytest.approx(0.03)
    assert report.by_tag["bucket"]["bad_case"]["success_rate"] == 0.5

    saved = json.loads(report.save(tmp_path / "r" / "report.json").read_text())
    assert saved["metadata"] == {"robot": "libero"} and len(saved["cases"]) == 2


def test_export_releases_observations_between_trajectories(tmp_path: Path) -> None:
    get_robot_spec("libero")  # Exclude one-time robot imports from the comparison.
    roots = [
        _record_trajectory(tmp_path / str(i), observation="x" * 128_000)
        for i in range(12)
    ]

    def peak_bytes(inputs: list[Path]) -> int:
        tracemalloc.start()
        try:
            export_replay_cases(
                inputs,
                tmp_path / "cases.json",
                tool_name="demo_tool",
                classify_call=lambda _: ("bad_case", "fail"),
            )
            return tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    single = peak_bytes(roots[:1])
    assert peak_bytes(roots) < 3 * single


def test_export_only_reads_relevant_trajectory_records(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    selected = _record_trajectory(runs / "a")
    filtered = _record_trajectory(runs / "b", robot_name="robocasa")
    (selected / "predictions.jsonl").unlink()
    (filtered / "actions.jsonl").unlink()

    output = tmp_path / "cases.json"
    summary = export_replay_cases(
        [runs, selected],
        output,
        robot="libero",
        tool_name="demo_tool",
        classify_call=lambda _: ("bad_case", "fail"),
    )
    assert summary["trajectories"] == 1
    assert summary["total_calls"] == 2
    bundle = load_replay_bundle(output)
    assert [case.prefix_actions[0]["data"] for case in bundle.cases] == [
        [1.0, 2.0],
        [1.0, 2.0],
    ]


def test_export_and_load_replay_bundle_contracts(tmp_path: Path) -> None:
    _record_trajectory(tmp_path / "runs" / "a", recipe_tag="ep_a", include_reset=True)
    _record_trajectory(tmp_path / "runs" / "b", recipe_tag="ep_b", include_reset=False)

    def classify(call: dict[str, Any]):
        ok = (call.get("raw_result") or {}).get("data", {}).get("data", {}).get("ok")
        return ("good_case", "ok") if ok else ("bad_case", "fail")

    bundle_path = tmp_path / "cases.json"
    summary = export_replay_cases(
        tmp_path / "runs",
        bundle_path,
        tool_name="demo_tool",
        classify_call=classify,
        extract_extras=lambda ctx: ReplayCaseExtras(
            expected={"k": ctx.tool_args["k"]}, tags={"b": ctx.bucket}
        ),
        good_sample=1,
        seed=0,
    )
    assert summary["bad_cases"] == 2 and summary["good_cases_sampled"] == 1

    bundle = load_replay_bundle(bundle_path, expected_tool="demo_tool")
    assert len(bundle.cases) == 3
    for ep in bundle.episodes.values():
        assert "memory_profile" not in ep["env_config"]
        assert "env_endpoint" not in ep["env_config"]

    reset_case = next(
        c
        for c in bundle.cases
        if c.case_id.startswith("ep_a__") and c.tags["bucket"] == "bad_case"
    )
    assert [a["data"] for a in reset_case.prefix_actions] == [[9.0, 8.0]]
    assert reset_case.expected == {"k": 1}

    # Mixed robots require --robot filter; out-of-bounds slices fail load validation.
    _record_trajectory(tmp_path / "runs" / "c", robot_name="robocasa", recipe_tag="rc")
    with pytest.raises(ValueError, match="Mixed robots"):
        export_replay_cases(
            tmp_path / "runs",
            tmp_path / "mix.json",
            tool_name="demo_tool",
            classify_call=classify,
        )

    bad_bundle = tmp_path / "oob.json"
    bad_bundle.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "tool_name": "demo_tool",
                "robot": "libero",
                "episodes": {"e1": {"actions": []}},
                "cases": [
                    {
                        "case_id": "c1",
                        "episode_id": "e1",
                        "prefix_start": 0,
                        "prefix_len": 1,
                        "tool_args": {},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="out of bounds"):
        load_replay_bundle(bad_bundle)


@pytest.fixture
def replay_bundle_data():
    return {
        "schema_version": 1,
        "tool_name": "demo",
        "robot": "libero",
        "episodes": {"ep": {"actions": [{"format": "libero.action", "data": [0] * 7}]}},
        "cases": [{"case_id": "c1", "episode_id": "ep", "prefix_len": 1}],
    }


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
    ],
)
def test_load_bundle_rejects_invalid_bundle_fields(
    tmp_path, replay_bundle_data, field, value, message
):
    path = tmp_path / "cases.json"
    replay_bundle_data[field] = value
    path.write_text(json.dumps(replay_bundle_data))
    with pytest.raises(ValueError, match=message):
        load_replay_bundle(path, expected_tool="demo")


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("case_id", "", "valid case_id"),
        ("episode_id", "missing", "c1.*missing episode 'missing'"),
        ("episode_id", None, "c1.*without an episode_id"),
        ("prefix_start", False, "c1.*prefix_start.*integer"),
        ("prefix_len", True, "c1.*prefix_len.*integer"),
        ("prefix_len", 0.5, "c1.*prefix_len.*integer"),
        ("prefix_start", -1, "c1.*prefix_start.*non-negative"),
        ("prefix_len", -1, "c1.*prefix_len.*non-negative"),
        ("tool_args", [], "c1.*'tool_args'.*JSON object"),
        ("expected", [], "c1.*'expected'.*JSON object"),
        ("source", [], "c1.*'source'.*JSON object"),
        ("tags", [], "c1.*'tags'.*JSON object"),
    ],
)
def test_load_bundle_rejects_invalid_case_fields(
    tmp_path, replay_bundle_data, field, value, message
):
    path = tmp_path / "cases.json"
    replay_bundle_data["cases"][0][field] = value
    path.write_text(json.dumps(replay_bundle_data))
    with pytest.raises(ValueError, match=message):
        load_replay_bundle(path)


def test_run_cases_distinguishes_case_exception_from_infrastructure_error(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)

    def evaluate(case: EvalCase, _rt: EvalRuntime) -> CaseResult:
        if case.case_id == "boom":
            raise ValueError("bad arg")
        if case.case_id == "fatal":
            raise EvalInfrastructureError("daemon crashed")
        return CaseResult(case_id=case.case_id, success=True)

    evaluator = _make_spec(evaluate).create_evaluator(
        _make_robot_spec(), argparse.Namespace()
    )
    report = run_cases(
        evaluator,
        [EvalCase(case_id="ok", tool_args={}), EvalCase(case_id="boom", tool_args={})],
    )
    assert report.succeeded == 1 and report.failure_breakdown == {
        "exception:ValueError": 1
    }

    with pytest.raises(EvalInfrastructureError, match="daemon crashed"):
        run_cases(evaluator, [EvalCase("ok", {}), EvalCase("fatal", {})])
    assert not list(tmp_path.iterdir())


def test_partial_report_includes_only_completed_cases(tmp_path, caplog):
    output = tmp_path / "experiment.v2.json"
    output.write_text('{"previous": true}')
    error = EvalInfrastructureError("daemon crashed")
    evaluator = Mock(tool_name="demo")
    evaluator.metadata.return_value = {"robot": "demo"}
    evaluator.evaluate_case.side_effect = [
        CaseResult("ok", True, metrics={"distance": 0.01}),
        ValueError("bad argument"),
        error,
    ]
    cases = [
        EvalCase("ok", {}, tags={"bucket": "good"}),
        EvalCase("bad", {}, source={"call": 2}),
        EvalCase("fatal", {}),
        EvalCase("pending", {}),
    ]

    with pytest.raises(EvalInfrastructureError) as exc:
        run_cases(evaluator, cases, output_path=str(output))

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
    assert report["tool_name"] == "demo"
    assert report["metadata"] == {"robot": "demo"}
    assert report["total"] == 2 and report["success_rate"] == 0.5
    assert report["failure_breakdown"] == {"exception:ValueError": 1}
    assert report["metrics_summary"]["distance"]["mean"] == 0.01
    assert report["by_tag"]["bucket"]["good"]["total"] == 1
    assert [case["case_id"] for case in report["cases"]] == ["ok", "bad"]
    assert report["cases"][1]["details"]["source"] == {"call": 2}


def test_partial_report_write_failure_preserves_infrastructure_error(tmp_path, caplog):
    partial = tmp_path / "report.partial.json"
    partial.mkdir()
    error = EvalInfrastructureError("env disconnected")
    evaluate = Mock(side_effect=[CaseResult("ok", True), error])
    evaluator = _make_spec(evaluate).create_evaluator(
        _make_robot_spec(), argparse.Namespace()
    )
    with pytest.raises(EvalInfrastructureError) as exc:
        run_cases(
            evaluator,
            [EvalCase("ok", {}), EvalCase("fatal", {})],
            output_path=tmp_path / "report.json",
        )

    assert exc.value is error
    assert "Failed to save partial evaluation report" in caplog.text
    assert list(tmp_path.iterdir()) == [partial]


def test_run_tool_eval_offline_shared_unique_and_whitelist_isolation() -> None:
    # 1. Offline tool (runtime_components=()) never calls init_runtime.
    offline_spec = _make_spec(
        lambda c, rt: CaseResult(case_id=c.case_id, success=rt.env is None),
        runtime_components=(),
    )
    offline_report = run_tool_eval(
        offline_spec,
        ReplayBundle("demo", "demo", {}, (EvalCase("c1", {}),)),
        robot_spec=_make_robot_spec(
            init_runtime=lambda *_a: (_ for _ in ()).throw(AssertionError("no daemon"))
        ),
        args=argparse.Namespace(),
    )
    assert offline_report.succeeded == 1

    # 2. shared (sam3) starts once; unique (env) switches per episode; only scene_arg_keys overlay.
    events: list[str] = []
    seen_args: list[dict[str, Any]] = []

    def init_runtime(args, _log_dir, _sink, components):
        if components == {"sam3"}:
            events.append("start:sam3")
            return [_FakeDaemon("sam3", events)], {"sam3_client": "sam3"}
        seen_args.append(dict(vars(args)))
        name = f"env_{args.seed}"
        events.append(f"start:{name}")
        return [_FakeDaemon(name, events)], {"env": _FakeEnv(name, events)}

    robot_spec = _make_robot_spec(
        init_runtime=init_runtime,
        replay=ReplaySpec(
            replay_actions=lambda env, acts: events.append(
                f"replay:{env.name}:{len(acts)}"
            ),
            scene_arg_keys=("seed",),
        ),
        dashboard_components=(
            {"name": "env", "label": "ENV", "scope": "unique"},
            {"name": "sam3", "label": "SAM3", "scope": "shared"},
        ),
    )
    spec = _make_spec(
        lambda c, rt: (
            events.append(f"eval:{c.case_id}:{rt.env.name}"),
            CaseResult(case_id=c.case_id, success="sam3_client" in rt.services),
        )[1],
        runtime_components=("env", "sam3"),
    )
    bundle = ReplayBundle(
        "demo",
        "demo",
        {
            "ep1": {
                "recipe_tag": "ep1",
                "env_config": {"seed": 1, "memory_profile": "local"},
                "actions": [],
            },
            "ep2": {"recipe_tag": "ep2", "env_config": {"seed": 2}, "actions": []},
        },
        (
            EvalCase("c1", {}, "ep1", ({"format": "a", "data": [1]},)),
            EvalCase("c2", {}, "ep1"),
            EvalCase("c3", {}, "ep2"),
        ),
    )
    report = run_tool_eval(
        spec,
        bundle,
        robot_spec=robot_spec,
        args=argparse.Namespace(seed=0, env_endpoint=None),
    )
    assert report.succeeded == 3
    assert events == [
        "start:sam3",
        "start:env_1",
        "reset:env_1",
        "replay:env_1:1",
        "eval:c1:env_1",
        "reset:env_1",
        "eval:c2:env_1",
        "close:env_1",
        "stop:env_1",
        "start:env_2",
        "reset:env_2",
        "eval:c3:env_2",
        "close:env_2",
        "stop:env_2",
        "stop:sam3",
    ]
    assert seen_args[0]["no_am"] is True and "memory_profile" not in seen_args[0]


@pytest.mark.parametrize(
    ("scene_keys", "expected_seed"), [(None, 1), ((), 1), (("seed",), 17)]
)
def test_episode_overrides_only_declared_scene_arguments(scene_keys, expected_seed):
    host_keys = (
        "sim_python",
        "source_root",
        "xpolicylab_root",
        "robotwin_assets_path",
        "output_dir",
    )
    local_paths = {key: f"/local/{key}" for key in host_keys}
    recorded = {key: f"/recorded/{key}" for key in host_keys}
    init = Mock(return_value=([], {"env": _FakeEnv("env", [])}))
    replay = (
        None
        if scene_keys is None
        else ReplaySpec(replay_actions=Mock(), scene_arg_keys=scene_keys)
    )
    report = run_tool_eval(
        _make_spec(lambda c, _rt: CaseResult(c.case_id, True)),
        ReplayBundle(
            "demo",
            "demo",
            {"ep": {"env_config": {**recorded, "seed": 17}}},
            (EvalCase("c1", {}, "ep"),),
        ),
        robot_spec=_make_robot_spec(init_runtime=init, replay=replay),
        args=argparse.Namespace(seed=1, **local_paths),
    )

    assert report.succeeded == 1
    init.assert_called_once()
    runtime_args = vars(init.call_args.args[0])
    assert {key: runtime_args[key] for key in host_keys} == local_paths
    assert runtime_args["seed"] == expected_seed


@pytest.mark.parametrize(
    ("recorded", "cli_random", "remedy"),
    [({"random": True}, False, "Re-export"), ({}, True, "Omit")],
)
def test_rejects_effective_random_scene_before_any_runtime_starts(
    recorded, cli_random, remedy
):
    init = Mock(return_value=([], {"env": _FakeEnv("env", [])}))
    robot = replace(get_robot_spec("robodojo"), init_runtime=init)
    bundle = ReplayBundle(
        "demo",
        "robodojo",
        {
            "fixed": {"env_config": {"random": False}},
            "dynamic": {"env_config": recorded},
        },
        (EvalCase("c1", {}, "fixed"), EvalCase("c2", {}, "dynamic")),
    )
    with pytest.raises(ValueError, match=f"robodojo.*dynamic.*--random.*{remedy}"):
        run_tool_eval(
            _make_spec(Mock(), runtime_components=("sam3", "env")),
            bundle,
            robot_spec=robot,
            args=argparse.Namespace(random=cli_random),
        )
    init.assert_not_called()


def test_report_files_use_independent_temporary_workdirs(tmp_path):
    episode_dirs = []

    def init_runtime(_args, episode_dir, _sink, _components):
        episode_dirs.append(episode_dir)
        (episode_dir / "env_server.log").write_text("started")
        return [], {"env": _FakeEnv("env", [])}

    robot = _make_robot_spec(init_runtime=init_runtime)
    spec = _make_spec(lambda case, _rt: CaseResult(case.case_id, True))
    bundle = ReplayBundle("demo", "demo", {"ep1": {}}, (EvalCase("c1", {}, "ep1"),))
    reports = tmp_path / "reports"
    for name in ("a.json", "b.json"):
        output = reports / name
        run_tool_eval(
            spec,
            bundle,
            robot_spec=robot,
            args=argparse.Namespace(),
            output_path=output,
        )
        assert json.loads(output.read_text())["succeeded"] == 1
        assert not episode_dirs[-1].exists()

    assert episode_dirs[0] != episode_dirs[1]
    assert {p.name for p in reports.iterdir()} == {"a.json", "b.json"}


@pytest.mark.parametrize("keep_logs", [False, True])
def test_startup_failure_preserves_only_explicit_logs(tmp_path, monkeypatch, keep_logs):
    monkeypatch.chdir(tmp_path)
    artifacts = []

    def fail_startup(_args, episode_dir, _sink, _components):
        log = episode_dir / "env_server.log"
        log.write_text("startup failed")
        artifacts.append(log)
        raise ConnectionError("startup failed")

    with pytest.raises(EvalInfrastructureError, match="startup failed"):
        run_tool_eval(
            _make_spec(lambda *_: pytest.fail("evaluator ran after startup failure")),
            ReplayBundle("demo", "demo", {"ep1": {}}, (EvalCase("c1", {}, "ep1"),)),
            robot_spec=_make_robot_spec(init_runtime=fail_startup),
            args=argparse.Namespace(),
            log_dir=Path("logs/run-a") if keep_logs else None,
            output_path=Path("reports/a.json"),
        )

    (log,) = artifacts
    if keep_logs:
        assert log.is_relative_to(tmp_path.resolve() / "logs/run-a")
        assert log.read_text() == "startup failed"
    else:
        assert not log.parent.exists()
    assert not Path("reports/a.json").exists()
    assert not Path("reports/a.partial.json").exists()


def test_shared_startup_failure_aborts_before_episode_setup(tmp_path):
    error = ConnectionError("sam3 unavailable")
    init_runtime = Mock(side_effect=error)
    evaluate = Mock()
    output = tmp_path / "report.json"
    with pytest.raises(
        EvalInfrastructureError, match="demo.*shared components.*sam3"
    ) as exc:
        run_tool_eval(
            _make_spec(evaluate, runtime_components=("sam3", "env")),
            ReplayBundle("demo", "demo", {"ep": {}}, (EvalCase("c1", {}, "ep"),)),
            robot_spec=_make_robot_spec(init_runtime=init_runtime),
            args=argparse.Namespace(),
            output_path=output,
        )

    assert exc.value.__cause__ is error
    init_runtime.assert_called_once()
    _, shared_dir, _, components = init_runtime.call_args.args
    assert components == {"sam3"}
    assert not shared_dir.exists()
    evaluate.assert_not_called()
    assert not output.exists()


@pytest.mark.parametrize("failure_at", ["reset", "replay"])
def test_case_preparation_failure_aborts_the_run(tmp_path, failure_at):
    error = ConnectionError("env disconnected")
    env = Mock(spec=_FakeEnv)
    if failure_at == "reset":
        env.reset.side_effect = [None, error]
    daemon = Mock(spec=_FakeDaemon)
    robot = _make_robot_spec(
        init_runtime=lambda *_: ([daemon], {"env": env}),
        replay=ReplaySpec(replay_actions=Mock(side_effect=error)),
    )
    evaluate = Mock(return_value=CaseResult("c1", True))
    cases = (
        EvalCase("c1", {}, "ep1"),
        EvalCase("c2", {}, "ep1", ({"format": "a", "data": [1]},)),
        EvalCase("c3", {}, "ep1"),
    )
    output = tmp_path / "reports" / "report.json"
    with pytest.raises(EvalInfrastructureError, match="demo.*ep1.*c2") as exc:
        run_tool_eval(
            _make_spec(evaluate),
            ReplayBundle("demo", "demo", {"ep1": {}}, cases),
            robot_spec=robot,
            args=argparse.Namespace(),
            output_path=output,
        )

    assert exc.value.__cause__ is error
    assert env.reset.call_count == 2
    evaluate.assert_called_once()
    assert evaluate.call_args.args[0].case_id == "c1"
    env.close.assert_called_once_with()
    daemon.stop.assert_called_once_with()
    assert not output.exists()
    partial = json.loads((output.parent / "report.partial.json").read_text())
    assert partial["aborted_case_id"] == "c2"
    assert partial["error"] == str(exc.value)
    assert [case["case_id"] for case in partial["report"]["cases"]] == ["c1"]


def test_fatal_evaluation_closes_env_then_stops_daemons_in_reverse_order() -> None:
    events: list[str] = []

    def init_runtime(_args, _log_dir, _sink, components):
        if components == {"sam3"}:
            return [_FakeDaemon("shared1", events), _FakeDaemon("shared2", events)], {}
        assert components == {"env"}
        daemons = [_FakeDaemon("unique1", events), _FakeDaemon("unique2", events)]
        return daemons, {"env": _FakeEnv("env", events)}

    def evaluate(case, _runtime):
        events.append(f"eval:{case.case_id}")
        if case.case_id == "c2":
            raise EvalInfrastructureError("service disconnected")
        return CaseResult(case.case_id, True)

    cases = tuple(EvalCase(name, {}, "ep") for name in ("c1", "c2", "c3"))
    with pytest.raises(EvalInfrastructureError, match="service disconnected"):
        run_tool_eval(
            _make_spec(evaluate, runtime_components=("sam3", "env")),
            ReplayBundle("demo", "demo", {"ep": {}}, cases),
            robot_spec=_make_robot_spec(init_runtime=init_runtime),
            args=argparse.Namespace(),
        )

    assert events == [
        "reset:env",
        "eval:c1",
        "reset:env",
        "eval:c2",
        "close:env",
        "stop:unique2",
        "stop:unique1",
        "stop:shared2",
        "stop:shared1",
    ]


def test_run_tool_eval_respawn_borrowed_endpoint_and_failure_rollback() -> None:
    # 1. respawn_env_per_case=True (RoboCasa) respawns per case, uses env_client, and rejects --env-endpoint.
    events: list[str] = []
    idx = 0

    def rc_init(_args, _log, _sink, _comps):
        nonlocal idx
        idx += 1
        name = f"rc_{idx}"
        events.append(f"start:{name}")
        return [_FakeDaemon(name, events)], {"env_client": _FakeEnv(name, events)}

    rc_robot = _make_robot_spec(
        name="robocasa",
        init_runtime=rc_init,
        replay=ReplaySpec(
            replay_actions=lambda _e, _a: None,
            scene_arg_keys=("seed",),
            respawn_env_per_case=True,
        ),
    )
    spec = _make_spec(lambda c, _rt: CaseResult(case_id=c.case_id, success=True))
    ep_bundle = ReplayBundle(
        "demo",
        "robocasa",
        {"ep1": {"recipe_tag": "ep1", "env_config": {"seed": 0}, "actions": []}},
        (EvalCase("c1", {}, "ep1"), EvalCase("c2", {}, "ep1")),
    )
    with pytest.raises(ValueError, match="respawning"):
        run_tool_eval(
            spec,
            ep_bundle,
            robot_spec=rc_robot,
            args=argparse.Namespace(env_endpoint="http://127.0.0.1:8000"),
        )
    assert (
        run_tool_eval(
            spec,
            ep_bundle,
            robot_spec=rc_robot,
            args=argparse.Namespace(seed=0, env_endpoint=None),
        ).succeeded
        == 2
    )
    assert events == [
        "start:rc_1",
        "reset:rc_1",
        "close:rc_1",
        "stop:rc_1",
        "start:rc_2",
        "reset:rc_2",
        "close:rc_2",
        "stop:rc_2",
    ]

    # 2. Borrowed --env-endpoint is never closed or stopped; multi-episode borrowed endpoint is rejected.
    ext_events: list[str] = []
    borrowed = _FakeEnv("ext", ext_events)
    ext_robot = _make_robot_spec(
        init_runtime=lambda *_a: ([], {"env": borrowed}),
        replay=ReplaySpec(replay_actions=lambda _e, _a: None),
    )
    single_ep = ReplayBundle(
        "demo",
        "demo",
        {"ep1": {"env_config": {}, "actions": []}},
        (EvalCase("c1", {}, "ep1"),),
    )
    assert (
        run_tool_eval(
            spec,
            single_ep,
            robot_spec=ext_robot,
            args=argparse.Namespace(env_endpoint="http://127.0.0.1:8000"),
        ).succeeded
        == 1
    )
    assert ext_events == ["reset:ext"]

    multi_ep = ReplayBundle(
        "demo",
        "demo",
        {"ep1": {"actions": []}, "ep2": {"actions": []}},
        (EvalCase("c1", {}, "ep1"), EvalCase("c2", {}, "ep2")),
    )
    with pytest.raises(ValueError, match="multi-episode"):
        run_tool_eval(
            spec,
            multi_ep,
            robot_spec=ext_robot,
            args=argparse.Namespace(env_endpoint="http://127.0.0.1:8000"),
        )

    # 3. Failure starting unique env still rolls back already-started shared daemons.
    rb_events: list[str] = []

    def fail_env(_a, _l, _s, comps):
        if comps == {"sam3"}:
            rb_events.append("start:sam3")
            return [_FakeDaemon("sam3", rb_events)], {"sam3_client": "ok"}
        raise RuntimeError("env exploded")

    fail_robot = _make_robot_spec(
        init_runtime=fail_env,
        dashboard_components=(
            {"name": "env", "label": "ENV", "scope": "unique"},
            {"name": "sam3", "label": "SAM3", "scope": "shared"},
        ),
    )
    with pytest.raises(EvalInfrastructureError, match="env exploded"):
        run_tool_eval(
            _make_spec(
                lambda c, _rt: CaseResult(c.case_id, True),
                runtime_components=("env", "sam3"),
            ),
            single_ep,
            robot_spec=fail_robot,
            args=argparse.Namespace(env_endpoint=None),
        )
    assert rb_events == ["start:sam3", "stop:sam3"]
