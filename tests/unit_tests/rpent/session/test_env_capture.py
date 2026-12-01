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

from unittest.mock import Mock

import pytest

from rpent.session import EnvState, Payload
from rpent.session.env_capture import CapturingEnvClient, ToolCallCapture


@pytest.fixture
def capture(tmp_path):
    state = EnvState(tmp_path)
    state.start_task(instruction="Move.", config=Payload("json", {}))
    tool = state.register_tool_call(
        planner_id=None, name="move", arguments=Payload("json", {})
    )
    return ToolCallCapture(state, tool)


def captured_step(before, after, *, cached=False):
    return {
        "result": after,
        "before_observation": {"format": "test.position", "data": before},
        "before_observation_cached": cached,
        "steps": [
            {
                "action": {"format": "test.action", "data": [1]},
                "after_observation": {"format": "test.position", "data": after},
                "result": {"format": "test.result", "data": {"done": False}},
            }
        ],
    }


@pytest.mark.parametrize("cached", [False, True])
def test_failed_step_breaks_continuity_until_a_new_observation(capture, cached):
    client = Mock()
    client.step.side_effect = [
        captured_step(0, 1),
        RuntimeError("response lost"),
        captured_step(1 if cached else 2, 3, cached=cached),
        captured_step(3, 4),
    ]
    env = CapturingEnvClient(client, capture.state)
    with capture.bind():
        env.step([1])
        with (
            env.prediction("Move."),
            pytest.raises(RuntimeError, match="response lost"),
        ):
            env.step([1])
        failed = capture.state.get_tool_call(capture.tool_call_id)
        assert failed.after_observation_id is None
        assert failed.missing["after_observation_id"].reason == "capture_failed"
        env.step([1])
        env.step([1])

    first, recovered, last = capture.state.action_records()
    assert capture.state.prediction_records()[0].action_ids == []
    assert recovered.source == "tool_computed"
    assert recovered.before_observation_id != first.after_observation_id
    before = capture.state.get_observation(recovered.before_observation_id).payload
    if cached:
        assert before.data is None and before.missing[""].reason == "capture_failed"
    else:
        assert before.data == 2
    assert last.before_observation_id == recovered.after_observation_id


@pytest.mark.parametrize("interruption", ["reset", "uncaptured_step"])
def test_reset_or_unrecorded_motion_starts_a_new_observation_chain(
    capture, interruption
):
    client = Mock()
    client.step.side_effect = [captured_step(0, 1), captured_step(5, 6)]
    env = CapturingEnvClient(client, capture.state)
    with capture.bind():
        env.step([1])
    if interruption == "reset":
        env.reset()
    else:
        client.chunk_step.return_value = 5
        env.chunk_step([[4]])
    with capture.bind():
        env.step([1])
    first, second = capture.state.action_records()
    assert first.after_observation_id != second.before_observation_id
    assert capture.state.get_observation(second.before_observation_id).payload.data == 5


def test_a_failed_camera_write_keeps_the_executed_action(capture, monkeypatch):
    client = Mock()
    client.step.return_value = captured_step(0, {"position": 1, "camera": b"image"})
    env = CapturingEnvClient(client, capture.state)
    monkeypatch.setattr(
        capture.state,
        "save_trajectory_artifact",
        Mock(side_effect=OSError("disk full")),
    )
    with capture.bind(), env.prediction("Move."):
        env.step([1])
    client.step.assert_called_once_with([1], capture=True)
    (action,) = capture.state.action_records()
    assert capture.state.prediction_records()[0].action_ids == [action.action_id]
    obs = capture.state.get_observation(action.after_observation_id).payload
    assert obs.data == {"position": 1, "camera": None}
    assert (
        obs.completeness == "partial"
        and obs.missing["/camera"].reason == "capture_failed"
    )


def test_uncaptured_fast_path_skips_capture_flag_and_trajectory_files(tmp_path):
    state = EnvState(tmp_path)
    client = Mock()
    client.chunk_step.return_value = "fast"
    env = CapturingEnvClient(client, state)

    assert env.chunk_step([[1]]) == "fast"
    client.chunk_step.assert_called_once_with([[1]])
    assert state.action_records() == state.prediction_records() == []
    assert not (tmp_path / "trajectories").exists()


def test_cancelling_prediction_before_execution_records_empty_action_ids(capture):
    from rpent.tools.toolkit import ToolCancelled

    client = Mock()
    env = CapturingEnvClient(client, capture.state)
    with (
        capture.bind(),
        pytest.raises(ToolCancelled, match="cancel"),
        env.prediction("Move."),
    ):
        raise ToolCancelled("cancel")

    (prediction,) = capture.state.prediction_records()
    assert prediction.action_ids == []
    assert capture.state.action_records() == []
    client.step.assert_not_called()


def test_confirmed_prefix_keeps_last_observation_on_clean_cancel(capture):
    from rpent.tools.toolkit import ToolCancelled

    client = Mock()
    client.step.return_value = captured_step(0, 1)
    env = CapturingEnvClient(client, capture.state)
    with capture.bind(), pytest.raises(ToolCancelled, match="cancel"):
        env.step([1])
        raise ToolCancelled("cancel")

    (action,) = capture.state.action_records()
    call = capture.state.get_tool_call(capture.tool_call_id)
    assert call.before_observation_id == action.before_observation_id
    assert call.after_observation_id == action.after_observation_id
    assert "after_observation_id" not in call.missing


@pytest.mark.parametrize(
    ("mode", "record_trajectory"),
    [("evaluation", True), ("exploration", True), ("evaluation", False)],
)
def test_api_agent_loop_links_tool_calls_predictions_and_action_sources(
    tmp_path, monkeypatch, mode, record_trajectory
):
    import json
    from dataclasses import replace

    from pydantic_ai.models.function import DeltaToolCall, FunctionModel

    from rpent.dashboard.events import NullDashboardEventSink
    from rpent.memory import MemoryManager
    from rpent.planner.api_loop import ApiAgentLoop
    from rpent.tools import Toolkit, ToolResult, iter_tools, tool

    monkeypatch.setattr("rpent.utils.logging._output_dir", tmp_path)
    raw_client = Mock()
    executed = []

    def fake_step(action, *, capture=False):
        executed.append((action, capture))
        idx = len(executed)
        if not capture:
            return idx
        return captured_step(idx - 1, idx)

    raw_client.step.side_effect = fake_step

    class DemoToolkit(Toolkit):
        def __init__(self, *, env, state_dir):
            super().__init__(
                dashboard_events=NullDashboardEventSink(),
                state=EnvState(state_dir),
                memory=MemoryManager(tmp_path / "memory"),
            )
            self.env = (
                CapturingEnvClient(env, self.state) if mode == "evaluation" else env
            )
            self.add_tools(iter_tools(self))
            self.add_tool(
                replace(self.execute_action, action_source="direct"), replace=True
            )

        def get_env_state(self, *, command, result, elapsed_s) -> ToolResult:
            return ToolResult(data=result)

        @tool()
        def computed_step(self) -> ToolResult:
            """Step with computed action."""
            self.env.step([1])
            return ToolResult(data={"ok": True})

        @tool()
        def policy_step(self, prompt: str) -> ToolResult:
            """Step inside a policy prediction."""
            if mode == "evaluation":
                with self.env.prediction(prompt):
                    self.env.step([2])
                    self.env.step([3])
            else:
                self.env.step([2])
                self.env.step([3])
            return ToolResult(data={"ok": True})

        @tool()
        def execute_action(self, values: list[int]) -> ToolResult:
            """Direct action."""
            self.env.step(values)
            return ToolResult(data={"ok": True})

    events = NullDashboardEventSink()
    toolkit = DemoToolkit(env=raw_client, state_dir=tmp_path / "state")
    if record_trajectory:
        toolkit.state.start_task(
            instruction="step, predict, direct",
            config=Payload("json", {}),
        )

    calls = iter(
        [
            ("computed_step", {}),
            ("policy_step", {"prompt": "grasp"}),
            ("execute_action", {"values": [9]}),
            ("finish", {"status": "success", "summary": "done"}),
        ]
    )

    async def stream(messages, info):
        name, arguments = next(calls)
        yield {0: DeltaToolCall(name=name, json_args=json.dumps(arguments))}

    # Manual execution before/after API loop must not borrow an API call's identity.
    toolkit.execute_tool("computed_step", {})
    result = ApiAgentLoop(
        model=FunctionModel(stream_function=stream), dashboard_events=events
    ).solve(
        system_prompt="Use tools.",
        user_message="step, predict, direct",
        toolkit=toolkit,
        max_turns=4,
    )
    toolkit.resume_calls()
    toolkit.execute_tool("computed_step", {})

    assert result.error is None
    assert result.finish_result["status"] == "success"
    actions = toolkit.state.action_records()
    if not record_trajectory:
        assert toolkit.state.get_task() is None
        assert toolkit.state.planner_records() == []
        assert actions == []
        assert toolkit.state.prediction_records() == []
        assert not (tmp_path / "state" / "trajectories").exists()
        return
    if mode == "exploration":
        assert actions == [] and toolkit.state.prediction_records() == []
        return

    assert [a.source for a in actions] == ["tool_computed", "vla", "vla", "direct"]
    (prediction,) = toolkit.state.prediction_records()
    assert prediction.action_ids == [actions[1].action_id, actions[2].action_id]
    for name, group in (
        ("computed_step", actions[:1]),
        ("policy_step", actions[1:3]),
        ("execute_action", actions[3:]),
    ):
        tc = toolkit.state.get_tool_call(group[0].tool_call_id)
        assert tc.name == name
        assert all(a.tool_call_id == tc.tool_call_id for a in group)
        assert tc.tool_call_id in [
            t.tool_call_id for t in toolkit.state.get_planner(tc.planner_id).tool_calls
        ]
