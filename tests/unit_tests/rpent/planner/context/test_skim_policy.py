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

"""Offline learned-controller contracts, without model or simulator calls."""

import json

import pytest

from rpent.planner.context.skim.config import SkimConfig
from rpent.planner.context.skim.rl.controller import Thresholds
from rpent.planner.context.skim.rl.observation import observe
from rpent.planner.context.skim.strategy import SkimSelectionStrategy
from rpent.robots import get_robot_spec

torch = pytest.importorskip("torch")
from rpent.planner.context.skim.rl.policy import (  # noqa: E402 -- Torch is optional in the base test environment.
    MLPController,
    initialize,
    save_checkpoint,
)
from tests.unit_tests.rpent.planner.context.skim_support import _history  # noqa: E402


def observation():
    modalities = ("image", "text", "action")
    return observe(
        {m: [] for m in modalities},
        {m: (set(), set()) for m in modalities},
        set(modalities),
        {},
        Thresholds(0.2, 0.1, 0.1),
        0,
    )


def checkpoint(tmp_path):
    path = tmp_path / "policy.pt"
    save_checkpoint(initialize(Thresholds(0.2, 0.1, 0.1)), path)
    return path


@pytest.mark.parametrize("robot", ["dual_franka", "yam"])
def test_hardware_rejects_learned_policy(robot):

    with pytest.raises(ValueError, match="fixed Skim thresholds only"):
        SkimSelectionStrategy(
            SkimConfig(1, 1, 1, policy_checkpoint="unread.pt"),
            get_robot_spec(robot).skim_adapter(),
        )


def test_sampled_skim_stats_train_sac(tmp_path, monkeypatch):
    import asyncio
    import sys
    import time

    from rpent.dashboard.events import NullDashboardEventSink, StepRecordEvent
    from rpent.planner.context.skim.proxy import SkimProxy
    from rpent.planner.context.skim.rl.returns import CostRewardConfig
    from rpent.planner.context.skim.rl.reward import TotalSavingsRewardConfig
    from rpent.planner.context.skim.rl.sac import SACTrainer
    from rpent.planner.context.skim.rl.trajectory import TaskClock, from_stats, main
    from rpent.session.base import StepRecord

    path = checkpoint(tmp_path)
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "rho_image": 1,
                "rho_text": 1,
                "rho_action": 1,
                "policy_checkpoint": path.name,
                "sample": True,
                "seed": 13,
            }
        )
    )
    strategy = SkimSelectionStrategy(
        SkimConfig.from_file(config), get_robot_spec("libero").skim_adapter()
    )
    strategy.features.similarity = lambda a, b: 0.5
    proxy = SkimProxy(strategy)
    source = _history()
    del source["input"][2:4]
    usage = {"input_tokens": 100, "output_tokens": 20}

    event = {"type": "response.completed", "response": {"usage": usage, "id": "resp1"}}
    chunks = (b"data: ", json.dumps(event).encode() + b"\n\n")

    class Stream:
        status_code = 200
        headers = {"content-type": "text/event-stream"}

        async def aiter_bytes(self):
            for chunk in chunks:
                yield chunk

    async def http():
        stream = proxy._feedback(Stream(), proxy.stats[0], time.perf_counter())
        for chunk in chunks:
            assert await anext(stream) == chunk
        await stream.aclose()
        assert proxy.stats[0]["usage"] == usage

    clock = TaskClock(NullDashboardEventSink())
    clock.start()
    body = json.dumps(source).encode()
    first, row = proxy._rewrite(body, "")
    second, retry = proxy._rewrite(body, "")
    assert first == second
    proxy.stats.extend([row, retry])
    assert proxy.stats[1]["selection"]["decision"]["reused"]
    asyncio.run(http())
    proxy.stats[1].update(
        transport="websocket",
        terminal_event="response.completed",
        upstream_s=0.1,
        usage=usage,
        response_id="resp2",
    )
    rows = json.loads(json.dumps(proxy.stats))
    clock.emit(StepRecordEvent(StepRecord(0, {}, terminated=True), None))
    clock.emit(StepRecordEvent(StepRecord(1, {}, truncated=True), None))
    timing = clock.finish()
    assert timing["task_end_reason"] == "environment_terminated"
    outcome = {"environment_success": True, "agent_error": None, "timing": timing}
    trajectory = from_stats(rows, outcome, episode_id="demo")
    assert trajectory["audit_complete"]
    assert len(trajectory["decisions"]) == 1
    assert len(trajectory["decisions"][0]["attempts"]) == 2
    task = SACTrainer(MLPController(path), boundary="task")
    task.add(trajectory, TotalSavingsRewardConfig(10000, 60))
    assert task.update()["actor_updated"]
    trainer = SACTrainer(MLPController(path))
    trainer.add(trajectory, CostRewardConfig(1000))
    assert len(trainer.replay.actions) == 1
    assert trainer.update()["actor_updated"]
    updated = tmp_path / "updated.pt"
    trainer.export(updated)
    assert MLPController(updated).version != MLPController(path).version
    transcript = tmp_path / "transcript.json"
    output = tmp_path / "episode.json"
    transcript.write_text(
        json.dumps(
            {
                "stats": {"skim": rows, "skim_timing": timing},
                "environment_success": True,
                "error": None,
            }
        )
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "trajectory",
            "--transcript",
            str(transcript),
            "--episode-id",
            "demo",
            "--output",
            str(output),
        ],
    )
    main()
    assert json.loads(output.read_text()) == trajectory
    output.unlink()
    transcript.write_text(
        json.dumps(
            {**json.loads(transcript.read_text()), "cancelled_reason": "task_replaced"}
        )
    )
    with pytest.raises(SystemExit):
        main()
    assert not output.exists()
    del rows[0]["usage"]
    assert not from_stats(rows, outcome, episode_id="demo")["audit_complete"]


@pytest.mark.parametrize("robot", ["libero", "robocasa"])
def test_learned_thresholds_use_the_fixed_selector(tmp_path, robot):

    factory = get_robot_spec(robot).skim_adapter
    learned = SkimSelectionStrategy(
        SkimConfig(1, 1, 1, policy_checkpoint=str(checkpoint(tmp_path))), factory()
    )
    request = _history()
    for item in request["input"]:
        if robot == "robocasa" and isinstance(item.get("output"), list):
            block = item["output"][0]
            value = json.loads(block["text"])
            value["images"] = [
                {"camera": "agentview"},
                {"camera": "navview"},
                {"camera": "wrist"},
            ]
            block["text"] = json.dumps(value)
    learned.features.similarity = lambda a, b: 0.5
    actual = learned.compact_request(request)
    rho = learned.last_stats["decision"]["thresholds"]
    fixed = SkimSelectionStrategy(
        SkimConfig(rho["image"], rho["text"], rho["action"], rho_memory=rho["memory"]),
        factory(),
    )
    fixed.features.similarity = learned.features.similarity
    assert learned.last_stats["images"]["candidates"] > 0
    assert actual == fixed.compact_request(request)


def test_incompatible_stage_weights_fail_before_inference(tmp_path):

    path = checkpoint(tmp_path)
    data = torch.load(path, weights_only=True)
    data["feature_version"] += "-pure-stage7-v3"
    torch.save(data, path)
    with pytest.raises(ValueError, match="schema/version mismatch"):
        MLPController(path)


def test_policy_feedback_commits_only_after_selection(tmp_path, monkeypatch):
    from math import log1p

    from .skim_support import _memory_request

    config = SkimConfig(
        1, 1, 1, policy_checkpoint=str(checkpoint(tmp_path)), sample=True
    )
    adapter = get_robot_spec("libero").skim_adapter()
    strategy = SkimSelectionStrategy(config, adapter)
    request, _ = _memory_request(
        "/memory/global/cup.md", "## Hold\nGrip.\n## Release\nOpen.\n"
    )

    def fail(*args):
        raise ValueError("failed selection")

    with monkeypatch.context() as patch:
        patch.setattr(strategy, "_images", fail)
        with pytest.raises(ValueError, match="failed selection"):
            strategy.compact_request(request)
    assert strategy.policy.count == 0
    strategy.features.similarity = lambda a, b: 0.5
    strategy.compact_request({**request, "type": "response.create"})
    assert strategy.last_stats["memory"]["candidates"] == 2
    reference = SkimSelectionStrategy(config, adapter)
    reference.features.similarity = strategy.features.similarity
    reference.compact_request(request)
    assert strategy.last_stats["decision"] == reference.last_stats["decision"]
    strategy.compact_request({**request, "stream": True, "stream_options": {}})
    assert strategy.last_stats["decision"]["reused"]
    strategy.compact_request({**request, "model": "changed"})
    obs = strategy.last_stats["decision"]["observation"]
    values = dict(zip(obs["names"], obs["values"], strict=True))
    assert len(values) == 66
    assert values["memory.blocks_log"] == log1p(2)
    assert values["memory.previous_relevance_mean"] == 0.5
    for key in (
        "image.previous_score_missing",
        "action.previous_event_missing",
        "action.previous_score_missing",
    ):
        assert values[key] == 0
    with pytest.raises(ValueError, match="fixed_memory"):
        SkimSelectionStrategy(
            SkimConfig(
                1, 1, 1, policy_checkpoint=config.policy_checkpoint, fixed_memory=True
            ),
            adapter,
        )
