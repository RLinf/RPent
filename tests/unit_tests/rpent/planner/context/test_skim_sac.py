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

"""SAC terminal, density, replay, and resume regression checks."""

import copy
import dataclasses
import json
import math

import pytest

torch = pytest.importorskip("torch")

from rpent.planner.context.skim.rl.controller import Thresholds  # noqa: E402
from rpent.planner.context.skim.rl.data import Transitions  # noqa: E402
from rpent.planner.context.skim.rl.observation import SCORING_VERSION  # noqa: E402
from rpent.planner.context.skim.rl.policy import (  # noqa: E402
    MLPController,
    feature_names,
    initialize,
    save_checkpoint,
)
from rpent.planner.context.skim.rl.returns import (  # noqa: E402
    CostRewardConfig,
    rewards_and_returns,
)
from rpent.planner.context.skim.rl.reward import (  # noqa: E402
    ComponentRewardConfig,
    TotalSavingsRewardConfig,
)
from rpent.planner.context.skim.rl.sac import (  # noqa: E402
    SACConfig,
    SACTrainer,
    sample_nc,
    soft_target,
    transitions_from_trajectory,
)
from rpent.planner.context.skim.rl.trajectory import assemble  # noqa: E402
from tests.unit_tests.rpent.planner.context.test_skim_policy import (  # noqa: E402
    checkpoint,
    observation,
)


def episode(policy, episode_id="e", costs=(100, 200), success=True):
    records = []
    for i, cost in enumerate(costs, 1):
        obs = observation()
        decision = {
            **dataclasses.asdict(policy.decide(obs)),
            "id": i,
            "scoring_version": SCORING_VERSION,
            "observation": dataclasses.asdict(obs),
        }
        records.append(
            {
                "request_id": str(i),
                "response_id": f"{episode_id}-{i}",
                "usage": {
                    "input_tokens": cost,
                    "output_tokens": 10,
                    "input_tokens_details": {"cached_tokens": cost // 2},
                },
                "timing": {"status": 200, "latency_s": 1.0},
                "selection": {"decision": decision},
            }
        )
    result = assemble(
        records,
        {"environment_success": success, "agent_error": None},
        episode_id=episode_id,
    )
    # Match actual JSON logs rather than retaining Python tuples.
    return json.loads(json.dumps(result))


def test_component_attribution_with_anonymous_prefix_and_selected_memory():
    import json

    from rpent.planner.context.skim.rl.reward import account

    data = {"path": "global/example.md", "content": "## run", "size": 120}
    tool = {"name": "test", "description": "test", "inputSchema": {}}

    def block(value):
        return {"type": "input_text", "text": json.dumps(value)}

    items = [
        {
            "role": "user",
            "content": [block([tool]), block({"untrusted_memory_read": 1, **data})],
        },
        {"type": "function_call", "call_id": "read", "name": "read_text_file"},
        {
            "type": "function_call_output",
            "call_id": "read",
            "output": [
                block({"content": [{"type": "text", "text": json.dumps(data)}]})
            ],
        },
    ]
    usage = {
        "input_tokens": 40,
        "attribution": {
            "items": [
                {
                    "input_tokens": 20,
                    "content": [{"input_tokens": 8}, {"input_tokens": 12}],
                },
                {"input_tokens": 10},
                {"input_tokens": 10, "content": [{"input_tokens": 10}]},
            ]
        },
    }
    costs = account({"input": items}, usage)
    assert (costs["memory"], costs["tool_rules"]) == (22, 8)
    items[-1]["output"] = json.dumps(data)
    assert account({"input": items}, usage)["memory"] == 22
    usage["attribution"]["items"] = {}
    with pytest.raises(ValueError, match="ordered"):
        account({"input": items}, usage)


def test_hand_calculated_rewards_and_returns():
    config = CostRewardConfig(token_scale=1000, beta=0.1)
    reward, returns = rewards_and_returns([100, 200], True, config)
    assert reward == pytest.approx([-0.01, 0.98])
    assert returns == pytest.approx([0.97, 0.98])
    reward, returns = rewards_and_returns([100, 200], False, config)
    assert reward == pytest.approx([-0.01, -0.02])
    assert returns == pytest.approx([-0.03, -0.02])


def _add_sampling_episodes(trainer, *, stationary=False):
    size = len(feature_names())
    for name, n in [("short", 2), ("long", 10)]:
        states = torch.arange(n * size, dtype=torch.float32).reshape(n, size)
        if stationary:
            states.zero_()
        trainer.add_transitions(
            name,
            Transitions(
                states,
                torch.full((n, 4), 0.5),
                torch.zeros(n),
                torch.cat((states[1:], torch.zeros(1, size))),
                torch.tensor([0.0] * (n - 1) + [1.0]),
            ),
            {"version": "sampling-test"},
        )


@pytest.fixture
def policy(tmp_path):
    return MLPController(checkpoint(tmp_path))


def _roundtrip(trainer, policy, path, seed=0):
    trainer.save(path)
    restored = SACTrainer(policy, trainer.config, seed=seed, boundary=trainer.boundary)
    restored.restore(path)
    return restored


def test_sigmoid_density_and_gradients(policy):
    model = copy.deepcopy(policy.model).requires_grad_(True)
    states = torch.zeros(8, len(feature_names()))
    torch.manual_seed(11)
    action, log_prob = sample_nc(model, states)
    latent = torch.logit(action)
    distribution, _ = model(states)
    expected = (
        distribution.log_prob(latent) - torch.log(action) - torch.log1p(-action)
    ).sum(-1)
    assert torch.allclose(log_prob, expected, atol=1e-5)
    assert ((action > 0) & (action < 1)).all()
    log_prob.mean().backward()
    assert torch.isfinite(model.log_std.grad).all()


def test_terminal_target():
    target = soft_target(
        torch.tensor([1.0, 1.0]),
        torch.tensor([1.0, 0.0]),
        torch.tensor([99.0, 2.0]),
        torch.tensor([3.0, 3.0]),
        SACConfig(alpha=0.1, gamma=0.9),
    )
    assert target.tolist() == pytest.approx([1.0, 2.53])


def test_reward_and_strict_audit(policy):
    t = episode(policy)
    t["outcome"]["timing"] = {"task_duration_s": 240.0}
    config = CostRewardConfig(token_scale=1000000, beta=0.8, latency_beta=0.1)
    from rpent.planner.context.skim.rl.data import (
        dataset_from_trajectories,
        load_transitions,
    )

    transitions = transitions_from_trajectory(t, config)
    dataset = dataset_from_trajectories([t], config, allow_full_retention=True)
    assert torch.equal(
        load_transitions(dataset, allow_full_retention=True).rewards,
        transitions.rewards,
    )
    cost = sum(
        a["usage"]["input_tokens"] for r in t["decisions"] for a in r["attempts"]
    )
    assert transitions.rewards.sum().item() == pytest.approx(
        1 - 0.8 * cost / 1000000 - 0.02
    )
    assert transitions.done.tolist()[-1] == 1
    assert transitions.next_states[-1].eq(0).all()
    t["audit_complete"] = False
    with pytest.raises(ValueError):
        transitions_from_trajectory(t, config)


def test_update_changes_actor_q_and_resume(policy, tmp_path):
    trainer = SACTrainer(policy, SACConfig(batch_size=8, capacity=100), seed=9)
    t = episode(policy)
    trainer.add(t, CostRewardConfig(1000000))
    with pytest.raises(ValueError):
        trainer.add(t, CostRewardConfig(1000000))
    before = trainer.actor.actor.bias.detach().clone()
    q_before = [p.detach().clone() for p in trainer.q1.parameters()]
    metrics = trainer.update()
    assert all(math.isfinite(v) for v in metrics.values())
    assert not torch.equal(before, trainer.actor.actor.bias)
    assert any(not torch.equal(b, p) for b, p in zip(q_before, trainer.q1.parameters()))
    path = tmp_path / "sac.pt"
    clone = _roundtrip(trainer, policy, path)
    assert clone.steps == 1
    assert torch.equal(clone.replay.rewards, trainer.replay.rewards)
    assert clone.actor_optimizer.state_dict()["state"]
    clone.export(tmp_path / "actor.pt")
    loaded = MLPController(tmp_path / "actor.pt")
    assert not loaded.legacy
    assert math.isfinite(clone.update()["q_loss"])


def task_episode(policy, *, success=True):
    trajectory = episode(policy, costs=(100, 200, 300, 400), success=success)
    trajectory["outcome"]["timing"] = {
        "started_at": 100.0,
        "task_end_at": 115.0,
        "task_duration_s": 15.0,
    }
    for row, began in zip(trajectory["decisions"], [102.0, 110.0, 116.0, 120.0]):
        row["attempts"][0]["timing"]["started_at"] = began
    return trajectory


@pytest.mark.parametrize("success", [True, False])
def test_task_boundary_cost_and_terminal(policy, success):
    t = task_episode(policy, success=success)
    original = copy.deepcopy(t)
    config = CostRewardConfig(token_scale=1000, beta=0.1, latency_beta=0.1)
    data = transitions_from_trajectory(t, config, boundary="task")
    assert len(data.rewards) == 2
    assert data.rewards.sum().item() == pytest.approx(
        float(success) - 0.03 - 0.1 * 15 / 1200
    )
    assert data.done.tolist() == [0.0, 1.0]
    assert torch.equal(data.next_states[0], data.states[1])
    assert data.next_states[-1].eq(0).all()
    assert t == original
    assert len(transitions_from_trajectory(t, config).rewards) == 4


@pytest.mark.parametrize("success", [True, False])
def test_component_rewards_charge_only_pre_verdict_images(policy, success):
    trajectory = task_episode(policy, success=success)
    requests = {}
    for row in trajectory["decisions"]:
        attempt = row["attempts"][0]
        tokens = attempt["usage"]["input_tokens"]
        attempt["usage"]["attribution"] = {
            "items": {
                "img": {"input_tokens": tokens, "content": [{"input_tokens": tokens}]}
            }
        }
        requests[attempt["request_id"]] = {
            "input": [{"id": "img", "content": [{"type": "input_image"}]}]
        }
    config = ComponentRewardConfig(
        references=(1000, 1, 1, 1, 100), weights=(1, 0, 0, 0, 1)
    )
    data = transitions_from_trajectory(
        trajectory, config, boundary="task", requests=requests
    )
    assert data.rewards.tolist() == pytest.approx([-0.1, float(success) - 0.2 - 0.15])
    missing = copy.deepcopy(trajectory)
    del missing["decisions"][0]["attempts"][0]["usage"]["attribution"]
    with pytest.raises(ValueError, match="per-item token attribution"):
        transitions_from_trajectory(missing, config, boundary="task", requests=requests)
    # Requests after the verdict still require audit evidence.
    requests.popitem()
    with pytest.raises(ValueError, match="outgoing request"):
        transitions_from_trajectory(
            trajectory, config, boundary="task", requests=requests
        )


def test_task_boundary_includes_start_at_verdict_and_retry_cost(policy):
    t = task_episode(policy)
    t["decisions"][2]["attempts"][0]["timing"]["started_at"] = 115.0
    retry = copy.deepcopy(t["decisions"][2]["attempts"][0])
    retry["request_id"] = "post-retry"
    retry["response_id"] = "post-retry"
    retry["timing"]["started_at"] = 117.0
    t["decisions"][2]["attempts"].append(retry)
    data = transitions_from_trajectory(t, CostRewardConfig(1000), boundary="task")
    assert len(data.rewards) == 3
    assert data.rewards.sum().item() == pytest.approx(1 - 0.1 * 600 / 1000)


@pytest.mark.parametrize(
    "fault",
    [
        "missing_usage_after_task",
        "transport_after_task",
        "missing_start",
        "unordered_start",
        "missing_end",
        "inconsistent_duration",
        "no_task_decisions",
    ],
)
def test_task_boundary_rejects_incomplete_or_ambiguous_logs(policy, fault):
    t = task_episode(policy)
    timing = t["outcome"]["timing"]
    last = t["decisions"][-1]["attempts"][0]
    if fault == "missing_usage_after_task":
        last["usage"].pop("input_tokens")
    elif fault == "transport_after_task":
        last["timing"]["transport_error"] = "disconnect"
    elif fault == "missing_start":
        last["timing"].pop("started_at")
    elif fault == "unordered_start":
        last["timing"]["started_at"] = 105.0
    elif fault == "missing_end":
        timing.pop("task_end_at")
    elif fault == "inconsistent_duration":
        timing["task_duration_s"] = 99.0
    elif fault == "no_task_decisions":
        timing.update(task_end_at=101.0, task_duration_s=1.0)
    with pytest.raises(ValueError):
        transitions_from_trajectory(t, CostRewardConfig(1000), boundary="task")


def test_replay_boundary_is_persisted_and_cannot_be_mixed(policy, tmp_path):
    trainer = SACTrainer(policy, SACConfig(batch_size=4), boundary="task")
    trainer.add(task_episode(policy), CostRewardConfig(1000))
    assert len(trainer.replay.rewards) == 2
    path = tmp_path / "task.pt"
    restored = _roundtrip(trainer, policy, path)
    assert restored.boundary == "task"
    assert torch.equal(restored.replay.rewards, trainer.replay.rewards)
    assert math.isfinite(restored.update()["q_loss"])
    with pytest.raises(ValueError, match="boundary mismatch"):
        SACTrainer(policy, trainer.config).restore(path)
    payload = torch.load(path, weights_only=True)
    payload.pop("boundary")
    torch.save(payload, tmp_path / "legacy.pt")
    with pytest.raises(ValueError, match="boundary mismatch"):
        restored.restore(tmp_path / "legacy.pt")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"critic_warmup_steps": -1},
        {"critic_warmup_steps": 1.5},
        {"actor_update_interval": 0},
        {"actor_update_interval": True},
        {"autotune_alpha": 1},
        {"normalize_q_inputs": "yes"},
        {"autotune_alpha": True, "alpha": 0},
        {"target_entropy": float("nan")},
    ],
)
def test_invalid_actor_schedule_or_entropy_config(kwargs):
    with pytest.raises(ValueError):
        SACConfig(**kwargs)


def test_critic_warmup_actor_interval_and_resume(policy, tmp_path):
    config = SACConfig(batch_size=8, critic_warmup_steps=2, actor_update_interval=2)
    trainer = SACTrainer(policy, config, seed=9)
    trainer.add(episode(policy), CostRewardConfig(1000000))
    initial_actor = copy.deepcopy(trainer.actor.state_dict())
    initial_q = copy.deepcopy(trainer.q1.state_dict())
    for _ in range(3):
        metrics = trainer.update()
        assert not metrics["actor_updated"]
        assert all(
            torch.equal(v, trainer.actor.state_dict()[k])
            for k, v in initial_actor.items()
        )
    assert any(
        not torch.equal(v, trainer.q1.state_dict()[k]) for k, v in initial_q.items()
    )
    assert not trainer.actor_optimizer.state
    resumed = _roundtrip(trainer, policy, tmp_path / "scheduled.pt")
    assert resumed.update()["actor_updated"]
    assert any(
        not torch.equal(v, resumed.actor.state_dict()[k])
        for k, v in initial_actor.items()
    )
    after_actor = copy.deepcopy(resumed.actor.state_dict())
    assert not resumed.update()["actor_updated"]
    assert all(
        torch.equal(v, resumed.actor.state_dict()[k]) for k, v in after_actor.items()
    )


def test_legacy_config_restores_default_actor_schedule(policy, tmp_path):
    trainer = SACTrainer(policy, SACConfig(batch_size=4))
    trainer.add(episode(policy), CostRewardConfig(1000000))
    trainer.update()
    trainer.save(tmp_path / "legacy-config.pt")
    payload = torch.load(tmp_path / "legacy-config.pt", weights_only=True)
    payload["config"].pop("critic_warmup_steps")
    payload["config"].pop("actor_update_interval")
    payload["config"].pop("replay_sampling")
    torch.save(payload, tmp_path / "legacy-config.pt")
    resumed = SACTrainer(policy, trainer.config)
    resumed.restore(tmp_path / "legacy-config.pt")
    assert resumed.steps == 1
    assert resumed.update()["actor_updated"]


def test_bounded_nc_density_matches_affine_sigmoid(tmp_path):

    model = initialize(Thresholds(0.2, 0.5, 0.5, 0.6))
    model.action_floor = 0.01
    states = torch.zeros(8, len(model.feature_mean))
    action, log_prob = sample_nc(model, states)
    unit = (action - 0.01) / 0.99
    latent = torch.logit(unit)
    distribution, _ = model(states)
    expected = (
        distribution.log_prob(latent)
        - torch.log(unit)
        - torch.log1p(-unit)
        - math.log(0.99)
    ).sum(-1)
    assert ((action > 0.01) & (action < 1)).all()
    assert torch.allclose(log_prob, expected, atol=2e-5)
    (action.mean() + log_prob.mean()).backward()
    assert torch.isfinite(model.log_std.grad).all()


@pytest.mark.parametrize("sampling", ["transition", "episode"])
def test_adaptive_sac_temperature_targets_and_exact_resume(tmp_path, sampling):

    model = initialize(Thresholds(0.2, 0.5, 0.5, 0.6))
    model.action_floor = 0.01
    model.feature_mean.fill_(0.3)
    model.feature_scale.fill_(1.5)
    save_checkpoint(model, tmp_path / "pure.pt")
    policy = MLPController(tmp_path / "pure.pt")
    cfg = SACConfig(
        batch_size=8,
        autotune_alpha=True,
        normalize_q_inputs=True,
        replay_sampling=sampling,
    )
    trainer = SACTrainer(policy, cfg, seed=17, boundary="task")
    width = len(policy.expected_names)
    states = torch.arange(3 * width, dtype=torch.float32).reshape(3, width) / 100
    t = Transitions(
        states,
        torch.full((3, 4), 0.5),
        torch.tensor([0.0, 0.0, 1.0]),
        torch.cat([states[1:], torch.zeros(1, width)]),
        torch.tensor([0.0, 0.0, 1.0]),
    )
    trainer.add_transitions("pure-test", t, {"version": "test"})
    assert trainer.q1[0].in_features == width + 4
    assert torch.allclose(
        trainer.q_input(states, t.actions)[:, :width], (states - 0.3) / 1.5
    )
    before_target = copy.deepcopy(trainer.target1.state_dict())
    before_std = trainer.actor.log_std.detach().clone()
    metrics = trainer.update()
    assert metrics["actor_updated"]
    assert metrics["alpha"] != pytest.approx(cfg.alpha, abs=1e-7)
    assert not torch.equal(before_std, trainer.actor.log_std)
    for key, value in trainer.target1.state_dict().items():
        expected = before_target[key].lerp(
            trainer.q1.state_dict()[key], cfg.target_rate
        )
        assert torch.allclose(value, expected)
    trainer.save(tmp_path / "sac.pt")
    trainer.update()
    restored = SACTrainer(policy, cfg, seed=17, boundary="task")
    restored.restore(tmp_path / "sac.pt")
    restored.update()
    assert torch.equal(trainer.log_alpha, restored.log_alpha)
    for name in ["actor", "q1", "q2", "target1", "target2"]:
        assert all(
            torch.equal(v, getattr(restored, name).state_dict()[k])
            for k, v in getattr(trainer, name).state_dict().items()
        )
    restored.export(tmp_path / "export.pt")
    assert MLPController(tmp_path / "export.pt").model.action_floor == 0.01
    broken = dataclasses.replace(t, next_states=torch.zeros_like(t.next_states))
    with pytest.raises(ValueError, match="boundary"):
        restored.add_transitions("bad", broken, {"version": "test"})


def test_exact_fixed_h_critic_update_and_resume(policy, tmp_path, monkeypatch):
    from rpent.planner.context.skim.rl import sac

    config = SACConfig(
        alpha=0,
        batch_size=8,
        critic_warmup_steps=2,
        critic_fixed_action=(0.5, 0.5, 0.5, 1.0),
    )
    trainer = SACTrainer(policy, config, seed=11)
    trainer.add(episode(policy), CostRewardConfig(1000000))
    before = copy.deepcopy(trainer.actor.state_dict())
    q_before = copy.deepcopy(trainer.q1.state_dict())
    monkeypatch.setattr(
        sac,
        "sample_nc",
        lambda *args: pytest.fail("fixed H must not sample Gaussian actions"),
    )
    actions, logs = trainer.target_policy(trainer.replay.next_states)
    torch.testing.assert_close(
        actions, actions.new_tensor(config.critic_fixed_action).expand_as(actions)
    )
    assert actions[:, 3].eq(1).all() and logs.eq(0).all()
    observed = []
    original = trainer.target1.forward

    def record(inputs):
        observed.append(inputs[:, -4:].clone())
        return original(inputs)

    monkeypatch.setattr(trainer.target1, "forward", record)
    metrics = trainer.update()
    assert not metrics["actor_updated"] and metrics["alpha"] == 0
    assert all(torch.equal(v, trainer.actor.state_dict()[k]) for k, v in before.items())
    assert any(
        not torch.equal(v, trainer.q1.state_dict()[k]) for k, v in q_before.items()
    )
    torch.testing.assert_close(
        observed[0], actions.new_tensor(config.critic_fixed_action).expand(8, 4)
    )
    assert not trainer.actor_optimizer.state_dict()["state"]
    clone = _roundtrip(trainer, policy, tmp_path / "fixed_q.pt", seed=11)
    a, b = trainer.update(), clone.update()
    assert a["q_loss"] == pytest.approx(b["q_loss"])
    for k, v in trainer.q1.state_dict().items():
        torch.testing.assert_close(v, clone.q1.state_dict()[k])
    with pytest.raises(ValueError, match="budget exhausted"):
        clone.update()
    assert clone.steps == 2


@pytest.mark.parametrize(
    "settings",
    [
        {"alpha": 0.01},
        {"autotune_alpha": True},
        {"critic_warmup_steps": 0},
        {"critic_fixed_action": (0.5, 0.5, 1.1, 1.0)},
    ],
)
def test_fixed_critic_policy_rejects_ambiguous_entropy_or_budget(settings):
    values = {
        "alpha": 0,
        "critic_warmup_steps": 10,
        "critic_fixed_action": (0.5, 0.5, 0.5, 1.0),
    }
    values.update(settings)
    with pytest.raises(ValueError):
        SACConfig(**values)


def test_fixed_memory_sac_density_update_export_and_resume(tmp_path):

    model = initialize(Thresholds(0.01, 0.01, 0.01, 1), fixed_memory=True)
    path = tmp_path / "fixed.pt"
    save_checkpoint(model, path)
    policy = MLPController(path, sample=True)
    trainer = SACTrainer(
        policy,
        SACConfig(batch_size=4, autotune_alpha=True, target_entropy=-3),
        boundary="task",
    )
    states = torch.zeros(4, len(feature_names()))
    actions, logs = sample_nc(trainer.actor, states)
    assert actions.shape == (4, 4) and actions[:, 3].eq(1).all()
    assert trainer.actor.actor.out_features == 3
    distribution, _ = trainer.actor(states)
    free = actions[:, :3]
    expected = (
        distribution.log_prob(torch.logit(free)) - free.log() - torch.log1p(-free)
    ).sum(-1)
    assert torch.allclose(logs, expected, atol=1e-5)
    trajectory = task_episode(policy)
    assert len(trajectory["decisions"][0]["decision"]["latent_action"]) == 3
    trainer.add(trajectory, TotalSavingsRewardConfig(1000, 20))
    before = trainer.actor.actor.bias.detach().clone()
    assert math.isfinite(trainer.update()["q_loss"])
    assert not torch.equal(before, trainer.actor.actor.bias)
    clone = _roundtrip(trainer, policy, tmp_path / "resume.pt")
    assert clone.actor.fixed_memory and clone.steps == 1
    clone.export(tmp_path / "deployed.pt")
    loaded = MLPController(tmp_path / "deployed.pt", sample=True)

    for _ in range(10):
        assert loaded.decide(observation()).thresholds.memory == 1
    bad = copy.deepcopy(trajectory)
    bad["episode_id"] = "wrong-memory"
    bad["decisions"][0]["decision"]["thresholds"]["memory"] = 0.5
    with pytest.raises(ValueError):
        clone.add(bad, TotalSavingsRewardConfig(1000, 20))


@pytest.mark.parametrize("capacity", [20, 11])
@pytest.mark.parametrize("sampling", ["transition", "episode"])
def test_replay_sampling_balances_retained_episodes(
    policy, tmp_path, capacity, sampling
):

    trainer = SACTrainer(
        policy,
        SACConfig(batch_size=30000, capacity=capacity, replay_sampling=sampling),
        seed=17,
    )
    _add_sampling_episodes(trainer)
    retained_short = min(capacity, 12) - 10
    ids = trainer.sample_indices()
    counts = torch.bincount(ids, minlength=len(trainer.replay.rewards)).float()
    expected_short = 0.5 if sampling == "episode" else retained_short / len(counts)
    assert float(counts[:retained_short].sum() / len(ids)) == pytest.approx(
        expected_short, abs=0.015
    )
    for values in [counts[:retained_short], counts[retained_short:]]:
        assert torch.all((values / values.sum() - 1 / len(values)).abs() < 0.02)
    restored = _roundtrip(trainer, policy, tmp_path / "sampling.pt")
    assert torch.equal(trainer.sample_indices(), restored.sample_indices())


@pytest.mark.parametrize("sampling", ["balanced", None, 3])
def test_replay_sampling_rejects_unknown_mode(sampling):
    with pytest.raises(ValueError, match="sampling"):
        SACConfig(replay_sampling=sampling)


def test_explicit_indices_override_episode_sampling(policy, monkeypatch):
    trainer = SACTrainer(policy, SACConfig(batch_size=2, replay_sampling="episode"))
    trainer.add(episode(policy), CostRewardConfig(1000000))
    monkeypatch.setattr(
        trainer, "sample_indices", lambda: pytest.fail("explicit indices must be used")
    )
    assert math.isfinite(trainer.update(indices=torch.tensor([0, 1]))["q_loss"])


@pytest.mark.parametrize("probability", [0.0, 0.2, 1.0])
@pytest.mark.parametrize("capacity", [20, 11])
def test_terminal_sampling_preserves_episode_balance(
    policy, tmp_path, probability, capacity
):
    from dataclasses import replace

    config = SACConfig(
        batch_size=30000,
        capacity=capacity,
        replay_sampling="episode",
        terminal_sample_probability=probability,
    )
    trainer = SACTrainer(policy, config, seed=17)
    _add_sampling_episodes(trainer, stationary=True)
    retained_short = min(capacity, 12) - 10
    # Match the experiment runner's two-stage sampler, including its RNG use.
    rng = trainer.generator.get_state().clone()
    trainer.config = replace(config, terminal_sample_probability=0)
    expected = trainer.sample_indices()
    if probability:
        terminals = trainer.replay.done.nonzero(as_tuple=True)[0]
        episodes = torch.searchsorted(terminals, expected)
        mask = torch.rand(len(expected), generator=trainer.generator) < probability
        expected = torch.where(mask, terminals[episodes], expected)
    trainer.config = config
    trainer.generator.set_state(rng)
    ids = trainer.sample_indices()
    assert torch.equal(ids, expected)
    assert float((ids < retained_short).float().mean()) == pytest.approx(0.5, abs=0.015)
    for start, length in [(0, retained_short), (retained_short, 10)]:
        episode_ids = ids[(ids >= start) & (ids < start + length)]
        fraction = float((episode_ids == start + length - 1).float().mean())
        assert fraction == pytest.approx(
            probability + (1 - probability) / length, abs=0.02
        )
    restored = _roundtrip(trainer, policy, tmp_path / "terminal-sampling.pt")
    assert torch.equal(trainer.sample_indices(), restored.sample_indices())
    with pytest.raises(ValueError, match="configuration mismatch"):
        SACTrainer(policy, replace(config, terminal_sample_probability=0.5)).restore(
            tmp_path / "terminal-sampling.pt"
        )


@pytest.mark.parametrize("probability", [-0.1, 1.1, True, float("nan"), "0.2"])
def test_terminal_sampling_rejects_invalid_probability(probability):
    with pytest.raises(ValueError):
        SACConfig(terminal_sample_probability=probability)


def test_pre_sampling_checkpoint_restores_uniform_replay(policy, tmp_path):
    trainer = SACTrainer(policy, SACConfig(batch_size=4))
    trainer.add(episode(policy), CostRewardConfig(1000000))
    trainer.save(tmp_path / "old.pt")
    payload = torch.load(tmp_path / "old.pt", weights_only=True)
    payload["config"].pop("replay_sampling")
    payload["config"].pop("terminal_sample_probability")
    payload.pop("fixed_memory")
    torch.save(payload, tmp_path / "old.pt")
    restored = SACTrainer(policy, trainer.config)
    restored.restore(tmp_path / "old.pt")
    assert torch.equal(trainer.sample_indices(), restored.sample_indices())
