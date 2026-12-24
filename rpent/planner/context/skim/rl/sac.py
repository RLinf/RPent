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

"""SAC for four context-retention thresholds; robot actions are unchanged.

Twin-Q and entropy-regularized backups follow Haarnoja et al. (2018).
The existing latent Gaussian Actor is squashed with sigmoid into NC in (0,1).
Entropy and Q operate in NC space, not latent space.
"""

import copy
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import torch
from torch.nn import functional as F

from .data import Transitions, validated_trajectories
from .observation import SCORING_VERSION
from .policy import (
    MLPController,
    feature_names,
    save_checkpoint,
    value_network,
    vla_flags,
)
from .returns import CostRewardConfig, rewards_and_returns
from .reward import (
    ComponentRewardConfig,
    TotalSavingsRewardConfig,
    account,
    component_reward,
)


@dataclass(frozen=True)
class SACConfig:
    learning_rate: float = 3e-4
    alpha: float = 0.05
    gamma: float = 1.0
    target_rate: float = 0.005
    batch_size: int = 64
    capacity: int = 100000
    critic_warmup_steps: int = 0
    actor_update_interval: int = 1
    autotune_alpha: bool = False
    target_entropy: float = -4.0
    normalize_q_inputs: bool = False
    critic_model: str = "mlp"
    critic_fixed_action: tuple[float, float, float, float] | None = None
    replay_sampling: str = "transition"
    terminal_sample_probability: float = 0.0

    def __post_init__(self):
        vals = asdict(self)
        if vals.pop("replay_sampling") not in ("transition", "episode"):
            raise ValueError("unknown replay sampling mode")
        if vals.pop("critic_model") not in ("mlp", "cost_residual"):
            raise ValueError("unknown critic model")
        fixed = vals.pop("critic_fixed_action")
        if fixed is not None:
            if (
                not isinstance(fixed, (tuple, list))
                or len(fixed) != 4
                or any(
                    type(v) not in (int, float)
                    or not math.isfinite(v)
                    or not 0 < v <= 1
                    for v in fixed
                )
                or self.alpha != 0
                or self.autotune_alpha
                or self.critic_warmup_steps < 1
            ):
                raise ValueError(
                    "fixed critic policy requires four NCs, zero entropy and a warmup budget"
                )
        for key in ("autotune_alpha", "normalize_q_inputs"):
            if type(vals.pop(key)) is not bool:
                raise ValueError(f"{key} must be boolean")
        if self.autotune_alpha and self.alpha <= 0:
            raise ValueError("automatic entropy tuning requires positive initial alpha")
        if any(
            type(v) not in (int, float) or not math.isfinite(v) for v in vals.values()
        ):
            raise ValueError("SAC configuration must be finite")
        if not 0 <= self.terminal_sample_probability <= 1:
            raise ValueError("terminal sample probability must be in [0, 1]")
        if not (
            self.learning_rate > 0
            and self.alpha >= 0
            and 0 <= self.gamma <= 1
            and 0 < self.target_rate <= 1
        ):
            raise ValueError("invalid SAC configuration")
        if (
            type(self.batch_size) is not int
            or type(self.capacity) is not int
            or min(self.batch_size, self.capacity) < 1
        ):
            raise ValueError("batch size and capacity must be positive integers")
        if (
            type(self.critic_warmup_steps) is not int
            or self.critic_warmup_steps < 0
            or type(self.actor_update_interval) is not int
            or self.actor_update_interval < 1
        ):
            raise ValueError(
                "warmup must be a nonnegative integer and Actor interval positive"
            )


def sample_nc(actor, states):
    """Reparameterized sample and sigmoid-Jacobian corrected log density."""
    distribution, _ = actor(states)
    latent = distribution.rsample()
    action = actor.nc_from_latent(latent)
    log_jacobian = (
        F.logsigmoid(latent)
        + F.logsigmoid(-latent)
        + math.log(actor.action_ceiling - actor.action_floor)
    )
    log_prob = (distribution.log_prob(latent) - log_jacobian).sum(-1)
    return action, log_prob


def soft_target(reward, done, next_q, next_log_prob, config, *, alpha=None):
    """No value or entropy bootstrap at terminal session boundaries."""
    temperature = config.alpha if alpha is None else alpha
    return reward + config.gamma * (1 - done) * (next_q - temperature * next_log_prob)


def transitions_from_trajectory(
    trajectory: dict,
    reward_config: CostRewardConfig | ComponentRewardConfig | TotalSavingsRewardConfig,
    *,
    boundary: str = "agent",
    requests: dict[str, dict] | None = None,
) -> Transitions:
    """Validate the full audit, optionally terminate training at the native verdict.

    Task mode charges whole requests started no later than task_end_at. It keeps
    raw audit records intact and never accepts incomplete post-task evidence.
    """
    savings = isinstance(reward_config, TotalSavingsRewardConfig)
    components = isinstance(reward_config, ComponentRewardConfig)
    if savings and boundary != "task":
        raise ValueError("total savings reward requires task boundary")
    if components:
        if boundary != "task":
            raise ValueError("success component reward requires task boundary")
        if requests is None:
            raise ValueError("outgoing request payloads required for component reward")
    if boundary not in {"agent", "task"}:
        raise ValueError("boundary must be agent or task")
    token_config = (
        CostRewardConfig(1000000, beta=0)
        if savings or components
        else CostRewardConfig(reward_config.token_scale, reward_config.beta)
    )
    decisions = trajectory.get("decisions") or []
    if not decisions:
        raise ValueError("trajectory has no decisions")
    version = decisions[0]["decision"]["observation"].get("version")
    vla_execution, vla_costs = vla_flags(version)
    _, transitions = validated_trajectories(
        [trajectory],
        token_config,
        vla_execution=vla_execution,
        vla_costs=vla_costs,
        allow_full_retention=True,
    )
    if boundary == "task":
        attempts = _task_attempts(trajectory)
        if components:
            rewards = _component_rewards(trajectory, reward_config, requests, attempts)
        else:
            costs = [sum(a["usage"]["input_tokens"] for a in row) for row in attempts]
            outcome = trajectory["outcome"]
            success = outcome["environment_success"]
            if savings:
                rewards = [0.0] * len(costs)
                rewards[-1] = reward_config.reward(
                    sum(costs), outcome["timing"]["task_duration_s"], success
                )
            else:
                rewards, _ = rewards_and_returns(costs, success, token_config)
        n = len(attempts)
        next_states = transitions.next_states[:n].clone()
        next_states[-1].zero_()
        done = torch.zeros(n, dtype=transitions.done.dtype)
        done[-1] = 1
        transitions = Transitions(
            transitions.states[:n],
            transitions.actions[:n],
            torch.tensor(rewards, dtype=transitions.rewards.dtype),
            next_states,
            done,
        )
    if not (savings or components) and reward_config.latency_beta:
        duration = (trajectory["outcome"].get("timing") or {}).get("task_duration_s")
        if (
            type(duration) not in (int, float)
            or not math.isfinite(duration)
            or duration < 0
        ):
            raise ValueError("valid task_duration_s required")
        transitions.rewards[-1] -= (
            reward_config.latency_beta * duration / reward_config.latency_scale
        )
    return transitions


def _task_attempts(trajectory):
    """Ordered starts guarantee that the charged attempts form a prefix."""
    timing = trajectory["outcome"].get("timing") or {}
    start, end, duration = (
        timing.get(k) for k in ("started_at", "task_end_at", "task_duration_s")
    )
    if (
        any(
            type(v) not in (int, float) or not math.isfinite(v)
            for v in (start, end, duration)
        )
        or duration < 0
        or end < start
        or not math.isclose(end - start, duration, abs_tol=0.05)
    ):
        raise ValueError("consistent native task timestamps required")
    charged = []
    previous = start
    for row in trajectory["decisions"]:
        active = []
        for attempt in row["attempts"]:
            began = (attempt.get("timing") or {}).get("started_at")
            if (
                type(began) not in (int, float)
                or not math.isfinite(began)
                or began < previous
            ):
                raise ValueError("ordered request start timestamps required")
            previous = began
            if began <= end:
                active.append(attempt)
        if active:
            charged.append(active)
    if not charged:
        raise ValueError("no decisions before the native task verdict")
    return charged


def total_savings_transitions(trajectory, config, *, boundary):
    """Pay clipped savings once at the native verdict."""
    return transitions_from_trajectory(trajectory, config, boundary=boundary)


def component_transitions(trajectory, config, requests, *, boundary):
    """Charge attributed components up to the native verdict."""
    return transitions_from_trajectory(
        trajectory, config, boundary=boundary, requests=requests
    )


def _component_rewards(trajectory, config, requests, charged):
    """Audit every payload, including attempts made after the task verdict."""
    duration = trajectory["outcome"]["timing"]["task_duration_s"]
    attributed = {}
    for row in trajectory["decisions"]:
        for attempt in row["attempts"]:
            rid = attempt["request_id"]
            if rid in attributed or rid not in requests:
                raise ValueError("missing or duplicate outgoing request payload")
            attributed[rid] = account(requests[rid], attempt["usage"])

    rewards = []
    totals = {}
    for attempts in charged:
        row_cost = 0.0
        for attempt in attempts:
            groups = attributed[attempt["request_id"]]
            row_cost += config.token_cost(groups)
            for name, value in groups.items():
                totals[name] = totals.get(name, 0.0) + value
        rewards.append(-row_cost)
    success = trajectory["outcome"]["environment_success"]
    rewards[-1] += config.terminal(duration, success)
    expected = component_reward(totals, duration, config, success=success)["reward"]
    if not math.isclose(sum(rewards), expected, abs_tol=1e-8):
        raise ValueError("component reward disagrees with episode total")
    return rewards


class CostResidualQ(torch.nn.Module):
    """An explicit affine cost estimate plus a trainable state/action correction.

    The affine term is fitted on training terminals only by the experiment
    runner. It is a starting estimate, not a changed reward or a return label
    for intermediate states. The residual starts at zero, so random features
    cannot invent action preferences before learning.
    """

    def __init__(self, inputs: int, cost_indices: tuple[int, int]) -> None:
        super().__init__()
        self.register_buffer("cost_indices", torch.tensor(cost_indices))
        self.register_buffer("cost_weights", torch.zeros(2))
        self.register_buffer("cost_bias", torch.zeros(()))
        self.register_buffer("action_center", torch.zeros(4))
        self.residual = value_network(inputs)
        torch.nn.init.zeros_(self.residual[-1].weight)
        torch.nn.init.zeros_(self.residual[-1].bias)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return the baseline plus a differentiable correction in reward units."""
        costs = inputs.index_select(-1, self.cost_indices)
        baseline = (costs * self.cost_weights).sum(-1) + self.cost_bias
        centered = torch.cat(
            (inputs[..., :-4], inputs[..., -4:] - self.action_center), dim=-1
        )
        return baseline.unsqueeze(-1) + self.residual(centered)

    def initialize_prior(
        self, bias: float, weights: torch.Tensor, action_center: torch.Tensor
    ) -> None:
        """Set a frozen training-only prior before creating/synchronizing targets."""
        if (
            not math.isfinite(bias)
            or weights.shape != (2,)
            or action_center.shape != (4,)
            or not torch.isfinite(weights).all()
            or not torch.isfinite(action_center).all()
        ):
            raise ValueError("invalid cost prior")
        with torch.no_grad():
            self.cost_bias.fill_(bias)
            self.cost_weights.copy_(weights)
            self.action_center.copy_(action_center)


class SACTrainer:
    """Persistent Actor/Q optimizers, target networks, and bounded replay."""

    def __init__(
        self,
        policy: MLPController,
        config: SACConfig = SACConfig(),
        seed: int = 0,
        *,
        boundary: str = "agent",
    ) -> None:
        if policy.legacy:
            raise ValueError("SAC requires a four-dimensional policy")
        if boundary not in {"agent", "task"}:
            raise ValueError("boundary must be agent or task")
        self.boundary = boundary
        self.config = config
        self.feature_names = tuple(policy.expected_names)
        self.feature_version = policy.expected_version
        self.actor = copy.deepcopy(policy.model).train().requires_grad_(True)
        if (
            self.actor.fixed_memory
            and config.critic_fixed_action is not None
            and config.critic_fixed_action[3] != 1
        ):
            raise ValueError("fixed-memory target policy requires memory NC=1")
        # Existing deployment artifact includes a V head; SAC does not train it.
        self.actor.critic.requires_grad_(False)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            if config.critic_model == "cost_residual":
                names = ("cost.input_tokens_before", "cost.elapsed_s_before")
                if any(name not in self.feature_names for name in names):
                    raise ValueError(
                        "cost residual critic requires causal cost features"
                    )
                indices = tuple(self.feature_names.index(name) for name in names)
                self.q1 = CostResidualQ(len(self.feature_names) + 4, indices)
                self.q2 = CostResidualQ(len(self.feature_names) + 4, indices)
            else:
                self.q1 = value_network(len(self.feature_names) + 4)
                self.q2 = value_network(len(self.feature_names) + 4)
        self.target1 = copy.deepcopy(self.q1).requires_grad_(False)
        self.target2 = copy.deepcopy(self.q2).requires_grad_(False)
        self.actor_optimizer = torch.optim.Adam(
            [p for p in self.actor.parameters() if p.requires_grad],
            lr=config.learning_rate,
        )
        self.q_optimizer = torch.optim.Adam(
            list(self.q1.parameters()) + list(self.q2.parameters()),
            lr=config.learning_rate,
        )
        self.log_alpha = torch.tensor(
            math.log(config.alpha) if config.alpha > 0 else 0.0,
            requires_grad=config.autotune_alpha,
        )
        self.alpha_optimizer = (
            torch.optim.Adam([self.log_alpha], lr=config.learning_rate)
            if config.autotune_alpha
            else None
        )
        self.generator = torch.Generator().manual_seed(seed)
        self.replay = None
        self.episode_ids = set()
        self.steps = 0
        self.reward_spec = None

    def add(self, trajectory, reward_config=None, *, requests=None):
        """Add an audited episode using success component reward by default.

        New callers use boundary="task" and supply actual outgoing payloads.
        Pass TotalSavingsRewardConfig(full_token_mean, full_time_mean) for
        clipped total savings with zero failure reward (no payloads required).
        Use CostRewardConfig for total input token and time costs.
        Replay never mixes reward definitions or fixed reference scales.
        """
        reward_config = reward_config or ComponentRewardConfig()
        if isinstance(reward_config, (ComponentRewardConfig, TotalSavingsRewardConfig)):
            if self.config.gamma != 1:
                raise ValueError("episode reward requires gamma=1")
            spec = reward_config.spec()
        else:
            spec = {"version": "legacy-total-input-v1", **asdict(reward_config)}
        if self.reward_spec is not None and self.reward_spec != spec:
            raise ValueError("SAC replay reward configuration mismatch")
        episode_id = trajectory.get("episode_id")
        if episode_id in self.episode_ids:
            raise ValueError("duplicate replay episode")
        t = transitions_from_trajectory(
            trajectory, reward_config, boundary=self.boundary, requests=requests
        )
        self.add_transitions(episode_id, t, spec)

    @property
    def alpha(self):
        return (
            self.log_alpha.exp().detach()
            if self.config.autotune_alpha
            else self.config.alpha
        )

    def q_input(self, state, action):
        """Use the Actor's frozen training-set normalization for both Q networks."""
        if self.config.normalize_q_inputs:
            state = (state - self.actor.feature_mean) / self.actor.feature_scale
        return torch.cat((state, action), -1)

    def add_transitions(self, episode_id, t, spec):
        """Append one reconstructed episode after auditing its source logs."""
        if not episode_id or episode_id in self.episode_ids:
            raise ValueError("missing or duplicate replay episode")
        if self.reward_spec is not None and self.reward_spec != spec:
            raise ValueError("SAC replay reward configuration mismatch")
        n = len(t.rewards)
        size = len(self.feature_names)
        shapes = [(n, size), (n, 4), (n,), (n, size), (n,)]
        if n < 1 or any(
            getattr(t, k.name).shape != shape
            or not torch.isfinite(getattr(t, k.name)).all()
            for k, shape in zip(fields(Transitions), shapes)
        ):
            raise ValueError("invalid reconstructed transition dimensions or values")
        if (
            not ((t.actions >= self.actor.action_floor) & (t.actions <= 1)).all()
            or (
                t.actions[:, : 3 if self.actor.fixed_memory else 4]
                > self.actor.action_ceiling
            ).any()
            or (self.actor.fixed_memory and not t.actions[:, 3].eq(1).all())
            or not t.done[:-1].eq(0).all()
            or t.done[-1] != 1
            or not t.next_states[-1].eq(0).all()
            or not torch.equal(t.next_states[:-1], t.states[1:])
        ):
            raise ValueError("invalid reconstructed action or episode boundary")
        if self.replay is not None:
            t = Transitions(
                *(
                    torch.cat((getattr(self.replay, k.name), getattr(t, k.name)))
                    for k in fields(Transitions)
                )
            )
        if len(t.rewards) > self.config.capacity:
            t = Transitions(
                *(
                    getattr(t, k.name)[-self.config.capacity :]
                    for k in fields(Transitions)
                )
            )
        self.replay = t
        self.episode_ids.add(episode_id)
        self.reward_spec = spec

    def target_policy(self, states: torch.Tensor):
        """Use an exact fixed policy only for explicitly configured Q warmup.

        A deterministic policy has no continuous-action entropy density. Its
        configuration therefore requires alpha=0; ordinary SAC remains unchanged.
        """
        if self.config.critic_fixed_action is not None:
            action = states.new_tensor(self.config.critic_fixed_action)
            return action.expand(*states.shape[:-1], 4), states.new_zeros(
                states.shape[:-1]
            )
        return sample_nc(self.actor, states)

    def sample_indices(self) -> torch.Tensor:
        """Sample transitions or give each retained episode equal probability.

        Capacity eviction can leave the tail of the oldest episode. Episode
        sampling gives that retained fragment one share, just like other
        retained episodes; it never samples evicted transitions. With probability
        terminal_sample_probability, replace a sampled step by the terminal of
        that same episode. This preserves each episode's sampling weight.
        """
        if self.replay is None:
            raise ValueError("empty replay")
        if self.config.replay_sampling == "transition":
            ids = torch.randint(
                len(self.replay.rewards),
                (self.config.batch_size,),
                generator=self.generator,
            )
        else:
            ends = self.replay.done.nonzero(as_tuple=True)[0] + 1
            starts = torch.cat((ends.new_zeros(1), ends[:-1]))
            episodes = torch.randint(
                len(ends), (self.config.batch_size,), generator=self.generator
            )
            lengths = (ends - starts)[episodes]
            offsets = (
                torch.rand(self.config.batch_size, generator=self.generator) * lengths
            ).long()
            ids = starts[episodes] + offsets

        if self.config.terminal_sample_probability:
            terminals = self.replay.done.nonzero(as_tuple=True)[0]
            episodes = torch.searchsorted(terminals, ids)
            replace = torch.rand(len(ids), generator=self.generator) < (
                self.config.terminal_sample_probability
            )
            ids = torch.where(replace, terminals[episodes], ids)
        return ids

    def actor_objective(self, state: torch.Tensor):
        """Return SAC Actor loss and log density without updating any parameters.

        Callers freeze critic parameters while retaining action gradients.
        """
        sampled, log_prob = sample_nc(self.actor, state)
        inputs = self.q_input(state, sampled)
        q = torch.minimum(self.q1(inputs), self.q2(inputs)).squeeze(-1)
        return (self.alpha * log_prob - q).mean(), log_prob

    def update(self, *, indices: torch.Tensor | None = None):
        """Run SAC using configured replay sampling or explicit sample indices."""
        if self.replay is None:
            raise ValueError("empty replay")
        if (
            self.config.critic_fixed_action is not None
            and self.steps >= self.config.critic_warmup_steps
        ):
            raise ValueError(
                "fixed-policy critic budget exhausted; Actor updates are disabled"
            )
        ids = indices
        if ids is None:
            ids = self.sample_indices()
        elif (
            ids.dtype != torch.long
            or ids.shape != (self.config.batch_size,)
            or (ids < 0).any()
            or (ids >= len(self.replay.rewards)).any()
        ):
            raise ValueError("Invalid replay sample indices")
        state, action, reward, next_state, done = (
            getattr(self.replay, k.name)[ids] for k in fields(Transitions)
        )
        with torch.no_grad():
            next_action, next_log = self.target_policy(next_state)
            next_input = self.q_input(next_state, next_action)
            next_q = torch.minimum(
                self.target1(next_input), self.target2(next_input)
            ).squeeze(-1)
            target = soft_target(
                reward, done, next_q, next_log, self.config, alpha=self.alpha
            )
        inputs = self.q_input(state, action)
        q_loss = F.mse_loss(self.q1(inputs).squeeze(-1), target) + F.mse_loss(
            self.q2(inputs).squeeze(-1), target
        )
        if not torch.isfinite(q_loss):
            raise ValueError("non-finite Q loss")
        self.q_optimizer.zero_grad()
        q_loss.backward()
        q_grad = torch.nn.utils.clip_grad_norm_(
            list(self.q1.parameters()) + list(self.q2.parameters()),
            10,
            error_if_nonfinite=True,
        )
        self.q_optimizer.step()
        actor_updated = (
            self.steps >= self.config.critic_warmup_steps
            and (self.steps - self.config.critic_warmup_steps + 1)
            % self.config.actor_update_interval
            == 0
        )
        actor_grad = 0.0
        for q in (self.q1, self.q2):
            q.requires_grad_(False)
        try:
            with torch.set_grad_enabled(actor_updated):
                if self.config.critic_fixed_action is not None:
                    log_prob = state.new_zeros(len(state))
                    actor_loss = state.new_zeros(())
                else:
                    actor_loss, log_prob = self.actor_objective(state)
                if not torch.isfinite(actor_loss):
                    raise ValueError("non-finite Actor loss")
            if actor_updated:
                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                actor_grad = torch.nn.utils.clip_grad_norm_(
                    [p for p in self.actor.parameters() if p.requires_grad],
                    10,
                    error_if_nonfinite=True,
                )
                self.actor_optimizer.step()
        finally:
            for q in (self.q1, self.q2):
                q.requires_grad_(True)
        alpha_loss = torch.tensor(0.0)
        if actor_updated and self.alpha_optimizer is not None:
            alpha_loss = -(
                self.log_alpha * (log_prob.detach() + self.config.target_entropy)
            ).mean()
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()
            if not torch.isfinite(self.log_alpha):
                raise ValueError("non-finite SAC temperature")
        with torch.no_grad():
            for target_q, online_q in [
                (self.target1, self.q1),
                (self.target2, self.q2),
            ]:
                for target_p, online_p in zip(
                    target_q.parameters(), online_q.parameters()
                ):
                    target_p.lerp_(online_p, self.config.target_rate)
        self.steps += 1
        return {
            "step": self.steps,
            "actor_updated": actor_updated,
            "q_loss": float(q_loss.detach()),
            "actor_loss": float(actor_loss.detach()),
            "q_grad": float(q_grad),
            "actor_grad": float(actor_grad),
            "entropy": float(-log_prob.detach().mean()),
            "alpha": float(self.alpha),
            "alpha_loss": float(alpha_loss.detach()),
            "replay_size": len(self.replay.rewards),
        }

    _CHECKPOINT_MODULES = (
        "actor",
        "q1",
        "q2",
        "target1",
        "target2",
        "actor_optimizer",
        "q_optimizer",
    )

    def save(self, path):
        """Training checkpoint includes optimizers and replay; Actor export is separate."""
        payload = {
            "config": asdict(self.config),
            "boundary": self.boundary,
            "steps": self.steps,
            "reward_spec": self.reward_spec,
            "scoring_version": SCORING_VERSION,
            "feature_version": self.feature_version,
            "feature_names": list(self.feature_names),
            "action_floor": self.actor.action_floor,
            "action_ceiling": self.actor.action_ceiling,
            "fixed_memory": self.actor.fixed_memory,
            "log_alpha": self.log_alpha.detach(),
            "alpha_optimizer": (
                self.alpha_optimizer.state_dict() if self.alpha_optimizer else None
            ),
            "episode_ids": sorted(self.episode_ids),
            "replay": None
            if self.replay is None
            else {k.name: getattr(self.replay, k.name) for k in fields(Transitions)},
            "generator": self.generator.get_state(),
            "rng": torch.get_rng_state(),
        }
        for name in self._CHECKPOINT_MODULES:
            payload[name] = getattr(self, name).state_dict()
        torch.save(payload, path)

    def restore(self, path):
        """Resume only a training state with matching hyperparameters."""
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if (
            payload.get("scoring_version") != SCORING_VERSION
            or payload.get("feature_version") != self.feature_version
        ):
            raise ValueError("SAC rule/feature version mismatch")
        if (
            tuple(payload.get("feature_names", feature_names())) != self.feature_names
            or payload.get("action_floor", 0.0) != self.actor.action_floor
            or payload.get("action_ceiling", 1.0) != self.actor.action_ceiling
            or payload.get("fixed_memory", False) != self.actor.fixed_memory
        ):
            raise ValueError("SAC schema/action range mismatch")
        if payload.get("boundary", "agent") != self.boundary:
            raise ValueError("SAC replay boundary mismatch")
        if SACConfig(**payload["config"]) != self.config:
            raise ValueError("SAC configuration mismatch")
        spec = payload.get("reward_spec")
        if payload.get("replay") is not None and spec is None:
            raise ValueError("SAC replay lacks reward metadata; cannot safely restore")
        if self.reward_spec is not None and self.reward_spec != spec:
            raise ValueError("SAC replay reward configuration mismatch")
        for name in self._CHECKPOINT_MODULES:
            getattr(self, name).load_state_dict(payload[name])
        if self.alpha_optimizer is not None:
            if payload.get("alpha_optimizer") is None or "log_alpha" not in payload:
                raise ValueError("SAC checkpoint lacks entropy optimizer")
            with torch.no_grad():
                self.log_alpha.copy_(payload["log_alpha"])
            self.alpha_optimizer.load_state_dict(payload["alpha_optimizer"])
        self.replay = (
            None if payload["replay"] is None else Transitions(**payload["replay"])
        )
        self.reward_spec = spec
        self.episode_ids = set(payload["episode_ids"])
        self.steps = payload["steps"]
        self.generator.set_state(payload["generator"])
        torch.set_rng_state(payload["rng"])

    def export(self, path: Path):
        save_checkpoint(self.actor, path)
