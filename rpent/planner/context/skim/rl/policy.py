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

"""Small CPU threshold policy. Imported only when explicitly enabled."""

import argparse
import hashlib
import io
import math
import os
from functools import cache
from pathlib import Path

import torch
from torch import nn
from torch.distributions import Normal

from .controller import Decision, Thresholds
from .observation import (
    FEATURE_VERSION,
    SCORING_VERSION,
    V01_FEATURE_VERSION,
    Observation,
    observe,
)


@cache
def feature_names() -> tuple[str, ...]:
    """Obtain the schema from the existing observation builder."""
    modalities = ("image", "text", "action")
    return observe(
        {m: [] for m in modalities},
        {m: (set(), set()) for m in modalities},
        set(),
        {},
        Thresholds(0.2, 0.1, 0.1),
        0,
    ).names


@cache
def legacy_feature_names() -> tuple[str, ...]:
    """Original three-modality schema for deployment-only checkpoints."""
    return tuple(name for name in feature_names() if not name.startswith("memory."))


def feature_schema(
    vla_execution: bool = False, vla_costs: bool = False, *, legacy: bool = False
) -> tuple[str, tuple[str, ...]]:
    """Return the ordered model inputs shared by checkpoints and trajectory data."""
    if legacy:
        if vla_execution or vla_costs:
            raise ValueError("legacy and VLA execution schemas are exclusive")
        return "counts-and-lagged-scores-v1", legacy_feature_names()
    version, names = FEATURE_VERSION, feature_names()
    if vla_execution or vla_costs:
        from .vla_probe import FEATURE_NAMES, FEATURE_SUFFIX

        version += FEATURE_SUFFIX
        names += FEATURE_NAMES
    if vla_costs:
        from .vla_probe import COST_NAMES, COST_SUFFIX

        version += COST_SUFFIX
        names += COST_NAMES
    return version, names


def vla_flags(version: str | None) -> tuple[bool, bool]:
    """Recognize VLA variants without accepting unknown versions as valid."""
    costs = version == feature_schema(True, True)[0]
    return costs or version == feature_schema(True)[0], costs


def value_network(inputs: int) -> nn.Sequential:
    """A small independent scalar MLP matching the Actor's hidden size."""
    return nn.Sequential(
        nn.Linear(inputs, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1)
    )


class ActorCritic(nn.Module):
    """Two shared layers, Gaussian free actions, and an unused SAC value head."""

    def __init__(
        self,
        *,
        legacy: bool = False,
        vla_execution: bool = False,
        vla_costs: bool = False,
        fixed_memory: bool = False,
    ) -> None:
        super().__init__()
        self.legacy = legacy
        if type(fixed_memory) is not bool or (legacy and fixed_memory):
            raise ValueError("fixed memory requires a current policy schema")
        self.fixed_memory = fixed_memory
        vla_execution = vla_execution or vla_costs
        self.vla_execution = vla_execution
        self.vla_costs = vla_costs
        self.action_floor = 0.0
        self.action_ceiling = 1.0
        _, names = feature_schema(vla_execution, vla_costs, legacy=legacy)
        size = len(names)
        action_size = 3 if legacy or fixed_memory else 4
        self.register_buffer("feature_mean", torch.zeros(size))
        self.register_buffer("feature_scale", torch.ones(size))
        self.body = nn.Sequential(
            nn.Linear(size, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh()
        )
        self.actor = nn.Linear(64, action_size)
        self.critic = nn.Linear(64, 1)
        self.log_std = nn.Parameter(torch.full((action_size,), math.log(0.2)))

    def forward(self, features: torch.Tensor) -> tuple[Normal, torch.Tensor]:
        """Return a latent Normal and value for a vector or batch."""
        hidden = self.body((features - self.feature_mean) / self.feature_scale)
        distribution = Normal(self.actor(hidden), self.log_std.clamp(-5, 0).exp())
        return distribution, self.critic(hidden).squeeze(-1)

    def nc_from_latent(self, latent: torch.Tensor) -> torch.Tensor:
        """Map each latent action into the checkpoint's NC range."""
        if not 0 <= self.action_floor < self.action_ceiling <= 1:
            raise ValueError("action floor must be in [0, 1)")
        action = (
            self.action_floor
            + (self.action_ceiling - self.action_floor) * latent.sigmoid()
        )
        if self.fixed_memory:
            action = torch.cat((action, torch.ones_like(action[..., :1])), -1)
        return action


def initialize(
    thresholds: Thresholds,
    seed: int = 0,
    *,
    action_floor: float = 0.0,
    action_ceiling: float = 1.0,
    vla_execution: bool = False,
    vla_costs: bool = False,
    fixed_memory: bool = False,
) -> ActorCritic:
    """Start at constant configured thresholds, without changing the global RNG."""
    if not 0 <= action_floor < action_ceiling <= 1:
        raise ValueError("invalid action bounds")
    if fixed_memory and thresholds.memory != 1:
        raise ValueError("fixed memory requires memory NC=1")
    if any(
        not action_floor < v < action_ceiling
        for v in (
            thresholds.image,
            thresholds.text,
            thresholds.action,
            *(() if fixed_memory else (thresholds.memory,)),
        )
    ):
        raise ValueError("MLP initialization requires thresholds strictly below 1")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = ActorCritic(
            vla_execution=vla_execution,
            vla_costs=vla_costs,
            fixed_memory=fixed_memory,
        )
        model.action_floor = action_floor
        model.action_ceiling = action_ceiling
        with torch.no_grad():
            nn.init.zeros_(model.actor.weight)
            model.actor.bias.copy_(
                torch.tensor(
                    [
                        math.log((v - action_floor) / (action_ceiling - v))
                        for v in (
                            thresholds.image,
                            thresholds.text,
                            thresholds.action,
                            *(() if fixed_memory else (thresholds.memory,)),
                        )
                    ]
                )
            )
            nn.init.zeros_(model.critic.weight)
            nn.init.zeros_(model.critic.bias)
    return model


def save_checkpoint(model: ActorCritic, path: Path) -> None:
    """Atomically store weights, schema and normalization buffers."""
    if model.legacy:
        raise ValueError(
            "legacy checkpoint is deployment-only; initialize a memory-enabled policy for training"
        )
    version, names = feature_schema(model.vla_execution, model.vla_costs)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + ".tmp")
    try:
        torch.save(
            {
                "format_version": 4
                if model.fixed_memory
                else (3 if model.action_floor or model.action_ceiling != 1 else 2),
                "fixed_memory": model.fixed_memory,
                "action_floor": model.action_floor,
                "action_ceiling": model.action_ceiling,
                "feature_version": version,
                "scoring_version": SCORING_VERSION,
                "feature_names": list(names),
                "state_dict": {
                    k: v.detach().cpu() for k, v in model.state_dict().items()
                },
            },
            temporary,
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class MLPController:
    """Frozen CPU policy; evaluation is deterministic unless sampling is enabled.

    log_prob is the density of the stored latent action z, NOT the density of
    sigmoid(z). Fixed-memory checkpoints have three latent components and append
    memory NC=1 after squashing; ordinary checkpoints retain four components.
    """

    def __init__(
        self,
        path: Path,
        *,
        sample: bool = False,
        seed: int = 0,
    ) -> None:
        raw = Path(path).read_bytes()
        checkpoint = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        version = (
            checkpoint.get("feature_version") if isinstance(checkpoint, dict) else None
        )
        # Warm-start v01 actors with the same ordered inputs. Replay remains version-strict.
        self.source_version = version
        if isinstance(version, str) and version.startswith(V01_FEATURE_VERSION):
            version = FEATURE_VERSION + version.removeprefix(V01_FEATURE_VERSION)
        self.legacy = version == feature_schema(legacy=True)[0]
        self.vla_execution, self.vla_costs = vla_flags(version)
        self.expected_version, self.expected_names = feature_schema(
            self.vla_execution, self.vla_costs, legacy=self.legacy
        )
        if not isinstance(checkpoint, dict) or (
            checkpoint.get("format_version") not in ((1,) if self.legacy else (2, 3, 4))
            or version != self.expected_version
            or checkpoint.get("scoring_version") != SCORING_VERSION
            or checkpoint.get("feature_names") != list(self.expected_names)
        ):
            raise ValueError("controller checkpoint schema/version mismatch")
        fixed_memory = checkpoint.get("fixed_memory", False)
        if type(fixed_memory) is not bool or fixed_memory != (
            checkpoint["format_version"] == 4
        ):
            raise ValueError("invalid checkpoint fixed-memory schema")
        floor = checkpoint.get("action_floor", 0.0)
        ceiling = checkpoint.get("action_ceiling", 1.0)
        if (
            not isinstance(floor, (int, float))
            or not math.isfinite(floor)
            or type(ceiling) not in (int, float)
            or not math.isfinite(ceiling)
            or not 0 <= floor < ceiling <= 1
            or (checkpoint["format_version"] not in (3, 4) and ceiling != 1)
            or (checkpoint["format_version"] not in (3, 4) and floor != 0)
            or (checkpoint["format_version"] == 3 and "action_floor" not in checkpoint)
        ):
            raise ValueError("invalid checkpoint action floor")
        with torch.random.fork_rng(devices=[]):
            self.model = ActorCritic(
                legacy=self.legacy,
                vla_execution=self.vla_execution,
                vla_costs=self.vla_costs,
                fixed_memory=fixed_memory,
            )
        self.model.action_floor = float(floor)
        self.model.action_ceiling = float(ceiling)
        try:
            self.model.load_state_dict(checkpoint["state_dict"], strict=True)
        except (KeyError, TypeError, RuntimeError) as error:
            raise ValueError("invalid controller weights") from error
        if any(not torch.isfinite(v).all() for v in self.model.state_dict().values()):
            raise ValueError("controller weights must be finite")
        if not (self.model.feature_scale > 0).all():
            raise ValueError("controller feature scales must be positive")
        self.model.eval().requires_grad_(False)
        self.sample = sample
        self.generator = torch.Generator(device="cpu").manual_seed(seed)
        self.version = "mlp-" + hashlib.sha256(raw).hexdigest()

    def decide(self, observation: Observation) -> Decision:
        """Predict thresholds and optionally sample a reproducible latent action."""
        if observation.version != (
            self.expected_version if self.vla_execution else FEATURE_VERSION
        ) or observation.names != (
            self.expected_names if self.vla_execution else feature_names()
        ):
            raise ValueError("controller observation schema mismatch")
        if len(observation.values) != len(observation.names):
            raise ValueError("controller observation length mismatch")
        values = torch.tensor(
            observation.values[: len(legacy_feature_names())]
            if self.legacy
            else observation.values,
            dtype=torch.float32,
        )
        if not torch.isfinite(values).all():
            raise ValueError("controller observation must be finite")
        with torch.inference_mode():
            distribution, value = self.model(values)
            latent = distribution.mean
            if self.sample:
                latent = latent + distribution.stddev * torch.randn(
                    self.model.actor.out_features, generator=self.generator
                )
            if not torch.isfinite(latent).all() or not torch.isfinite(value):
                raise ValueError("non-finite controller output")
            # Saturated logits remain valid thresholds. Probability accounting
            # uses the original z, including in this numerical edge case.
            rho = (
                self.model.nc_from_latent(latent.double())
                .clamp(1e-12, 1 - 1e-12)
                .tolist()
            )
            if self.model.fixed_memory:
                rho[-1] = 1.0
            return Decision(
                Thresholds(*rho),
                policy_version=self.version,
                latent_action=tuple(latent.tolist()) if self.sample else None,
                log_prob=float(distribution.log_prob(latent).sum())
                if self.sample
                else None,
                value=float(value),
            )


def main() -> None:
    """Create an untrained checkpoint for integration checks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rho-image", type=float, default=0.2)
    parser.add_argument("--rho-text", type=float, default=0.1)
    parser.add_argument("--rho-action", type=float, default=0.1)
    parser.add_argument("--rho-memory", type=float)
    parser.add_argument(
        "--fixed-memory",
        action="store_true",
        help="Learn image/text/action only and keep memory NC exactly 1",
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists; choose a new checkpoint path")
    try:
        model = initialize(
            Thresholds(
                args.rho_image,
                args.rho_text,
                args.rho_action,
                args.rho_memory
                if args.rho_memory is not None
                else (1.0 if args.fixed_memory else 0.5),
            ),
            args.seed,
            fixed_memory=args.fixed_memory,
        )
        save_checkpoint(model, args.output)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
