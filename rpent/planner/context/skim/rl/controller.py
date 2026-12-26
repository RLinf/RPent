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

"""Threshold decisions independent of model protocols and robot environments."""

import hashlib
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from .observation import SCORING_VERSION, observe


@dataclass(frozen=True)
class Thresholds:
    """Requested score-mass coverage, in image/text/action/memory order."""

    image: float
    text: float
    action: float
    memory: float = 0.5

    def __post_init__(self) -> None:
        for value in (self.image, self.text, self.action, self.memory):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not 0 < value <= 1
            ):
                raise ValueError("thresholds must be finite numbers in (0, 1]")


@dataclass(frozen=True)
class Decision:
    """Threshold choice with optional learned-policy sampling metadata."""

    thresholds: Thresholds
    policy_version: str = "fixed-v1"
    latent_action: tuple[float, ...] | None = None
    log_prob: float | None = None
    value: float | None = None
    behavior_policy: str = "actor"
    collection_seed: int | None = None


class PolicyState:
    """Supply thresholds to the PR selector and retain only numeric feedback."""

    def __init__(self, config):
        from .policy import MLPController

        self.policy = MLPController(
            Path(config.policy_checkpoint), sample=config.sample, seed=config.seed
        )
        if self.policy.vla_costs:
            raise ValueError("This policy needs a native VLA episode clock")
        if config.fixed_memory is not None and (
            self.policy.legacy or config.fixed_memory != self.policy.model.fixed_memory
        ):
            raise ValueError("fixed_memory does not match the policy checkpoint")
        self.config = config
        self.count = 0
        self.previous = {}
        self.seen = {name: set() for name in ("image", "text", "action")}
        self.decision = {}
        self.generator_state = self.policy.generator.get_state()

    def decide(self, request, snapshots, current, protected, text, memory_count):
        # HTTP retries of a WebSocket create must reuse the same policy sample.
        request = dict(request)
        if request.get("type") == "response.create":
            request.pop("type")
        request.pop("stream", None)
        request.pop("stream_options", None)
        digest = hashlib.sha256(
            json.dumps(request, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()
        rows = {
            "image": {
                f"{r.key}:{j}": r.item in protected for r in snapshots for j in r.images
            },
            "action": {
                r.key: r.item in current for r in snapshots if r.block is not None
            },
            "text": {
                str(j): r.protected or r.item in text[1] for j, r in enumerate(text[0])
            },
        }
        feedback = {
            name: {
                key: {"id": key, "selected": True, "protected": flag}
                for key, flag in group.items()
            }
            for name, group in rows.items()
        }
        if digest == self.decision.get("request_digest"):
            return self.config, feedback, {**self.decision, "reused": True}
        c = self.config
        obs = observe(
            rows,
            self.seen,
            set(rows),
            self.previous,
            Thresholds(c.rho_image, c.rho_text, c.rho_action, c.rho_memory),
            self.count,
            memory_count,
        )
        if self.policy.vla_execution:
            from .vla_probe import extend_observation

            obs = extend_observation(
                obs, [r.observation.payload for r in snapshots if r.block is not None]
            )
        self.policy.generator.set_state(self.generator_state)
        decision = self.policy.decide(obs)
        rho = decision.thresholds
        if self.policy.legacy:
            rho = replace(rho, memory=c.rho_memory)
            decision = replace(decision, thresholds=rho)
        config = replace(
            c,
            rho_image=rho.image,
            rho_text=rho.text,
            rho_action=rho.action,
            rho_memory=rho.memory,
        )
        return (
            config,
            feedback,
            {
                "id": self.count + 1,
                "request_digest": digest,
                "reused": False,
                "scoring_version": SCORING_VERSION,
                "checkpoint_features": self.policy.source_version,
                "observation": asdict(obs),
                **asdict(decision),
            },
        )

    def finish(self, config, decision, feedback, memory):
        if decision["reused"]:
            return self.previous.copy()
        self.config = config
        self.decision = decision
        self.count = decision["id"]
        self.generator_state = self.policy.generator.get_state()
        self.previous = {}
        for name, rows in feedback.items():
            scores = [r for r in rows.values() if "score" in r and not r["protected"]]
            total = sum(r["score"] for r in scores)
            retained = sum(r["score"] for r in scores if r["selected"])
            self.previous[name] = {
                "records": list(rows.values()),
                "nc": retained / total if total else None,
            }
            self.seen[name] = set(rows)
        if memory:
            self.previous["memory"] = memory
        return self.previous.copy()
