# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Skim thresholds and optional policy, resolved once at the run boundary."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, fields
from pathlib import Path


@dataclass(frozen=True)
class SkimConfig:
    """Retained score mass per history channel; one keeps the full channel."""

    rho_image: float
    rho_text: float
    rho_action: float
    encoder: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    enabled: bool = True
    rho_memory: float = 1.0
    policy_checkpoint: str | None = None
    sample: bool = False
    seed: int = 0
    fixed_memory: bool | None = None

    @property
    def selects_history(self) -> bool:
        """Whether a request can need scoring or compaction."""
        return self.enabled and (
            self.policy_checkpoint is not None
            or min(self.rho_image, self.rho_text, self.rho_action, self.rho_memory) < 1
        )

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise ValueError("Skim enabled must be a boolean")
        if self.policy_checkpoint is not None and (
            not isinstance(self.policy_checkpoint, str)
            or not self.policy_checkpoint.strip()
        ):
            raise ValueError("policy_checkpoint must be a nonempty local path")
        if (
            type(self.sample) is not bool
            or type(self.seed) is not int
            or not 0 <= self.seed < 2**63
        ):
            raise ValueError(
                "Expected boolean sample and a nonnegative 63-bit integer seed"
            )
        if self.fixed_memory is not None:
            if type(self.fixed_memory) is not bool or not self.policy_checkpoint:
                raise ValueError(
                    "fixed_memory requires a boolean and policy_checkpoint"
                )
            if self.fixed_memory and self.rho_memory != 1:
                raise ValueError("fixed_memory requires rho_memory=1")
        if self.sample and not self.policy_checkpoint:
            raise ValueError("Sampling requires a policy_checkpoint")
        for value in (self.rho_image, self.rho_text, self.rho_action, self.rho_memory):
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or not 0 < value <= 1
            ):
                raise ValueError("Skim thresholds must be finite numbers in (0, 1]")
        if not isinstance(self.encoder, str) or not self.encoder.strip():
            raise ValueError("Skim encoder must be a nonempty model name or path")

    @classmethod
    def from_file(cls, path: str | Path) -> SkimConfig:
        """Read JSON and resolve a local encoder path relative to that file."""
        path = Path(path).expanduser().resolve()
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Skim config must be a JSON object")
        unknown = data.keys() - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown Skim settings: {sorted(unknown)}")
        thresholds = ("rho_image", "rho_text", "rho_action")
        if data.get("enabled") is False:
            for name in thresholds:
                data.setdefault(name, 1)
        elif missing := [name for name in thresholds if name not in data]:
            raise ValueError(f"Missing required Skim thresholds: {', '.join(missing)}")
        encoder = data.get("encoder")
        if isinstance(encoder, str) and encoder.startswith((".", "~", "/")):
            data["encoder"] = str((path.parent / Path(encoder).expanduser()).resolve())
        checkpoint = data.get("policy_checkpoint")
        if isinstance(checkpoint, str) and checkpoint.strip():
            data["policy_checkpoint"] = str(
                (path.parent / Path(checkpoint).expanduser()).resolve()
            )
        return cls(**data)
