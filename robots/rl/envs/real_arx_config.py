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

"""Validated settings for a single ARX5 evaluation or a batch of trials."""

from __future__ import annotations

from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveFloat,
    PositiveInt,
    field_validator,
    model_validator,
)


class _Settings(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, allow_inf_nan=False, str_strip_whitespace=True
    )


class _Perception(_Settings):
    segment_min_score: float = Field(ge=0, le=1)
    min_mask_depth_ratio: float = Field(gt=0, le=1)
    warmup_attempts: PositiveInt
    warmup_delay_s: float = Field(ge=0)
    warmup_target_ratio: float = Field(gt=0, le=1)
    warmup_min_ratio: float = Field(gt=0, le=1)
    center_min_height_m: PositiveFloat
    circular_rim: bool
    rim_min_radius_m: PositiveFloat
    rim_min_arc_deg: float = Field(gt=0, le=360)
    rim_min_inlier_ratio: float = Field(gt=0, le=1)

    @model_validator(mode="after")
    def _validate_warmup(self):
        if self.warmup_min_ratio > self.warmup_target_ratio:
            raise ValueError("warmup_min_ratio exceeds warmup_target_ratio")
        return self


class _OpenFingers(_Settings):
    half_width_m: PositiveFloat
    half_depth_m: PositiveFloat
    extension_m: PositiveFloat
    table_clearance_m: float = Field(ge=0)
    min_overlap_m: float = Field(default=0.0, ge=0, le=0.008)


class _Motion(_Settings):
    open_fingers: _OpenFingers | None = None
    pad_shift_open_m: float = Field(default=0.0, ge=0)
    pad_shift_closed_m: float | None = Field(default=None, ge=0)
    tcp_recheck_m: float = Field(default=0.008, gt=0, le=0.008)
    transport_tilts_deg: list[PositiveFloat] = Field(default_factory=list, max_length=4)
    transport_joint_margin_deg: PositiveFloat = 3.0
    hover_clearances_m: list[PositiveFloat] = Field(min_length=1)
    hover_match_m: float = Field(gt=0, le=0.008)
    return_radius_m: PositiveFloat
    return_retry_radius_m: float = Field(gt=0, le=0.080)
    return_min_progress_m: PositiveFloat
    placement_xy_tolerance_m: float = Field(gt=0, le=0.015)
    placement_tilt_deg: float = Field(gt=0, le=8)

    @model_validator(mode="after")
    def _validate_distances(self):
        if self.open_fingers and self.pad_shift_open_m >= self.open_fingers.extension_m:
            raise ValueError("Open contact centre must lie behind the fingertip")
        angles = self.transport_tilts_deg
        if angles != sorted(set(angles)) or (angles and angles[-1] > 12):
            raise ValueError("transport_tilts_deg must increase up to 12 degrees")
        if self.hover_clearances_m != sorted(
            set(self.hover_clearances_m), reverse=True
        ):
            raise ValueError("hover_clearances_m must be strictly decreasing")
        if self.return_radius_m > self.return_retry_radius_m:
            raise ValueError("return_radius_m exceeds return_retry_radius_m")
        return self


class Inference(_Settings):
    model_name: str | None
    model_url: str | None
    sam3_endpoint: str
    provider: Literal["auto", "sglang", "openai"]
    image_size: PositiveInt | None
    max_actions_per_call: PositiveInt
    max_parallel_read_calls: PositiveInt
    max_output_retries: int = Field(ge=0)
    max_turns: PositiveInt | None
    thinking: bool
    temperature: float = Field(ge=0)
    top_p: float = Field(gt=0, le=1)
    top_k: int
    seed: int | None
    max_tokens: PositiveInt
    context_window: PositiveInt
    compaction_max_tokens: PositiveInt
    keep_messages: int = Field(ge=0)
    keep_recent_images: int = Field(ge=0)
    keep_recent_thinking: int = Field(ge=0)
    preserve_opening_images: bool

    @field_validator("model_url", "sam3_endpoint")
    @classmethod
    def _loopback(cls, url):
        if url is None:
            return None
        parsed = urlsplit(url)
        if (
            parsed.scheme != "http"
            or parsed.hostname != "127.0.0.1"
            or parsed.username is not None
            or parsed.query
            or parsed.fragment
            or parsed.port == 0
        ):
            raise ValueError(
                "Expected a local http://127.0.0.1 endpoint without credentials or query"
            )
        return url.rstrip("/")

    @model_validator(mode="after")
    def _validate_model(self):
        if self.model_url and not self.model_name:
            raise ValueError(
                "Set --model-name or inference.model_name to the served model ID"
            )
        if max(self.max_tokens, self.compaction_max_tokens) > self.context_window:
            raise ValueError("Token budgets cannot exceed context_window")
        return self


class ArxEvaluation(_Settings):
    """One self-contained evaluation file with a path to the station calibration."""

    station: str
    can_ports: dict[str, str]
    jaw_axis_j6: list[float] = Field(min_length=3, max_length=3)
    close_target_rad: PositiveFloat | None = None
    left_close_rad: PositiveFloat | None = None
    right_close_rad: PositiveFloat | None = None
    depth_range_m: dict[str, list[float]]
    arm: Literal["right", "left", "dual"]
    task: str = Field(min_length=1)
    parallel_jaw_symmetry: bool
    perception: _Perception
    motion: _Motion
    inference: Inference
    model_aliases: dict[str, str] = Field(default_factory=dict, exclude=True)

    @classmethod
    def load(
        cls, config: Path, *, overrides: dict | None = None, model: str | None = None
    ) -> ArxEvaluation:
        """Load one local YAML file and apply explicit CLI overrides."""
        settings = yaml.safe_load(config.read_text(encoding="utf-8"))
        if not isinstance(settings, dict):
            raise ValueError(f"Expected a YAML mapping in {config}")
        inference = settings.get("inference")
        aliases = settings.get("model_aliases", {})
        if (
            model is not None
            and isinstance(inference, dict)
            and isinstance(aliases, dict)
        ):
            inference["model_name"] = aliases.get(model, model)
        for key, value in (overrides or {}).items():
            if key == "inference" and isinstance(inference, dict):
                inference.update(value)
            else:
                settings[key] = value
        result = cls.model_validate(settings)
        result.station = str(config.parent / result.station)
        return result
