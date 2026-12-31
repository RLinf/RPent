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

"""Opt-in working-memory compaction for stateless code policy.

Compaction feeds directly into ``rpent.stateless.history`` as a single
``compacted_history`` block so recent omitted exceptions and observer alerts
are preserved alongside compact epoch summaries:

1. ``deterministic`` mode:
   - Holding-aware compaction trigger (``soft_cells`` when holding is not
     confirmed, ``hard_cells`` ceiling, plus a token-window guard backed by
     ``estimate_prompt_tokens``).
   - Emits per-epoch outcomes, targets tried, concise measured counters, and
     recovery guidance in ``compacted_history.working_memory`` while writing the
     full objective audit record to ``stateless/compactions/epoch_NN.json``.
   - Retains a configurable tail of recent cells (``keep_recent_cells``) in
     ``session_history`` without resetting the Python namespace.
2. ``hybrid`` mode:
   - Extends ``deterministic`` mode with a factual 3-line BEFORE-vs-AFTER
     visual-diff summary produced by the stateless backend's
     ``summarize_visual_diff`` method, gracefully falling back to the
     deterministic summary on any endpoint error or when images are absent.
"""

from __future__ import annotations

import io
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from rpent.stateless.contracts import TurnImage
from rpent.stateless.history import estimate_prompt_tokens, project_step_feedback
from rpent.stateless.observer_prompts import _select_primary_image
from rpent.stateless.working_memory_config import (
    DEFAULT_HARD_CELLS,
    DEFAULT_HARD_WINDOW_TOKENS,
    DEFAULT_KEEP_RECENT_CELLS,
    DEFAULT_SOFT_CELLS,
    DEFAULT_SOFT_WINDOW_TOKENS,
    MAX_PRIOR_EPOCH_SUMMARIES,
    VALID_MODES,
    WorkingMemoryConfig,
    WorkingMemoryMode,
    WorkingMemoryProfile,
    coerce_working_memory_profile,
    resolve_working_memory_config,
    resolve_working_memory_mode,
)
from rpent.stateless.working_memory_extractors import (
    classify_gripper_command,
    detect_manipulation_holding,
    prior_attempts_guidance,
    summarize_epoch_facts,
)
from rpent.utils.logging import get_logger

__all__ = [
    "DEFAULT_HARD_CELLS",
    "DEFAULT_HARD_WINDOW_TOKENS",
    "DEFAULT_KEEP_RECENT_CELLS",
    "DEFAULT_SOFT_CELLS",
    "DEFAULT_SOFT_WINDOW_TOKENS",
    "MAX_PRIOR_EPOCH_SUMMARIES",
    "VALID_MODES",
    "VISUAL_DIFF_SYSTEM_PROMPT",
    "WorkingMemoryConfig",
    "WorkingMemoryManager",
    "WorkingMemoryMode",
    "WorkingMemoryProfile",
    "build_visual_diff_prompt",
    "classify_gripper_command",
    "coerce_working_memory_profile",
    "detect_manipulation_holding",
    "estimate_window_tokens",
    "prior_attempts_guidance",
    "resolve_working_memory_config",
    "resolve_working_memory_mode",
    "sanitize_visual_diff_text",
    "select_overview_png",
    "summarize_epoch_facts",
]

logger = get_logger("stateless.working_memory")


VISUAL_DIFF_SYSTEM_PROMPT = (
    "You are a strictly factual visual-diff memory summarizer for a robotic "
    "manipulation agent. The episode is STILL INCOMPLETE (no completion signal "
    "has been received yet) and the physical scene is NOT reset.\n"
    "You are given: (1) the task instruction, (2) an OBJECTIVE PHYSICAL LEDGER "
    "from robot sensors (never contradict these facts), (3) the Epoch-start "
    "image (BEFORE), and (4) the current live image (AFTER).\n"
    "Report ONLY factual visual differences and candidate exclusion. "
    "Do NOT write action plans, hypotheses, coordinates, Python code, tool calls, "
    "JSON, or markdown code fences.\n"
    "Strict format: plain English ONLY, <= 85 words total, EXACTLY these 3 lines:\n"
    "BEFORE_VS_AFTER: Concrete visual changes between BEFORE and AFTER (what "
    "moved, whether an object is currently held/suspended in the gripper, where "
    "it landed, door/drawer/switch state, or what did not move).\n"
    "EXCLUDED_CANDIDATES: Only clearly wrong-identity distractor objects already "
    "tested in ambiguous multi-candidate scenes, or a specific failing grasp point. "
    "NEVER exclude any object whose appearance or label matches the specific target "
    "named in the task instruction (if a grasp slipped, dropped, or knocked it over, "
    "state that in BEFORE_VS_AFTER rather than excluding it), and NEVER exclude "
    "the task's required target container/destination (bin/plate/bowl/box).\n"
    "UNTRIED_IN_SCENE: Other visible candidate objects, graspable parts, or "
    "nearby interactive controls (buttons/switches/levers/handles) in AFTER not yet tried."
)


def estimate_window_tokens(records_slice: Sequence[Mapping[str, Any]]) -> int:
    """Estimate model-facing window tokens using the shared history token estimator."""
    if not records_slice:
        return 0
    projected_history = [
        {
            k: v
            for k, v in (row or {}).items()
            if k not in ("state", "calls", "last_tool_result", "stdout", "stderr")
        }
        for row in records_slice
    ]
    projected_steps = project_step_feedback(records_slice)
    payload = json.dumps(
        {"h": projected_history, "s": projected_steps},
        ensure_ascii=False,
        default=str,
    )
    return estimate_prompt_tokens("", payload, image_count=0)


def _resize_png_for_summary(
    png_bytes: bytes | None, max_side: int = 512
) -> bytes | None:
    if not png_bytes:
        return None
    try:
        from PIL import Image

        img = Image.open(io.BytesIO(png_bytes))
        if max(img.size) > max_side:
            img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        out = io.BytesIO()
        img.save(out, format="PNG", compress_level=1)
        return out.getvalue()
    except Exception:
        return png_bytes


def select_overview_png(
    turn_images: Sequence[TurnImage],
) -> tuple[bytes | None, str | None]:
    """Select the primary overview camera PNG using the shared observer image selector."""
    if not turn_images:
        return None, None
    non_target = [
        img
        for img in turn_images
        if "target"
        not in str((img.meta or {}).get("camera") or img.label or "").lower()
    ]
    candidates = non_target or list(turn_images)
    chosen = _select_primary_image(candidates) or candidates[0]
    meta = chosen.meta or {}
    return chosen.png_bytes, str(meta.get("camera") or "overview")


def build_visual_diff_prompt(
    *,
    task: str,
    epoch_digest: str,
    prior_epochs: Sequence[Mapping[str, Any]] | None = None,
    previous_visual_summary: str | None = None,
    compaction_hint: str | None = None,
) -> tuple[str, str]:
    """Build ``(system_prompt, user_text)`` for factual before-vs-after visual-diff compaction."""
    sys_prompt = VISUAL_DIFF_SYSTEM_PROMPT
    bench_hint = str(compaction_hint).strip() if compaction_hint else None
    if bench_hint:
        sys_prompt = sys_prompt + "\n" + bench_hint

    user_parts = [f"Task instruction: {task}"]
    if prior_epochs:
        user_parts.append(
            "Cumulative prior epochs: "
            + json.dumps(list(prior_epochs), ensure_ascii=False)
        )
    if previous_visual_summary:
        user_parts.append(
            f"Previous visual-diff note (preserve excluded items):\n{previous_visual_summary}"
        )
    user_parts.append(epoch_digest)
    user_parts.append(
        "Now output ONLY the 3 factual plain-text lines "
        "(BEFORE_VS_AFTER:, EXCLUDED_CANDIDATES:, UNTRIED_IN_SCENE:), <= 85 words, "
        "no code, no action plan."
    )
    return sys_prompt, "\n\n".join(user_parts)


def sanitize_visual_diff_text(text: Any) -> str | None:
    """Accept only compact, strictly factual 3-line visual summaries without plans/code."""
    if not isinstance(text, str):
        return None
    cleaned = text.strip()
    if not cleaned:
        return None
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>", 1)[1].strip()
    elif "<think>" in cleaned.lower():
        return None
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 2 and lines[-1].strip().startswith("```"):
            cleaned = "\n".join(lines[1:-1]).strip()
    lower = cleaned.lower()
    if (
        "<tool_call>" in lower
        or "robo." in lower
        or "import " in lower
        or cleaned.startswith("def ")
    ):
        return None
    kept_lines = []
    for raw_line in cleaned.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        upper = line.upper()
        if upper.startswith(("NEW_HYPOTHESIS:", "NEXT_ACTION:", "PLAN:", "STRATEGY:")):
            continue
        kept_lines.append(line)
    cleaned = "\n".join(kept_lines).strip()
    if len(cleaned) > 700:
        cleaned = cleaned[:700].rsplit(" ", 1)[0].rstrip() + "..."
    return cleaned if len(cleaned) >= 20 else None


class WorkingMemoryManager:
    """Stateful working-memory compaction controller for ``StatelessCodeLoop``."""

    def __init__(
        self,
        *,
        config: WorkingMemoryConfig | None = None,
        benchmark: str = "",
        task: str = "",
        output_dir: Path | None = None,
        mode: str | None = None,
        soft_cells: int | None = None,
        hard_cells: int | None = None,
        keep_recent_cells: int | None = None,
        soft_window_tokens: int | None = None,
        hard_window_tokens: int | None = None,
        profile: WorkingMemoryProfile | Mapping[str, Any] | None = None,
    ) -> None:
        if config is None:
            config = resolve_working_memory_config(
                mode=mode,
                soft_cells=soft_cells,
                hard_cells=hard_cells,
                keep_recent_cells=keep_recent_cells,
                soft_window_tokens=soft_window_tokens,
                hard_window_tokens=hard_window_tokens,
                profile=profile,
            )
        self.config = config
        self.benchmark = str(benchmark or "").lower()
        self.task = str(task or "")
        self.output_dir = Path(output_dir) if output_dir is not None else None
        self.anchor = 0
        self.epoch = 0
        self.prior_epoch_summaries: list[dict[str, Any]] = []
        self.visual_diff_summary: str | None = None
        self._epoch_start_png: bytes | None = None
        self._epoch_start_cam: str | None = None

    @property
    def mode(self) -> WorkingMemoryMode:
        """Active compaction mode."""
        return self.config.mode

    @property
    def enabled(self) -> bool:
        """Whether working-memory compaction is enabled."""
        return self.config.enabled

    def detect_holding(self, obs_state: Mapping[str, Any]) -> bool | None:
        """Return tri-state holding status using profile hook or built-in extractor."""
        if self.config.holding_detector is not None:
            return self.config.holding_detector(obs_state)
        if not self.config.use_manipulation_extractor:
            return None
        return detect_manipulation_holding(obs_state)

    def maybe_capture_epoch_start(self, turn_images: Sequence[TurnImage]) -> None:
        """Capture the first overview frame of the current epoch as BEFORE reference."""
        if not self.enabled or self._epoch_start_png is not None:
            return
        png, cam = select_overview_png(turn_images)
        if png:
            self._epoch_start_png = png
            self._epoch_start_cam = cam

    def summary_payload(self) -> dict[str, Any] | None:
        """Return the structured working-memory payload embedded in ``compacted_history``."""
        if not self.prior_epoch_summaries:
            return None
        payload: dict[str, Any] = {
            "epochs": list(self.prior_epoch_summaries),
            "guidance": prior_attempts_guidance(self.prior_epoch_summaries),
        }
        if self.visual_diff_summary:
            payload["visual_diff_summary"] = self.visual_diff_summary
        return payload

    def maybe_compact(
        self,
        *,
        cell_records: Sequence[Mapping[str, Any]],
        obs_state: Mapping[str, Any],
        turn_images: Sequence[TurnImage],
        summarizer: Callable[..., tuple[str | None, str | None]] | None = None,
        timeout_s: float | None = None,
        stop_event: Any | None = None,
    ) -> bool:
        """Compact older cells when soft/hard triggers fire; returns True if compacted."""
        if not self.enabled:
            return False
        if stop_event is not None and stop_event.is_set():
            return False
        self.maybe_capture_epoch_start(turn_images)
        if not self.task and isinstance(obs_state.get("task"), str):
            self.task = str(obs_state["task"])

        window = cell_records[self.anchor :]
        since = len(window)
        if since <= 0:
            return False
        min_cells_for_tokens = max(4, self.config.soft_cells // 2)
        window_tokens = (
            estimate_window_tokens(window) if since >= min_cells_for_tokens else 0
        )
        soft_hit = (self.config.soft_cells > 0 and since >= self.config.soft_cells) or (
            since >= min_cells_for_tokens
            and self.config.soft_window_tokens > 0
            and window_tokens >= self.config.soft_window_tokens
        )
        hard_hit = (self.config.hard_cells > 0 and since >= self.config.hard_cells) or (
            since >= min_cells_for_tokens
            and self.config.hard_window_tokens > 0
            and window_tokens >= self.config.hard_window_tokens
        )
        holding_state = self.detect_holding(obs_state)
        if not (hard_hit or (soft_hit and holding_state is not True)):
            return False

        keep_tail = min(self.config.keep_recent_cells, max(0, since - 1))
        start_cell = self.anchor
        end_cell = len(cell_records) - keep_tail
        compact_slice = cell_records[start_cell:end_cell]
        compacted_epoch = self.epoch + 1
        prior_epochs_before = list(self.prior_epoch_summaries)

        if self.config.epoch_summarizer is not None:
            epoch_summary, stats, digest_text = self.config.epoch_summarizer(
                compact_slice,
                epoch_index=compacted_epoch,
                start_cell=start_cell,
                end_cell=end_cell,
            )
        else:
            epoch_summary, stats, digest_text = summarize_epoch_facts(
                compact_slice,
                epoch_index=compacted_epoch,
                start_cell=start_cell,
                end_cell=end_cell,
                use_manipulation_extractor=self.config.use_manipulation_extractor,
            )

        before_png = self._epoch_start_png
        after_png, after_cam = select_overview_png(turn_images)
        visual_summary = None
        visual_error = None
        if self.config.mode == "hybrid":
            img_cam = after_cam or self._epoch_start_cam or "overview"
            if after_png is None:
                visual_summary, visual_error = None, "no_images"
            elif timeout_s is not None and float(timeout_s) <= 0.0:
                visual_summary, visual_error = None, "wall_budget_exhausted"
            elif callable(summarizer):
                sys_prompt, user_text = build_visual_diff_prompt(
                    task=self.task,
                    epoch_digest=digest_text,
                    prior_epochs=prior_epochs_before,
                    previous_visual_summary=self.visual_diff_summary,
                    compaction_hint=self.config.compaction_hint,
                )
                try:
                    raw_summary, visual_error = summarizer(
                        system_prompt=sys_prompt,
                        user_text=user_text,
                        before_png_bytes=_resize_png_for_summary(before_png),
                        after_png_bytes=_resize_png_for_summary(after_png),
                        image_camera=img_cam,
                        timeout_s=timeout_s,
                    )
                    if visual_error == "cancelled" or (
                        stop_event is not None and stop_event.is_set()
                    ):
                        return False
                    if visual_error is None:
                        visual_summary = sanitize_visual_diff_text(raw_summary)
                        if not visual_summary:
                            visual_error = "sanitized_empty"
                except Exception as exc:
                    logger.warning("Visual-diff summarizer failed: %s", exc)
                    visual_summary = None
                    visual_error = f"{type(exc).__name__}: {exc}"
            else:
                visual_summary, visual_error = None, "missing_summarizer"
            self.visual_diff_summary = visual_summary if visual_summary else None

        self.prior_epoch_summaries.append(epoch_summary)
        if len(self.prior_epoch_summaries) > MAX_PRIOR_EPOCH_SUMMARIES:
            self.prior_epoch_summaries = self.prior_epoch_summaries[
                -MAX_PRIOR_EPOCH_SUMMARIES:
            ]

        if after_png:
            self._epoch_start_png = after_png
            self._epoch_start_cam = after_cam

        self.anchor = end_cell
        self.epoch = compacted_epoch

        if self.output_dir is not None:
            try:
                comp_dir = self.output_dir / "compactions"
                comp_dir.mkdir(parents=True, exist_ok=True)
                audit = {
                    "mode": self.config.mode,
                    "benchmark": self.benchmark,
                    "epoch": int(compacted_epoch),
                    "compacted_cells": list(epoch_summary["cells"]),
                    "retained_tail_cells": keep_tail,
                    "holding_state": (
                        "unknown" if holding_state is None else holding_state
                    ),
                    "epoch_summary": epoch_summary,
                    "stats": stats,
                    "digest_text": digest_text,
                    "visual_diff_summary": visual_summary,
                    "retained_visual_diff_summary": self.visual_diff_summary,
                    "visual_error": visual_error,
                    "had_before_image": before_png is not None,
                    "had_after_image": after_png is not None,
                }
                (comp_dir / f"epoch_{compacted_epoch:02d}.json").write_text(
                    json.dumps(audit, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            except Exception as exc:
                logger.warning("Failed to write compaction audit record: %s", exc)
        return True
