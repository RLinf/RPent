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

"""Stateless code-policy execution loop aligned with lento's submit-then-execute flow."""

from __future__ import annotations

import json
import math
import queue
import random
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from rpent.code_policy.toolkit import CodePolicyTools
from rpent.dashboard.events import (
    DashboardEventSink,
    NullDashboardEventSink,
    TranscriptEvent,
    UsageEvent,
)
from rpent.dashboard.interaction import DashboardInteractionPort
from rpent.planner.base import Planner, PlannerResult
from rpent.planner.capabilities import InputTokenBudgetExceeded
from rpent.planner.stop import normalize_stop_info
from rpent.prompt.stateless_code import adapt_stateless_system_prompt
from rpent.stateless.async_observer import (
    AsyncEnvironmentObserver,
    ObserverVerdict,
    select_observer_reference_images,
)
from rpent.stateless.contracts import (
    DEFAULT_CAPACITY_FAST_RETRIES,
    DEFAULT_MAX_CELLS,
    DEFAULT_MAX_INPUT_TOKENS,
    DEFAULT_MIN_ATTEMPT_BUDGET_S,
    DEFAULT_TURN_RETRIES,
    DEFAULT_TURN_RETRY_BACKOFF_S,
    DEFAULT_TURN_RETRY_MAX_BACKOFF_S,
    BackendTurnResult,
    StatelessBackend,
    StatelessLimits,
    TurnImage,
    check_input_budget,
    is_transient_turn_error,
)
from rpent.stateless.feedback_layout import (
    SUPPORTED_FULL_FEEDBACK_LAYOUTS,
)
from rpent.stateless.history import build_fitted_turn_context
from rpent.tools.base import ToolResult
from rpent.tools.toolkit import Toolkit
from rpent.utils.logging import get_logger
from rpent.utils.telemetry import (
    ActionTiming,
    SessionClock,
    TurnOverlapSpan,
    summarize_clocks,
    summarize_turn_overlap,
    write_timings_jsonl,
)

if TYPE_CHECKING:
    from rpent.inference.discovery import InferenceContext

logger = get_logger("stateless")


def _select_observer_reference_images(
    turn_images: Sequence[TurnImage],
) -> list[TurnImage]:
    """Select up to two reference views (primary + wrist) for observer comparison."""
    return select_observer_reference_images(turn_images)


def _is_worker_cancelled(meta: Mapping[str, Any]) -> bool:
    exc = meta.get("exception")
    return (
        bool(meta.get("interrupted"))
        and not meta.get("timed_out")
        and not meta.get("observer_interrupted")
        and isinstance(exc, Mapping)
        and exc.get("type") == "InterruptedError"
    )


def _format_camera_label(meta: Mapping[str, Any], index: int) -> str:
    label = meta.get("label")
    if isinstance(label, str) and label.strip():
        return label
    camera = str(meta.get("camera") or f"camera_{index}")
    obs_id = meta.get("observation_id")
    width = meta.get("width")
    height = meta.get("height")
    if obs_id is not None and width is not None and height is not None:
        return (
            f"Current camera: {camera}; observation_id={obs_id}; "
            f"image_width={width}, image_height={height}; "
            "pixel_xy=[column,row] (zero-based)"
        )
    return f"Current camera: {camera}"


def _extract_observation(
    result: ToolResult, *, no_images: bool
) -> tuple[dict[str, Any], list[TurnImage]]:
    data = result.data if isinstance(result.data, Mapping) else {}
    if isinstance(data.get("state"), Mapping):
        obs_state = deepcopy(dict(data["state"]))
    else:
        obs_state = {
            key: deepcopy(value) for key, value in data.items() if key != "images"
        }

    images_meta = data.get("images")
    meta_list = images_meta if isinstance(images_meta, list) else []
    turn_images: list[TurnImage] = []
    if not no_images and result.images:
        for index, png_bytes in enumerate(result.images):
            meta = (
                dict(meta_list[index])
                if index < len(meta_list) and isinstance(meta_list[index], Mapping)
                else {}
            )
            label = _format_camera_label(meta, index)
            turn_images.append(TurnImage(label=label, png_bytes=png_bytes, meta=meta))
    return obs_state, turn_images


_STATELESS_STOP_CATEGORIES: dict[str, str] = {
    "finish": "finish",
    "finish_requested": "finish",
    "native_task_success": "finish",
    "cell_budget": "budget",
    "environment_terminal": "budget",
    "response_truncated": "budget",
    "step_budget": "budget",
    "token_window_exceeded": "budget",
    "wall_budget_exhausted": "timeout",
    "retry_wall_budget_exhausted": "error",
    "model_returned_without_code": "completed",
    "cancelled": "cancelled",
    "interrupted": "cancelled",
    "host_error": "error",
    "execution_state_unknown": "error",
}


def _build_stateless_stop_info(
    *,
    stop_reason: str | None,
    finish_result: Mapping[str, Any] | None,
    error: str | None,
    execution_certain: bool,
    cleanup_complete: bool,
    process_interrupted: bool,
) -> dict[str, Any]:
    """Build a #352-compatible ``stop_info`` payload preserving raw stateless reasons."""
    finish_accepted = (
        isinstance(finish_result, Mapping) and finish_result.get("_finish") is True
    )
    category: str | None = (
        _STATELESS_STOP_CATEGORIES.get(stop_reason) if stop_reason else None
    )
    if stop_reason == "model_returned_without_code" and error is not None:
        category = "error"
    elif category is None and finish_accepted and error is None:
        category = "finish"

    is_uncertain_state = stop_reason == "execution_state_unknown"
    effective_certain = bool(execution_certain and not is_uncertain_state)
    result_delivery_complete = (
        stop_reason
        not in {"host_error", "execution_state_unknown", "retry_wall_budget_exhausted"}
        and not process_interrupted
    )
    raw: dict[str, Any] = {
        "execution_certain": effective_certain,
        "result_delivery_complete": result_delivery_complete,
        "cleanup_complete": bool(cleanup_complete),
        "allow_new_session": False,
        "process_interrupted": bool(process_interrupted),
    }
    if stop_reason:
        raw["reason"] = stop_reason
    if category is not None:
        raw["category"] = category
    return normalize_stop_info(
        raw,
        reason=stop_reason,
        error=error,
        finish_accepted=finish_accepted,
    )


def _format_observer_interrupt_directive(alert: Mapping[str, Any]) -> str:
    """Format a clear recovery directive for interrupted/anomalous ACT receipts."""
    severity = str(alert.get("severity") or "critical").strip() or "critical"
    summary = str(alert.get("summary") or "environment anomaly detected").strip()
    action = str(
        alert.get("recommended_action")
        or "Lift if needed and re-localize target before acting."
    ).strip()
    return (
        f"OBSERVER INTERRUPTED ({severity}): {summary}. "
        f"Action: {action}. Prior target coordinates are stale; "
        "do NOT close gripper or continue the aborted trajectory—"
        "lift if needed and re-localize first."
    )


def _enrich_cell_calls_with_observer_alert(
    cell_calls: Sequence[Mapping[str, Any]],
    alert: Mapping[str, Any],
    *,
    interrupted: bool,
) -> list[dict[str, Any]]:
    """Attach observer directive onto a shallow copy of ``cell_calls``."""
    copied = [deepcopy(dict(c)) for c in cell_calls]
    if not copied:
        return copied
    directive = _format_observer_interrupt_directive(alert)
    target_idx: int | None = None
    raw_act_idx = alert.get("act_index")
    if isinstance(raw_act_idx, int) and 1 <= raw_act_idx <= len(copied):
        target_idx = raw_act_idx - 1
    if target_idx is None:
        for idx in range(len(copied) - 1, -1, -1):
            res = copied[idx].get("result")
            if isinstance(res, Mapping) and (
                res.get("interrupted") is True
                or res.get("code") == "tool_cancelled"
                or res.get("error") is not None
            ):
                target_idx = idx
                break
    if target_idx is None:
        target_idx = len(copied) - 1

    call = copied[target_idx]
    res = call.get("result")
    if isinstance(res, dict):
        inner = (
            res.get("result")
            if (
                "result" in res
                and "state" in res
                and isinstance(res.get("result"), dict)
            )
            else res
        )
        if (
            interrupted
            or inner.get("interrupted") is True
            or inner.get("code") == "tool_cancelled"
            or "error" in inner
        ):
            inner["error"] = directive
        else:
            inner["observer_warning"] = directive
    else:
        call["error"] = directive
    return copied


def _attach_late_alerts_to_last_cell(
    cell_records: list[dict[str, Any]],
    last_cell: int,
    alerts: Sequence[Mapping[str, Any]],
) -> None:
    """Record late post-ACT observer alerts onto ``cell_records[-1]``."""
    if not cell_records or not alerts:
        return
    last_rec = cell_records[-1]
    if last_rec.get("cell") != last_cell:
        return
    existing = list(last_rec.get("observer_alerts") or [])
    existing.extend(dict(a) for a in alerts)
    last_rec["observer_alerts"] = existing
    calls = last_rec.get("calls")
    if isinstance(calls, list) and calls:
        last_rec["calls"] = _enrich_cell_calls_with_observer_alert(
            calls,
            alerts[-1],
            interrupted=bool(last_rec.get("observer_interrupted", False)),
        )


def _state_with_measurements_cutoff(
    obs_state: Mapping[str, Any],
    cutoff: int,
) -> Mapping[str, Any]:
    """Return ``obs_state`` with pre-anomaly measurements hidden when ``cutoff > 0``."""
    if cutoff <= 0:
        return obs_state
    measurements = obs_state.get("measurements")
    if not isinstance(measurements, list):
        return obs_state
    trimmed = dict(obs_state)
    trimmed["measurements"] = list(measurements[cutoff:])
    return trimmed


def _classify_cell_stop_reason(
    cell_result: Mapping[str, Any],
    finish_result: Mapping[str, Any] | None,
) -> str:
    if finish_result is not None:
        return str(finish_result.get("stop_reason") or "finish_requested")
    if cell_result.get("timed_out"):
        return "python_timeout"
    if cell_result.get("observer_interrupted"):
        return "observer_interrupted"
    if cell_result.get("interrupted"):
        return "worker_interrupted"
    if cell_result.get("act_call_limit_reached"):
        return "act_call_limit"
    if cell_result.get("exception") is not None:
        return "python_exception"
    return "cell_complete"


def _turn_image_records(
    turn_images: list[TurnImage],
    turn_result: BackendTurnResult | None = None,
) -> list[dict[str, Any]]:
    meta = turn_result.metadata if turn_result is not None else {}
    saved = meta.get("input_images") if isinstance(meta, Mapping) else None
    if isinstance(saved, list) and len(saved) == len(turn_images):
        return [dict(item) for item in saved if isinstance(item, Mapping)]
    return [{"label": img.label, **img.meta} for img in turn_images]


def _turn_observability_fields(
    turn_result: BackendTurnResult | None,
) -> dict[str, Any]:
    if turn_result is None or not isinstance(turn_result.metadata, Mapping):
        return {}
    meta = turn_result.metadata
    extra: dict[str, Any] = {}
    if meta.get("reasoning"):
        extra["reasoning"] = meta["reasoning"]
    if meta.get("thread_id"):
        extra["thread_id"] = meta["thread_id"]
    if meta.get("turn_id"):
        extra["turn_id"] = meta["turn_id"]
    return extra


class StatelessCodeLoop(Planner):
    """Run a robot-agnostic stateless submit-then-execute Python code loop.

    Each turn:
    1. Reads the latest state and images via the robot's host-only ``observe``
       tool (if registered).
    2. Builds ``[system, user]`` with ``single_copy_cells_and_acts.v1`` history
       and checks text budget (``utf8_bytes // 3 <= max_input_tokens``).
    3. Submits the turn to ``backend`` to obtain at most one validated
       ``python(code)`` cell without executing robot actions inside the turn.
    4. Executes the cell in ``CodePolicyTools``' persistent Python worker and
       projects its calls into the next turn's history.
    5. Stops on ``_finish``, ``cell_budget``, ``model_returned_without_code``,
       ``token_window_exceeded``, cancellation, or ``host_error``.
    """

    def __init__(
        self,
        *,
        backend: StatelessBackend,
        output_dir: str | Path,
        max_cells: int | None = DEFAULT_MAX_CELLS,
        max_input_tokens: int = DEFAULT_MAX_INPUT_TOKENS,
        turn_timeout_s: float | None = None,
        wall_timeout_s: float | None = None,
        min_attempt_budget_s: float | None = None,
        turn_retries: int = DEFAULT_TURN_RETRIES,
        capacity_fast_retries: int | None = DEFAULT_CAPACITY_FAST_RETRIES,
        turn_retry_backoff_s: float = DEFAULT_TURN_RETRY_BACKOFF_S,
        turn_retry_max_backoff_s: float | None = None,
        dashboard_events: DashboardEventSink | None = None,
        no_images: bool = False,
        full_feedback_layout: str | None = None,
        async_observer: AsyncEnvironmentObserver | None = None,
        inference_context: InferenceContext | None = None,
        evict_on_turn_end: bool = True,
        auto_bind_observer: bool = True,
    ) -> None:
        if (
            full_feedback_layout is not None
            and full_feedback_layout not in SUPPORTED_FULL_FEEDBACK_LAYOUTS
        ):
            raise ValueError(
                f"unsupported full_feedback_layout: {full_feedback_layout!r}"
            )
        if max_cells is not None and (type(max_cells) is not int or max_cells < 1):
            raise ValueError("max_cells must be a positive integer or None")
        if type(max_input_tokens) is not int or max_input_tokens < 1:
            raise ValueError("max_input_tokens must be a positive integer")
        if wall_timeout_s is not None and (
            not math.isfinite(wall_timeout_s) or wall_timeout_s <= 0
        ):
            raise ValueError("wall_timeout_s must be finite and positive")
        if min_attempt_budget_s is not None and (
            not math.isfinite(min_attempt_budget_s) or min_attempt_budget_s < 0
        ):
            raise ValueError("min_attempt_budget_s must be finite and non-negative")
        if type(turn_retries) is not int or turn_retries < 0:
            raise ValueError("turn_retries must be a non-negative integer")
        if capacity_fast_retries is not None and (
            type(capacity_fast_retries) is not int or capacity_fast_retries < 0
        ):
            raise ValueError(
                "capacity_fast_retries must be a non-negative integer or None"
            )
        if not math.isfinite(turn_retry_backoff_s) or turn_retry_backoff_s < 0:
            raise ValueError("turn_retry_backoff_s must be finite and non-negative")
        if turn_retry_max_backoff_s is not None and (
            not math.isfinite(turn_retry_max_backoff_s) or turn_retry_max_backoff_s < 0
        ):
            raise ValueError("turn_retry_max_backoff_s must be finite and non-negative")
        self.backend = backend
        self.output_dir = Path(output_dir) / "stateless"
        self.max_cells = max_cells
        self.max_input_tokens = max_input_tokens
        self.turn_timeout_s = turn_timeout_s
        self.wall_timeout_s = (
            float(wall_timeout_s) if wall_timeout_s is not None else None
        )
        if self.wall_timeout_s is None:
            self._min_attempt_budget_s = 0.0
        elif min_attempt_budget_s is not None:
            self._min_attempt_budget_s = float(min_attempt_budget_s)
        else:
            self._min_attempt_budget_s = min(
                DEFAULT_MIN_ATTEMPT_BUDGET_S, self.wall_timeout_s * 0.1
            )
        self.turn_retries = turn_retries
        self.capacity_fast_retries = capacity_fast_retries
        self.turn_retry_backoff_s = float(turn_retry_backoff_s)
        self.turn_retry_max_backoff_s = (
            float(turn_retry_max_backoff_s)
            if turn_retry_max_backoff_s is not None
            else max(DEFAULT_TURN_RETRY_MAX_BACKOFF_S, self.turn_retry_backoff_s)
        )
        self.dashboard_events = dashboard_events or NullDashboardEventSink()
        self.no_images = no_images
        self.full_feedback_layout = full_feedback_layout
        self.inference_context = inference_context
        self.evict_on_turn_end = bool(evict_on_turn_end)
        self._standalone_evict_supported: bool | None = None
        if (
            async_observer is None
            and auto_bind_observer
            and inference_context is not None
            and inference_context.observer is not None
            and inference_context.observer.url
            and inference_context.observer.model_id
        ):
            async_observer = AsyncEnvironmentObserver.from_inference_context(
                inference_context,
                output_dir=self.output_dir,
            )
        self.async_observer = async_observer

    def _compaction_target_tokens(self, *, discovered_max_context: int | None) -> int:
        """Return conservative prompt-token threshold for rolling history compaction."""
        backend_max_tokens = int(getattr(self.backend, "max_tokens", 0) or 0)
        model_name = str(getattr(self.backend, "model_name", "") or "").lower()
        budget = self.max_input_tokens
        if discovered_max_context is not None and discovered_max_context > 0:
            reserve = (
                max(backend_max_tokens, 2048)
                if discovered_max_context >= 16384
                else max(256, discovered_max_context // 8)
            )
            budget = min(budget, max(1024, discovered_max_context - reserve))
        elif (
            self.backend.transport_name == "api"
            and "qwen" in model_name
            and budget >= 300_000
        ):
            # Default 300k budget exceeds typical 64k Qwen context limits.
            reserve = max(backend_max_tokens, 2048)
            budget = min(budget, max(8192, 65536 - reserve))
        elif budget >= 16384 and 0 < backend_max_tokens < budget // 2:
            budget = min(budget, budget - backend_max_tokens)
        return max(1, int(budget * 0.94)) if budget >= 4096 else budget

    def _evict_planner_turn(self, *, episode_id: str, turn: int) -> None:
        """Send best-effort turn-end ``POST /v1/ruainfer/evict`` to the planner."""
        if not self.evict_on_turn_end:
            return
        if self.inference_context is not None:
            self.inference_context.evict_planner(
                episode_id=episode_id,
                turn=turn,
                session_id=episode_id,
                mode="whole_round",
                keep_latest=16,
            )
            return
        if self._standalone_evict_supported is False:
            return
        planner_ep = getattr(self.backend, "planner_endpoint", None)
        planner_url = (
            getattr(planner_ep, "url", None) if planner_ep is not None else None
        )
        if not planner_url:
            return
        from rpent.inference.discovery import _openai_origin_url
        from rpent.inference.transport import http_post_json

        evict_url = f"{_openai_origin_url(str(planner_url))}/v1/ruainfer/evict"
        headers: dict[str, str] = {}
        api_key = getattr(planner_ep, "api_key", None)
        if api_key and api_key != "EMPTY":
            headers["Authorization"] = f"Bearer {api_key}"
        try:
            status, _ = http_post_json(
                evict_url,
                {"episode_id": episode_id, "turn": int(turn)},
                headers=headers,
                timeout_s=1.0,
            )
        except Exception as exc:
            logger.debug("Best-effort planner evict skipped (%s): %s", evict_url, exc)
            return
        if status in {404, 405, 501}:
            self._standalone_evict_supported = False
        elif 200 <= status < 300:
            self._standalone_evict_supported = True

    def _remaining_wall_s(self, started: float) -> float | None:
        if self.wall_timeout_s is None:
            return None
        return self.wall_timeout_s - (time.monotonic() - started)

    def _retry_backoff_seconds(self, retry_index: int = 0) -> float:
        if self.turn_retry_backoff_s <= 0:
            return 0.0
        exponent = max(0, retry_index)
        base_delay = self.turn_retry_backoff_s * (2**exponent)
        if self.turn_retry_max_backoff_s > 0:
            base_delay = min(base_delay, self.turn_retry_max_backoff_s)
        max_jitter = min(5.0, base_delay * 0.25)
        return base_delay + random.uniform(0.0, max_jitter)

    def solve(
        self,
        *,
        system_prompt: str,
        user_message: str,
        toolkit: Toolkit,
        max_turns: int,
        input_queue: queue.Queue[str | None] | None = None,
        dashboard_interaction: DashboardInteractionPort | None = None,
    ) -> PlannerResult:
        if not isinstance(toolkit, CodePolicyTools):
            raise TypeError(
                "StatelessCodeLoop requires a CodePolicyTools toolkit "
                "(use --policy-mode code)"
            )
        if max_turns < 1:
            raise ValueError("max_turns must be positive")

        self.output_dir.mkdir(parents=True, exist_ok=True)
        episode_id = self.output_dir.parent.name or uuid4().hex[:12]
        effective_max_cells = (
            self.max_cells if self.max_cells is not None else max_turns
        )
        limits = StatelessLimits(
            timeout_s=toolkit.timeout_s,
            max_act_calls=toolkit.max_calls,
            max_cells=effective_max_cells,
            max_data_bytes=toolkit.max_data_bytes,
        )

        effective_system_prompt = adapt_stateless_system_prompt(
            system_prompt,
            transport=self.backend.transport_name,
            model=self.backend.model_name,
        )
        (self.output_dir / "system_prompt.txt").write_text(
            effective_system_prompt, encoding="utf-8"
        )

        attach_capture = getattr(self.backend, "attach_capture", None)
        if callable(attach_capture):
            try:
                capture_state = toolkit.state
            except RuntimeError:
                capture_state = None
            attach_capture(capture_state, uuid4().hex)

        stop_event = threading.Event()
        watcher_done = threading.Event()
        watcher_thread = self._start_interrupt_watcher(
            stop_event=stop_event,
            watcher_done=watcher_done,
            toolkit=toolkit,
            input_queue=input_queue,
            dashboard_interaction=dashboard_interaction,
        )

        if self.async_observer is not None:
            self.async_observer.set_output_dir(self.output_dir)

            def _on_act_completed(
                entry: dict[str, Any],
                provide_images: Callable[[], tuple[list[dict[str, Any]], list[bytes]]],
            ) -> None:
                tool_name = str(entry.get("tool") or "")
                if not self.async_observer.should_observe(tool_name):
                    return
                turn_imgs: list[TurnImage] = []
                if not self.no_images and self.async_observer.config.include_images:
                    image_metas, pngs = provide_images()
                    for idx, png_bytes in enumerate(pngs):
                        meta = (
                            dict(image_metas[idx])
                            if idx < len(image_metas)
                            and isinstance(image_metas[idx], Mapping)
                            else {}
                        )
                        turn_imgs.append(
                            TurnImage(
                                label=_format_camera_label(meta, idx),
                                png_bytes=png_bytes,
                                meta=meta,
                            )
                        )
                self.async_observer.submit_act(
                    cell_index=int(entry.get("cell") or toolkit.current_cell or 0),
                    act_index=int(entry.get("call") or 0),
                    tool_name=tool_name,
                    arguments=dict(entry.get("arguments") or {}),
                    receipt=dict(entry.get("result") or {}),
                    images=turn_imgs,
                )

            def _on_act_started(
                entry: dict[str, Any],
                provide_before_images: Callable[
                    [], tuple[list[dict[str, Any]], list[bytes]]
                ],
            ) -> None:
                tool_name = str(entry.get("tool") or "")
                if not self.async_observer.should_observe_mid_act(tool_name):
                    return
                before_imgs: list[TurnImage] = []
                if (
                    not self.no_images
                    and self.async_observer.config.include_images
                    and not self.async_observer.has_before_act_reference
                ):
                    image_metas, pngs = provide_before_images()
                    for idx, png_bytes in enumerate(pngs):
                        meta = (
                            dict(image_metas[idx])
                            if idx < len(image_metas)
                            and isinstance(image_metas[idx], Mapping)
                            else {}
                        )
                        before_imgs.append(
                            TurnImage(
                                label=_format_camera_label(meta, idx),
                                png_bytes=png_bytes,
                                meta=meta,
                            )
                        )
                    before_imgs = _select_observer_reference_images(before_imgs)
                self.async_observer.begin_act(
                    cell_index=int(entry.get("cell") or toolkit.current_cell or 0),
                    act_index=int(entry.get("call") or 0),
                    tool_name=tool_name,
                    arguments=dict(entry.get("arguments") or {}),
                    before_images=before_imgs,
                )

            def _on_act_step(
                entry: dict[str, Any], step_payload: Mapping[str, Any]
            ) -> None:
                tool_name = str(entry.get("tool") or "")
                if not self.async_observer.should_observe_mid_act(tool_name):
                    return
                frames = (
                    step_payload.get("frames") or ()
                    if (
                        not self.no_images and self.async_observer.config.include_images
                    )
                    else ()
                )
                self.async_observer.submit_act_step(
                    cell_index=int(entry.get("cell") or toolkit.current_cell or 0),
                    act_index=int(entry.get("call") or 0),
                    tool_name=tool_name,
                    arguments=dict(entry.get("arguments") or {}),
                    step_index=int(step_payload.get("step_index") or 0),
                    frames=frames,
                    eef_pos=step_payload.get("eef_pos"),
                    gripper_qpos=step_payload.get("gripper_qpos"),
                    target_pos=step_payload.get("target_pos"),
                    control_steps=step_payload.get("control_steps"),
                )

            def _on_act_finished(entry: dict[str, Any]) -> None:
                self.async_observer.end_act(
                    cell_index=int(entry.get("cell") or toolkit.current_cell or 0),
                    act_index=int(entry.get("call") or 0),
                )

            def _on_cell_interrupt(verdict: ObserverVerdict) -> bool:
                when = "during" if verdict.request_id.startswith("mid_") else "after"
                reason = (
                    f"Async environment observer interrupted cell {verdict.cell_index} "
                    f"{when} {verdict.tool_name} ({verdict.severity}): {verdict.summary}"
                )
                return toolkit.interrupt_cell_for_replan(
                    reason, cell=verdict.cell_index
                )

            def _on_planner_interrupt(verdict: ObserverVerdict) -> bool:
                _ = verdict
                cancel_turn = getattr(self.backend, "cancel_turn", None)
                if callable(cancel_turn):
                    return bool(cancel_turn())
                return False

            self.async_observer.bind_session(
                task_description=user_message,
                on_cell_interrupt=_on_cell_interrupt,
                on_planner_interrupt=_on_planner_interrupt,
                on_capture_live_images=toolkit.capture_live_observation_images,
            )
            toolkit.set_act_completed_hook(_on_act_completed)
            toolkit.set_act_step_hooks(
                on_act_started=_on_act_started,
                on_act_step=_on_act_step,
                on_act_finished=_on_act_finished,
            )

        started = time.monotonic()
        active_observer_alerts: list[dict[str, Any]] = []
        discovered_max_context: int | None = None
        compaction_start_idx = 0
        stale_measurements_cutoff = 0
        last_executed_cell: int | None = None
        cell_records: list[dict[str, Any]] = []
        transcript_messages: list[dict[str, Any]] = []
        finish_result: dict[str, Any] | None = None
        stop_reason: str | None = None
        stop_detail: str | None = None
        error: str | None = None
        error_preceded_cancel = False
        execution_certain = True
        process_interrupted = False
        cleanup_complete = True
        turns_used = 0
        cells_executed = 0
        total_tool_calls = 0
        total_input_tokens = 0
        total_cached_input_tokens = 0
        total_output_tokens = 0
        total_reasoning_output_tokens = 0
        total_requests = 0
        total_transient_retries = 0
        total_capacity_fast_retries = 0
        total_timeout_or_other_retries = 0
        duplex_enabled = callable(getattr(self.backend, "submit_and_execute_turn", None))
        duplex_executor: Any = None
        duplex_clock: SessionClock | None = None
        duplex_spans: list[TurnOverlapSpan] = []
        duplex_timings: list[ActionTiming] = []
        duplex_stmts = 0
        duplex_coalesced = 0
        duplex_aborts = 0
        duplex_prefetch = 0
        if duplex_enabled:
            from rpent.stateless.duplex_stream import DuplexTurnExecutor

            duplex_executor = DuplexTurnExecutor(toolkit, stop_event=stop_event)
            duplex_clock = SessionClock()

        try:
            for turn in range(1, effective_max_cells + 1):
                if stop_event.is_set():
                    stop_reason = "cancelled"
                    break

                remaining_wall = self._remaining_wall_s(started)
                if (
                    remaining_wall is not None
                    and remaining_wall <= self._min_attempt_budget_s
                ):
                    stop_reason = "wall_budget_exhausted"
                    stop_detail = (
                        f"episode wall budget {self.wall_timeout_s:g}s exhausted "
                        f"before turn {turn} (remaining={max(0.0, remaining_wall):.1f}s)"
                    )
                    logger.warning("Stateless loop stopping cleanly: %s", stop_detail)
                    break

                turn_started = time.monotonic()
                turn_attempts: list[dict[str, Any]] = []
                turn_retries_used = 0
                turn_capacity_retries_used = 0
                turn_other_retries_used = 0
                exhausted_detail: str | None = None
                wall_exhausted_detail: str | None = None
                retry_blocked_by_wall = False
                turn_input_tokens = 0
                turn_cached_input_tokens = 0
                turn_output_tokens = 0
                turn_reasoning_output_tokens = 0
                turn_requests = 0
                turn_result = BackendTurnResult(
                    code=None, status="error", error="no submission attempt executed"
                )
                budget_exceeded: InputTokenBudgetExceeded | None = None
                estimated_tokens = 0
                user_text = ""
                turn_images: list[TurnImage] = []
                abort_episode_early = False
                cancelled_at_attempt = False

                observer_replan_idx = 0
                context_overflow_retries = 0
                while True:
                    if toolkit.has_underlying_tool("observe"):
                        obs_result = toolkit.execute_host_tool("observe", {})
                        if obs_result.execution_uncertain:
                            execution_certain = False
                        if stop_event.is_set() or (
                            isinstance(obs_result.data, Mapping)
                            and obs_result.data.get("code") == "tool_cancelled"
                        ):
                            stop_reason = "cancelled"
                            abort_episode_early = True
                            break
                        if obs_result.is_error:
                            stop_reason = "host_error"
                            error = f"observe failed: {obs_result.data.get('error')}"
                            error_preceded_cancel = True
                            abort_episode_early = True
                            break
                        if (
                            isinstance(obs_result.data, Mapping)
                            and obs_result.data.get("_finish") is True
                        ):
                            finish_result = dict(obs_result.data)
                            stop_reason = str(
                                finish_result.get("stop_reason") or "finish"
                            )
                            if stop_reason == "execution_state_unknown":
                                error_preceded_cancel = True
                            abort_episode_early = True
                            break
                        obs_state, turn_images = _extract_observation(
                            obs_result, no_images=self.no_images
                        )
                        if (
                            self.inference_context is not None
                            and self.inference_context.supports_observation_store
                            and turn_images
                        ):
                            put_res = self.inference_context.put_observation(
                                episode_id,
                                frames=[
                                    {
                                        "camera": str(
                                            img.meta.get("camera")
                                            or img.meta.get("camera_id")
                                            or f"cam_{idx}"
                                        ),
                                        "bytes": img.png_bytes,
                                        "meta": dict(img.meta),
                                    }
                                    for idx, img in enumerate(turn_images)
                                    if img.png_bytes
                                ],
                                state=obs_state,
                            )
                            if put_res and isinstance(put_res.get("frames"), list):
                                for img, f_entry in zip(
                                    turn_images, put_res["frames"], strict=False
                                ):
                                    if f_entry.get("frame_ref"):
                                        img.meta["frame_ref"] = str(
                                            f_entry["frame_ref"]
                                        )
                    else:
                        obs_state = {"task": user_message}
                        turn_images = []

                    if stop_event.is_set():
                        stop_reason = "cancelled"
                        abort_episode_early = True
                        break

                    if self.async_observer is not None:
                        if last_executed_cell is not None:
                            await_fn = getattr(
                                self.async_observer, "await_cell_pending", None
                            )
                            if callable(await_fn):
                                await_fn(last_executed_cell, timeout_s=0.6)
                        newly_arrived = [
                            item.to_planner_alert()
                            for item in self.async_observer.consume_pending_anomalies()
                        ]
                        if newly_arrived:
                            active_observer_alerts.extend(newly_arrived)
                            if last_executed_cell is not None:
                                _attach_late_alerts_to_last_cell(
                                    cell_records, last_executed_cell, newly_arrived
                                )
                    if active_observer_alerts:
                        measurements = obs_state.get("measurements")
                        if (
                            isinstance(measurements, list)
                            and len(measurements) > stale_measurements_cutoff
                        ):
                            stale_measurements_cutoff = len(measurements)

                    def _assemble_user_text() -> tuple[str, int]:
                        nonlocal compaction_start_idx
                        target_budget = self._compaction_target_tokens(
                            discovered_max_context=discovered_max_context
                        )
                        state_for_turn = _state_with_measurements_cutoff(
                            obs_state, stale_measurements_cutoff
                        )
                        ctx, rendered, est_conservative = build_fitted_turn_context(
                            state=state_for_turn,
                            limits=limits,
                            namespace_epoch=toolkit.namespace_epoch,
                            cell_records=cell_records,
                            observer_alerts=active_observer_alerts or None,
                            system_prompt=effective_system_prompt,
                            image_count=len(turn_images),
                            target_input_tokens=target_budget,
                            full_feedback_layout=self.full_feedback_layout,
                            ensure_ascii=(self.backend.transport_name == "api"),
                            min_omitted_cells=compaction_start_idx,
                        )
                        compacted_meta = ctx.get("compacted_history")
                        if isinstance(compacted_meta, Mapping):
                            omitted = int(compacted_meta.get("omitted_cells") or 0)
                            if omitted > compaction_start_idx:
                                compaction_start_idx = omitted
                        return rendered, est_conservative

                    user_text, conservative_est_tokens = _assemble_user_text()

                    try:
                        estimated_tokens = check_input_budget(
                            self.max_input_tokens,
                            effective_system_prompt,
                            user_text,
                            *(img.label for img in turn_images),
                        )
                    except InputTokenBudgetExceeded as exc:
                        stop_reason = "token_window_exceeded"
                        stop_detail = str(exc)
                        self._write_turn_artifact(
                            turn=turn,
                            payload={
                                "planner_turn": turn,
                                "request_text": user_text,
                                "images": [
                                    {"label": img.label, **img.meta}
                                    for img in turn_images
                                ],
                                "estimated_input_tokens": exc.estimated_tokens,
                                "max_input_tokens": exc.limit,
                                "code": None,
                                "usage": {},
                                "stop_reason": stop_reason,
                                "stop_detail": stop_detail,
                                "error": None,
                                "elapsed_s": round(time.monotonic() - turn_started, 4),
                            },
                        )
                        abort_episode_early = True
                        break

                    if stop_event.is_set():
                        stop_reason = "cancelled"
                        abort_episode_early = True
                        break

                    if self.async_observer is not None:
                        late_arrived = [
                            item.to_planner_alert()
                            for item in self.async_observer.consume_pending_anomalies()
                        ]
                        if late_arrived:
                            active_observer_alerts.extend(late_arrived)
                            if last_executed_cell is not None:
                                _attach_late_alerts_to_last_cell(
                                    cell_records, last_executed_cell, late_arrived
                                )
                            measurements = obs_state.get("measurements")
                            if (
                                isinstance(measurements, list)
                                and len(measurements) > stale_measurements_cutoff
                            ):
                                stale_measurements_cutoff = len(measurements)
                            user_text, conservative_est_tokens = _assemble_user_text()
                            try:
                                estimated_tokens = check_input_budget(
                                    self.max_input_tokens,
                                    effective_system_prompt,
                                    user_text,
                                    *(img.label for img in turn_images),
                                )
                            except InputTokenBudgetExceeded as exc:
                                stop_reason = "token_window_exceeded"
                                stop_detail = str(exc)
                                abort_episode_early = True
                                break
                        self.async_observer.begin_planning(
                            turn,
                            reference_images=turn_images,
                            allow_interrupt=(observer_replan_idx < 2),
                        )

                    turn_result = BackendTurnResult(
                        code=None,
                        status="error",
                        error="no submission attempt executed",
                    )
                    duplex_exec: Any = None
                    frame_t = duplex_clock.now() if duplex_clock is not None else 0.0
                    cancelled_at_attempt = False
                    attempt_index = 0
                    while True:
                        attempt_index += 1
                        if stop_event.is_set():
                            cancelled_at_attempt = True
                            turn_result = BackendTurnResult(
                                code=None,
                                status="cancelled",
                                error="cancelled",
                                elapsed_s=0.0,
                            )
                            break

                        attempt_timeout_s = self.turn_timeout_s
                        remaining_wall = self._remaining_wall_s(started)
                        if remaining_wall is not None:
                            if remaining_wall <= self._min_attempt_budget_s:
                                wall_exhausted_detail = (
                                    f"episode wall budget {self.wall_timeout_s:g}s exhausted "
                                    f"before turn {turn} attempt {attempt_index} "
                                    f"(remaining={max(0.0, remaining_wall):.1f}s)"
                                )
                                if turn_attempts and turn_result.status == "error":
                                    retry_blocked_by_wall = True
                                logger.warning(
                                    "Stateless turn %d stopping cleanly: %s",
                                    turn,
                                    wall_exhausted_detail,
                                )
                                break
                            attempt_timeout_s = (
                                remaining_wall
                                if attempt_timeout_s is None
                                else min(attempt_timeout_s, remaining_wall)
                            )

                        attempt_started = time.monotonic()
                        duplex_exec = None
                        try:
                            if duplex_enabled:
                                predicted_duplex_cell = toolkit.current_cell + 1
                                if self.async_observer is not None:
                                    ref_images = (
                                        _select_observer_reference_images(turn_images)
                                        if (
                                            not self.no_images
                                            and self.async_observer.config.include_images
                                        )
                                        else []
                                    )
                                    self.async_observer.begin_cell(
                                        predicted_duplex_cell,
                                        "",
                                        reference_images=ref_images,
                                    )
                                try:
                                    turn_result, duplex_exec = (
                                        self.backend.submit_and_execute_turn(
                                            turn=turn,
                                            next_cell_index=cells_executed + 1,
                                            system_prompt=effective_system_prompt,
                                            user_text=user_text,
                                            images=turn_images,
                                            timeout_s=attempt_timeout_s,
                                            executor=duplex_executor,
                                            clock=duplex_clock,
                                            timings=duplex_timings,
                                            frame_t=frame_t,
                                        )
                                    )
                                finally:
                                    if self.async_observer is not None:
                                        self.async_observer.end_cell(
                                            predicted_duplex_cell
                                        )
                                if duplex_exec is not None:
                                    duplex_stmts += duplex_exec.statements_executed
                                    duplex_coalesced += duplex_exec.coalesced_statements
                                    duplex_prefetch += duplex_exec.prefetch_hints
                                    if duplex_exec.stream_aborted:
                                        duplex_aborts += 1
                                    if duplex_exec.statements_executed > 0:
                                        duplex_spans.append(duplex_exec.overlap_span)
                            else:
                                turn_result = self.backend.submit_turn(
                                    turn=turn,
                                    next_cell_index=cells_executed + 1,
                                    system_prompt=effective_system_prompt,
                                    user_text=user_text,
                                    images=turn_images,
                                    timeout_s=attempt_timeout_s,
                                )
                            cancelled_at_attempt = stop_event.is_set()
                        except InputTokenBudgetExceeded as exc:
                            budget_exceeded = exc
                            break

                        attempt_elapsed = round(
                            turn_result.elapsed_s
                            or (time.monotonic() - attempt_started),
                            4,
                        )
                        turn_input_tokens += turn_result.input_tokens
                        turn_cached_input_tokens += turn_result.cached_input_tokens
                        turn_output_tokens += turn_result.output_tokens
                        turn_reasoning_output_tokens += (
                            turn_result.reasoning_output_tokens
                        )
                        turn_requests += turn_result.requests

                        is_retryable = (
                            turn_result.status == "error"
                            and not stop_event.is_set()
                            and is_transient_turn_error(turn_result)
                        )
                        meta = turn_result.metadata or {}
                        retry_kind = (
                            "capacity_fast_retry"
                            if meta.get("retry_kind") == "capacity_fast_retry"
                            else "timeout_or_other"
                        )
                        attempt_record: dict[str, Any] = {
                            "attempt": attempt_index,
                            "status": turn_result.status,
                            "retryable": is_retryable,
                            "retry_kind": retry_kind if is_retryable else None,
                            "error": turn_result.error,
                            "elapsed_s": attempt_elapsed,
                            "requests": turn_result.requests,
                            "backend_retries": int(meta.get("retries", 0)),
                        }
                        turn_attempts.append(attempt_record)

                        if not is_retryable:
                            break
                        if retry_kind == "capacity_fast_retry":
                            if (
                                self.capacity_fast_retries is not None
                                and turn_capacity_retries_used
                                >= self.capacity_fast_retries
                            ):
                                exhausted_detail = "capacity_fast_retries_exhausted"
                                break
                            limit_for_kind: int | None = self.capacity_fast_retries
                            retry_index_for_kind = turn_capacity_retries_used
                        else:
                            if turn_other_retries_used >= self.turn_retries:
                                exhausted_detail = "transient_retries_exhausted"
                                break
                            limit_for_kind = self.turn_retries
                            retry_index_for_kind = turn_other_retries_used

                        backoff_s = self._retry_backoff_seconds(retry_index_for_kind)
                        remaining_after_attempt = self._remaining_wall_s(started)
                        if (
                            remaining_after_attempt is not None
                            and (remaining_after_attempt - backoff_s)
                            <= self._min_attempt_budget_s
                        ):
                            wall_exhausted_detail = (
                                f"insufficient episode wall budget for retry on turn {turn} "
                                f"(remaining={max(0.0, remaining_after_attempt):.1f}s, "
                                f"backoff={backoff_s:.1f}s, "
                                f"min_attempt={self._min_attempt_budget_s:.1f}s)"
                            )
                            clamped_wall_timeout = (
                                cells_executed > 0
                                and remaining_after_attempt
                                <= self._min_attempt_budget_s
                                and retry_kind != "capacity_fast_retry"
                                and "timed out" in (turn_result.error or "").lower()
                                and attempt_timeout_s is not None
                                and (
                                    self.turn_timeout_s is None
                                    or attempt_timeout_s < self.turn_timeout_s
                                )
                                and attempt_elapsed >= attempt_timeout_s * 0.8
                            )
                            retry_blocked_by_wall = not clamped_wall_timeout
                            logger.warning(
                                "Stateless turn %d stopping cleanly: %s",
                                turn,
                                wall_exhausted_detail,
                            )
                            break

                        if retry_kind == "capacity_fast_retry":
                            turn_capacity_retries_used += 1
                            total_capacity_fast_retries += 1
                            used_for_kind = turn_capacity_retries_used
                        else:
                            turn_other_retries_used += 1
                            total_timeout_or_other_retries += 1
                            used_for_kind = turn_other_retries_used

                        turn_retries_used += 1
                        total_transient_retries += 1
                        attempt_record["backoff_s"] = round(backoff_s, 3)
                        limit_label = (
                            "inf" if limit_for_kind is None else str(limit_for_kind)
                        )
                        logger.warning(
                            "Stateless turn %d transient failure (%s) on attempt %d (%s); "
                            "retrying in %.1fs (%d/%s %s retries)",
                            turn,
                            retry_kind,
                            attempt_index,
                            turn_result.error,
                            backoff_s,
                            used_for_kind,
                            limit_label,
                            retry_kind,
                        )
                        if backoff_s > 0 and stop_event.wait(backoff_s):
                            cancelled_at_attempt = True
                            turn_result = BackendTurnResult(
                                code=None,
                                status="cancelled",
                                error="cancelled",
                                elapsed_s=0.0,
                            )
                            break

                    if self.async_observer is not None:
                        self.async_observer.end_planning(turn)
                    self._evict_planner_turn(episode_id=episode_id, turn=turn)
                    if budget_exceeded is not None:
                        break
                    meta_after = (
                        turn_result.metadata
                        if isinstance(turn_result.metadata, Mapping)
                        else {}
                    )
                    if (
                        turn_result.status == "error"
                        and meta_after.get("context_length_exceeded") is True
                        and not stop_event.is_set()
                        and context_overflow_retries < 2
                    ):
                        context_overflow_retries += 1
                        server_max = meta_after.get("server_max_context_tokens")
                        if isinstance(server_max, int) and server_max > 0:
                            discovered_max_context = (
                                server_max
                                if discovered_max_context is None
                                else min(
                                    discovered_max_context,
                                    int(server_max * 0.8),
                                )
                            )
                        else:
                            discovered_max_context = max(
                                2048, int(conservative_est_tokens * 0.7)
                            )
                        logger.warning(
                            "Stateless turn %d hit server context limit (%s); compacting history and retrying",
                            turn,
                            discovered_max_context,
                        )
                        continue
                    if (
                        turn_result.status == "cancelled"
                        and meta_after.get("observer_interrupted") is True
                        and not stop_event.is_set()
                        and observer_replan_idx < 2
                    ):
                        observer_replan_idx += 1
                        logger.info(
                            "Stateless turn %d interrupted during planning by async observer; replanning",
                            turn,
                        )
                        toolkit.refresh_observation_for_replan()
                        continue
                    break

                if abort_episode_early:
                    break

                if budget_exceeded is not None:
                    stop_reason = "token_window_exceeded"
                    stop_detail = str(budget_exceeded)
                    self._write_turn_artifact(
                        turn=turn,
                        payload={
                            "planner_turn": turn,
                            "request_text": user_text,
                            "images": [
                                {"label": img.label, **img.meta} for img in turn_images
                            ],
                            "estimated_input_tokens": budget_exceeded.estimated_tokens,
                            "max_input_tokens": budget_exceeded.limit,
                            "code": None,
                            "usage": {},
                            "transient_retries": turn_retries_used,
                            "capacity_fast_retries": turn_capacity_retries_used,
                            "timeout_or_other_retries": turn_other_retries_used,
                            "turn_attempts": turn_attempts,
                            "stop_reason": stop_reason,
                            "stop_detail": stop_detail,
                            "error": None,
                            "elapsed_s": round(time.monotonic() - turn_started, 4),
                        },
                    )
                    break

                turns_used += 1
                total_input_tokens += turn_input_tokens
                total_cached_input_tokens += turn_cached_input_tokens
                total_output_tokens += turn_output_tokens
                total_reasoning_output_tokens += turn_reasoning_output_tokens
                total_requests += turn_requests

                result_meta = (
                    turn_result.metadata
                    if isinstance(turn_result.metadata, Mapping)
                    else {}
                )
                usage_observed = bool(
                    result_meta.get("usage_observed")
                    or turn_requests > 0
                    or turn_input_tokens > 0
                    or turn_output_tokens > 0
                )
                turn_usage: dict[str, Any] = {
                    "input_tokens": turn_input_tokens,
                    "cached_input_tokens": turn_cached_input_tokens,
                    "output_tokens": turn_output_tokens,
                    "reasoning_output_tokens": turn_reasoning_output_tokens,
                    "requests": turn_requests,
                    "estimated_input_tokens": estimated_tokens,
                    "usage_observed": usage_observed,
                }
                if result_meta.get("usage_detail"):
                    turn_usage["detail"] = result_meta["usage_detail"]
                turn_image_records = _turn_image_records(turn_images, turn_result)
                observability_fields = _turn_observability_fields(turn_result)
                self.dashboard_events.emit(
                    UsageEvent(
                        inp=total_input_tokens,
                        out=total_output_tokens,
                        tool_calls=total_tool_calls,
                    )
                )

                pre_cancel_err = not cancelled_at_attempt and (
                    turn_result.status == "error"
                    or (
                        turn_result.code is None
                        and turn_result.error is not None
                        and result_meta.get("no_code_reason") != "response_truncated"
                    )
                )
                if turn_result.status == "cancelled" or (
                    stop_event.is_set() and not pre_cancel_err
                ):
                    stop_reason = "cancelled"
                    if turn_result.error and turn_result.error != "cancelled":
                        stop_detail = turn_result.error
                    self._write_turn_artifact(
                        turn=turn,
                        payload={
                            "planner_turn": turn,
                            "request_text": user_text,
                            "images": turn_image_records,
                            "code": None,
                            "usage": turn_usage,
                            **observability_fields,
                            "submission_attempts": list(
                                turn_result.submission_attempts
                            ),
                            "transient_retries": turn_retries_used,
                            "capacity_fast_retries": turn_capacity_retries_used,
                            "timeout_or_other_retries": turn_other_retries_used,
                            "turn_attempts": turn_attempts,
                            "stop_reason": stop_reason,
                            "stop_detail": stop_detail,
                            "error": turn_result.error,
                            "elapsed_s": round(time.monotonic() - turn_started, 4),
                        },
                    )
                    break

                if wall_exhausted_detail is not None:
                    if retry_blocked_by_wall:
                        stop_reason = "retry_wall_budget_exhausted"
                        stop_detail = wall_exhausted_detail
                        error = turn_result.error or "backend submission failed"
                        error_preceded_cancel = not cancelled_at_attempt
                    else:
                        stop_reason = "wall_budget_exhausted"
                        stop_detail = wall_exhausted_detail
                        error = (
                            turn_result.error
                            if turn_result.status == "error" and turn_attempts
                            else None
                        )
                    self._write_turn_artifact(
                        turn=turn,
                        payload={
                            "planner_turn": turn,
                            "request_text": user_text,
                            "images": turn_image_records,
                            "code": None,
                            "usage": turn_usage,
                            **observability_fields,
                            "submission_attempts": list(
                                turn_result.submission_attempts
                            ),
                            "transient_retries": turn_retries_used,
                            "capacity_fast_retries": turn_capacity_retries_used,
                            "timeout_or_other_retries": turn_other_retries_used,
                            "turn_attempts": turn_attempts,
                            "stop_reason": stop_reason,
                            "stop_detail": stop_detail,
                            "error": error,
                            "elapsed_s": round(time.monotonic() - turn_started, 4),
                        },
                    )
                    break

                if turn_result.status == "error":
                    stop_reason = "host_error"
                    if exhausted_detail is not None:
                        stop_detail = exhausted_detail
                    error = turn_result.error or "backend submission failed"
                    error_preceded_cancel = not cancelled_at_attempt
                    self._write_turn_artifact(
                        turn=turn,
                        payload={
                            "planner_turn": turn,
                            "request_text": user_text,
                            "images": turn_image_records,
                            "code": None,
                            "usage": turn_usage,
                            **observability_fields,
                            "submission_attempts": list(
                                turn_result.submission_attempts
                            ),
                            "transient_retries": turn_retries_used,
                            "capacity_fast_retries": turn_capacity_retries_used,
                            "timeout_or_other_retries": turn_other_retries_used,
                            "turn_attempts": turn_attempts,
                            "stop_reason": stop_reason,
                            "stop_detail": stop_detail,
                            "error": error,
                            "elapsed_s": round(time.monotonic() - turn_started, 4),
                        },
                    )
                    break

                if turn_result.code is None:
                    no_code_reason = result_meta.get("no_code_reason")
                    if no_code_reason == "response_truncated":
                        stop_reason = "response_truncated"
                        stop_detail = turn_result.error
                        error = turn_result.error
                    else:
                        stop_reason = "model_returned_without_code"
                        stop_detail = turn_result.error
                        if turn_result.error is not None:
                            error = turn_result.error
                            error_preceded_cancel = not cancelled_at_attempt
                    self._write_turn_artifact(
                        turn=turn,
                        payload={
                            "planner_turn": turn,
                            "request_text": user_text,
                            "images": turn_image_records,
                            "code": None,
                            "usage": turn_usage,
                            **observability_fields,
                            "submission_attempts": list(
                                turn_result.submission_attempts
                            ),
                            "transient_retries": turn_retries_used,
                            "capacity_fast_retries": turn_capacity_retries_used,
                            "timeout_or_other_retries": turn_other_retries_used,
                            "turn_attempts": turn_attempts,
                            "assistant_text": turn_result.assistant_text,
                            "stop_reason": stop_reason,
                            "stop_detail": stop_detail,
                            "error": turn_result.error,
                            "elapsed_s": round(time.monotonic() - turn_started, 4),
                        },
                    )
                    break

                code = turn_result.code
                self.dashboard_events.emit(
                    TranscriptEvent(
                        {"type": "tool_call", "tool": "python", "args": {"code": code}}
                    )
                )

                delivered_observer_alerts = list(active_observer_alerts)
                active_observer_alerts.clear()
                used_duplex_inline = (
                    duplex_exec is not None and duplex_exec.statements_executed > 0
                )
                if used_duplex_inline:
                    exec_result = duplex_exec.exec_result
                    exec_elapsed = duplex_exec.exec_elapsed_s
                    cancelled_at_cell_return = stop_event.is_set()
                    if duplex_exec.execution_uncertain:
                        execution_certain = False
                else:
                    predicted_cell = toolkit.current_cell + 1
                    if self.async_observer is not None:
                        ref_images = (
                            _select_observer_reference_images(turn_images)
                            if (
                                not self.no_images
                                and self.async_observer.config.include_images
                            )
                            else []
                        )
                        self.async_observer.begin_cell(
                            predicted_cell,
                            code,
                            reference_images=ref_images,
                        )
                    exec_started = time.monotonic()
                    try:
                        exec_result = toolkit.execute_tool("python", {"code": code})
                        cancelled_at_cell_return = stop_event.is_set()
                    finally:
                        if self.async_observer is not None:
                            self.async_observer.end_cell(predicted_cell)
                    exec_elapsed = time.monotonic() - exec_started
                    if bool(getattr(exec_result, "execution_uncertain", False)):
                        execution_certain = False

                if (
                    isinstance(exec_result.data, Mapping)
                    and exec_result.data.get("code") == "tool_cancelled"
                ):
                    stop_reason = "cancelled"
                    process_interrupted = True
                    self._write_turn_artifact(
                        turn=turn,
                        payload={
                            "planner_turn": turn,
                            "request_text": user_text,
                            "images": turn_image_records,
                            "code": code,
                            "accepted_cell": turn_result.accepted_cell,
                            "tool_call_id": turn_result.tool_call_id,
                            "usage": turn_usage,
                            **observability_fields,
                            "submission_elapsed_s": round(turn_result.elapsed_s, 4),
                            "submission_attempts": list(
                                turn_result.submission_attempts
                            ),
                            "transient_retries": turn_retries_used,
                            "capacity_fast_retries": turn_capacity_retries_used,
                            "timeout_or_other_retries": turn_other_retries_used,
                            "turn_attempts": turn_attempts,
                            "execution": None,
                            "stop_reason": stop_reason,
                            "error": exec_result.data.get("error"),
                            "elapsed_s": round(time.monotonic() - turn_started, 4),
                        },
                    )
                    break

                if used_duplex_inline:
                    cell_meta = duplex_exec.cell_meta
                    cell_calls = duplex_exec.cell_calls
                    verdict = duplex_exec.verdict
                else:
                    cell_meta = toolkit.last_cell_result or dict(exec_result.data)
                    cell_calls = toolkit.last_cell_calls
                    verdict = toolkit.finish_result
                if (
                    verdict is None
                    and exec_result.data.get("_finish") is True
                    and not exec_result.is_error
                ):
                    verdict = dict(exec_result.data)
                worker_cancelled = _is_worker_cancelled(cell_meta)
                if verdict and verdict.get("stop_reason") == "execution_state_unknown":
                    execution_certain = False
                    error_preceded_cancel = not (
                        cancelled_at_cell_return or worker_cancelled
                    )
                host_cancelled = stop_event.is_set() and not error_preceded_cancel
                if host_cancelled or worker_cancelled:
                    verdict = None

                cells_executed += 1
                total_tool_calls += len(cell_calls)
                cell_id = (
                    f"cell_{cells_executed:06d}"
                    if used_duplex_inline
                    else (
                        (turn_result.accepted_cell or {}).get("cell_id")
                        or f"cell_{cell_meta.get('cell', cells_executed):06d}"
                    )
                )
                cell_stop = (
                    "cancelled"
                    if host_cancelled
                    else _classify_cell_stop_reason(cell_meta, verdict)
                )

                current_cell_num = (
                    cells_executed
                    if used_duplex_inline
                    else int(cell_meta.get("cell", cells_executed))
                )
                last_executed_cell = current_cell_num
                observer_was_interrupted = bool(
                    cell_meta.get("observer_interrupted", False)
                )
                cell_observer_alerts: list[dict[str, Any]] = []
                if self.async_observer is not None:
                    cell_observer_alerts = [
                        item.to_planner_alert()
                        for item in self.async_observer.consume_pending_anomalies()
                    ]
                    if cell_observer_alerts:
                        active_observer_alerts.extend(cell_observer_alerts)
                recorded_calls: Any = cell_calls
                recorded_exc = cell_meta.get("exception")
                if cell_observer_alerts:
                    recorded_calls = _enrich_cell_calls_with_observer_alert(
                        cell_calls,
                        cell_observer_alerts[-1],
                        interrupted=observer_was_interrupted,
                    )
                    if observer_was_interrupted and isinstance(recorded_exc, Mapping):
                        recorded_exc = {
                            **dict(recorded_exc),
                            "message": _format_observer_interrupt_directive(
                                cell_observer_alerts[-1]
                            ),
                        }
                cell_record = {
                    "cell_id": cell_id,
                    "cell": current_cell_num,
                    "planner_turn": turn,
                    "code": code,
                    "exception": recorded_exc,
                    "interrupted": bool(cell_meta.get("interrupted", False)),
                    "timed_out": bool(cell_meta.get("timed_out", False)),
                    "observer_interrupted": observer_was_interrupted,
                    "namespace_reset": bool(cell_meta.get("namespace_reset", False)),
                    "stop_reason": cell_stop,
                    "primitive_call_count": len(cell_calls),
                    "elapsed_s": round(
                        float(cell_meta.get("elapsed_s", exec_elapsed)), 4
                    ),
                    "calls": recorded_calls,
                }
                if cell_observer_alerts:
                    cell_record["observer_alerts"] = cell_observer_alerts
                cell_records.append(cell_record)

                cell_summary_for_ui = {
                    "cell_id": cell_id,
                    "stop_reason": cell_stop,
                    "primitive_call_count": len(cell_calls),
                    "exception": cell_meta.get("exception"),
                    "finished": verdict is not None,
                }
                self.dashboard_events.emit(
                    TranscriptEvent(
                        {
                            "type": "tool_result",
                            "tool": "python",
                            "result": cell_summary_for_ui,
                        }
                    )
                )
                self.dashboard_events.emit(
                    UsageEvent(
                        inp=total_input_tokens,
                        out=total_output_tokens,
                        tool_calls=total_tool_calls,
                    )
                )

                transcript_messages.append(
                    {
                        "role": "assistant",
                        "turn": turn,
                        "tool": "python",
                        "tool_call_id": turn_result.tool_call_id,
                        "code": code,
                        "cell_result": cell_summary_for_ui,
                    }
                )

                self._write_turn_artifact(
                    turn=turn,
                    payload={
                        "planner_turn": turn,
                        "request_text": user_text,
                        "images": turn_image_records,
                        "code": code,
                        "accepted_cell": turn_result.accepted_cell,
                        "tool_call_id": turn_result.tool_call_id,
                        "usage": turn_usage,
                        **observability_fields,
                        "submission_elapsed_s": round(turn_result.elapsed_s, 4),
                        "submission_attempts": list(turn_result.submission_attempts),
                        "transient_retries": turn_retries_used,
                        "capacity_fast_retries": turn_capacity_retries_used,
                        "timeout_or_other_retries": turn_other_retries_used,
                        "turn_attempts": turn_attempts,
                        "execution": {
                            "cell_id": cell_id,
                            "stop_reason": cell_stop,
                            "primitive_call_count": len(cell_calls),
                            "exception": cell_meta.get("exception"),
                            "interrupted": cell_record["interrupted"],
                            "timed_out": cell_record["timed_out"],
                            "observer_interrupted": cell_record["observer_interrupted"],
                            "namespace_reset": cell_record["namespace_reset"],
                            "elapsed_s": cell_record["elapsed_s"],
                            **(
                                {"observer_alerts_delivered": delivered_observer_alerts}
                                if delivered_observer_alerts
                                else {}
                            ),
                            **(
                                {"observer_alerts_raised": cell_observer_alerts}
                                if cell_observer_alerts
                                else {}
                            ),
                        },
                        **(
                            {
                                "duplex": {
                                    "statements_executed": duplex_exec.statements_executed,
                                    "coalesced_statements": duplex_exec.coalesced_statements,
                                    "stream_aborted": duplex_exec.stream_aborted,
                                    "prefetch_hints": duplex_exec.prefetch_hints,
                                    "overlap_saved_ms": round(
                                        (
                                            duplex_exec.overlap_span.overlap_saved_s
                                            * 1000.0
                                        ),
                                        2,
                                    )
                                    if hasattr(
                                        duplex_exec.overlap_span, "overlap_saved_s"
                                    )
                                    else None,
                                }
                            }
                            if used_duplex_inline
                            else {}
                        ),
                        "elapsed_s": round(time.monotonic() - turn_started, 4),
                    },
                )

                if worker_cancelled or host_cancelled:
                    stop_reason = "cancelled"
                    break
                if verdict is not None:
                    finish_result = verdict
                    stop_reason = str(verdict.get("stop_reason") or "finish")
                    break
                if cells_executed >= effective_max_cells:
                    stop_reason = "cell_budget"
                    break
            else:
                if stop_reason is None:
                    stop_reason = "cell_budget"
        except KeyboardInterrupt:
            stop_reason = "cancelled"
            process_interrupted = True
            raise
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            if stop_event.is_set() and not error_preceded_cancel:
                logger.info("Stateless code loop interrupted after cancel: %s", error)
            else:
                error_preceded_cancel = True
                stop_reason = "host_error"
                logger.exception("Stateless code loop failed")
        finally:
            watcher_done.set()
            if watcher_thread is not None:
                watcher_thread.join(timeout=1.0)
            duplex_summary: dict[str, Any] | None = None
            if duplex_executor is not None:
                try:
                    duplex_executor.close()
                except Exception:
                    cleanup_complete = False
                    logger.exception("Failed to close duplex turn executor")
                write_timings_jsonl(
                    self.output_dir / "duplex_timings.jsonl", duplex_timings
                )
                duplex_summary = {
                    "statements_executed": duplex_stmts,
                    "coalesced_statements": duplex_coalesced,
                    "stream_aborts": duplex_aborts,
                    "prefetch_hints": duplex_prefetch,
                    "clocks": summarize_clocks(duplex_timings),
                    "overlap": summarize_turn_overlap(duplex_spans),
                }
                (self.output_dir / "duplex_report.json").write_text(
                    json.dumps(duplex_summary, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
            try:
                toolkit.set_act_completed_hook(None)
                toolkit.set_act_step_hooks()
            except Exception:
                logger.exception("Failed to clear async observer hook")
            observer_stats: dict[str, Any] | None = None
            if self.async_observer is not None:
                try:
                    self.async_observer.close()
                    observer_stats = self.async_observer.stats()
                except Exception:
                    cleanup_complete = False
                    logger.exception("Failed to close async environment observer")
            try:
                self.backend.close()
            except Exception:
                cleanup_complete = False
                logger.exception("Failed to close stateless backend")
            if self.inference_context is not None and getattr(
                self.inference_context, "supports_session_control", False
            ):
                try:
                    self.inference_context.evict_planner(
                        episode_id=episode_id,
                        session_id=episode_id,
                        mode="episode",
                        keep_latest=0,
                    )
                except Exception:
                    logger.debug("Episode session eviction failed", exc_info=True)

            if stop_event.is_set() and not error_preceded_cancel:
                if error is not None:
                    stop_detail = f"{stop_detail}; {error}" if stop_detail else error
                    error = None
                stop_reason = "cancelled"
            if stop_reason == "cancelled":
                finish_result, process_interrupted = None, True
            stop_info = _build_stateless_stop_info(
                stop_reason=stop_reason,
                finish_result=finish_result,
                error=error,
                execution_certain=execution_certain,
                cleanup_complete=cleanup_complete,
                process_interrupted=process_interrupted,
            )

            elapsed_total = round(time.monotonic() - started, 4)
            report = {
                "stop_reason": stop_reason,
                "stop_info": stop_info,
                "stop_detail": stop_detail,
                "cells": cells_executed,
                "turns": turns_used,
                "calls": total_tool_calls,
                "tokens": {
                    "input": total_input_tokens,
                    "cached_input": total_cached_input_tokens,
                    "output": total_output_tokens,
                    "reasoning_output": total_reasoning_output_tokens,
                },
                "requests": total_requests,
                "transient_retries": total_transient_retries,
                "capacity_fast_retries": total_capacity_fast_retries,
                "timeout_or_other_retries": total_timeout_or_other_retries,
                "wall_timeout_s": self.wall_timeout_s,
                "elapsed_s": elapsed_total,
                "finish_result": finish_result,
                "error": error,
                "backend": self.backend.transport_name,
                "model": self.backend.model_name,
                **(
                    {"full_feedback_layout": self.full_feedback_layout}
                    if self.full_feedback_layout is not None
                    else {}
                ),
                **(
                    {"async_observer": observer_stats}
                    if observer_stats is not None
                    else {}
                ),
                **(
                    {"duplex": duplex_summary}
                    if duplex_summary is not None
                    else {}
                ),
            }
            (self.output_dir / "report.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n",
                encoding="utf-8",
            )

        stats = {
            "total_input_tokens": total_input_tokens,
            "total_cached_input_tokens": total_cached_input_tokens,
            "total_output_tokens": total_output_tokens,
            "total_reasoning_output_tokens": total_reasoning_output_tokens,
            "turns_used": turns_used,
            "cells_executed": cells_executed,
            "tool_calls": total_tool_calls,
            "requests": total_requests,
            "transient_retries": total_transient_retries,
            "capacity_fast_retries": total_capacity_fast_retries,
            "timeout_or_other_retries": total_timeout_or_other_retries,
            "stop_reason": stop_reason,
            **(
                {"full_feedback_layout": self.full_feedback_layout}
                if self.full_feedback_layout is not None
                else {}
            ),
            **(
                {"async_observer": observer_stats} if observer_stats is not None else {}
            ),
            **(
                {"duplex": duplex_summary} if duplex_summary is not None else {}
            ),
        }
        if stop_reason == "cancelled" and stop_detail:
            stats["stop_detail"] = stop_detail
        return PlannerResult(
            finish_result=finish_result,
            messages=transcript_messages,
            stats=stats,
            error=error,
            stop_reason=stop_reason,
            stop_info=stop_info,
        )

    def _write_turn_artifact(self, *, turn: int, payload: dict[str, Any]) -> None:
        if (
            self.full_feedback_layout is not None
            and "full_feedback_layout" not in payload
        ):
            payload = {**payload, "full_feedback_layout": self.full_feedback_layout}
        path = self.output_dir / f"turn_{turn:04d}.json"
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
            encoding="utf-8",
        )

    def _start_interrupt_watcher(
        self,
        *,
        stop_event: threading.Event,
        watcher_done: threading.Event,
        toolkit: CodePolicyTools,
        input_queue: queue.Queue[str | None] | None,
        dashboard_interaction: DashboardInteractionPort | None,
    ) -> threading.Thread | None:
        if input_queue is None and dashboard_interaction is None:
            return None

        def _watch() -> None:
            while not watcher_done.wait(0.1):
                if input_queue is not None:
                    try:
                        item = input_queue.get_nowait()
                    except queue.Empty:
                        item = "keep_going"
                    if item is None:
                        stop_event.set()
                        self.backend.cancel()
                        toolkit.cancel_active_and_wait()
                        return
                if dashboard_interaction is not None:
                    if getattr(
                        dashboard_interaction, "task_replacement_requested", False
                    ) or getattr(
                        dashboard_interaction, "task_finalization_cancelled", False
                    ):
                        stop_event.set()
                        self.backend.cancel()
                        toolkit.cancel_active_and_wait()
                        return

        thread = threading.Thread(
            target=_watch, name="stateless-interrupt-watcher", daemon=True
        )
        thread.start()
        return thread
