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

"""Asynchronous post-ACT environment observer powered by a separate VLM."""

from __future__ import annotations

import concurrent.futures
import json
import math
import socket
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlparse
from uuid import uuid4

from rpent.stateless.contracts import TurnImage
from rpent.stateless.observer_prompts import (
    _MID_ACT_OBSERVER_SYSTEM_PROMPT,
    _OBSERVER_SYSTEM_PROMPT,
    DEFAULT_MID_ACT_SKIP_TOOLS,
    DEFAULT_OBSERVER_ACTS,
    _analyze_cell_localization,
    _classify_commanded_gripper,
    _compact_act_payload,
    _compact_value,
    _compute_image_thumbnails,
    _compute_images_diff,
    _encode_observer_image,
    _encode_rgb_array,
    _extract_finger_gap_m,
    _extract_target_query_from_args,
    _format_observer_image_label,
    _is_descent_move_delta,
    _is_open_descent_approach,
    _is_open_retreat,
    _is_wrist_image,
    _parse_verdict_json,
    _receipt_reports_failure,
    _select_primary_image,
    _with_approach_anchor,
    build_act_user_message,
    build_mid_act_user_message,
    encode_observer_image_parts,
    select_observer_reference_images,
)
from rpent.utils.logging import get_logger

if TYPE_CHECKING:
    from rpent.inference.config import RoleEndpointConfig
    from rpent.inference.discovery import InferenceContext

logger = get_logger("async_observer")

__all__ = [
    "DEFAULT_MID_ACT_SKIP_TOOLS",
    "DEFAULT_OBSERVER_ACTS",
    "ActObservationEvent",
    "AsyncEnvironmentObserver",
    "AsyncObserverConfig",
    "MidActStepSnapshot",
    "ObserverVerdict",
    "_MID_ACT_OBSERVER_SYSTEM_PROMPT",
    "_OBSERVER_SYSTEM_PROMPT",
    "_analyze_cell_localization",
    "_classify_commanded_gripper",
    "_compact_act_payload",
    "_compact_value",
    "_compute_image_thumbnails",
    "_compute_images_diff",
    "_encode_observer_image",
    "_encode_rgb_array",
    "_extract_finger_gap_m",
    "_extract_target_query_from_args",
    "_format_observer_image_label",
    "_is_descent_move_delta",
    "_is_open_descent_approach",
    "_is_open_retreat",
    "_is_wrist_image",
    "_parse_verdict_json",
    "_receipt_reports_failure",
    "_select_primary_image",
    "_with_approach_anchor",
    "select_observer_reference_images",
]


def _strip_model_prefix(model: str) -> str:
    """Strip pydantic-ai provider prefixes (e.g. ``openai-chat:``) for raw OpenAI SDK calls."""
    for prefix in ("openai-chat:", "openai-responses:", "openai:"):
        if model.startswith(prefix):
            return model[len(prefix) :]
    return model


def _is_loopback_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in {"127.0.0.1", "localhost", "::1"}


@dataclass(frozen=True)
class AsyncObserverConfig:
    """Configuration for the asynchronous post-ACT environment observer."""

    base_url: str
    model: str
    api_key: str = "EMPTY"
    trigger_acts: tuple[str, ...] = DEFAULT_OBSERVER_ACTS
    max_concurrency: int = 8
    timeout_s: float = 30.0
    max_tokens: int = 96
    temperature: float = 0.0
    include_images: bool = True
    enable_thinking: bool = False
    image_max_side: int = 336
    image_format: Literal["jpeg", "png"] = "jpeg"
    jpeg_quality: int = 80
    interrupt_planner_on_post_act: bool = True
    planning_poll_interval_s: float = 0.5
    planning_diff_threshold: float = 4.0
    enable_mid_act_observer: bool = True
    mid_act_min_interval_s: float = 0.25
    mid_act_pixel_diff_threshold: float = 0.0
    mid_act_min_steps: int = 4
    mid_act_skip_tools: tuple[str, ...] = DEFAULT_MID_ACT_SKIP_TOOLS
    mid_act_confirm_count: int = 2
    mid_act_poll_interval_s: float = 0.0

    def __post_init__(self) -> None:
        if not self.base_url.strip():
            raise ValueError("observer base_url must be non-empty")
        if not self.model.strip():
            raise ValueError("observer model must be non-empty")
        if not self.trigger_acts:
            raise ValueError("observer trigger_acts must be non-empty")
        if type(self.max_concurrency) is not int or self.max_concurrency < 1:
            raise ValueError("observer max_concurrency must be a positive integer")
        if not math.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise ValueError("observer timeout_s must be finite and positive")
        if type(self.max_tokens) is not int or self.max_tokens < 1:
            raise ValueError("observer max_tokens must be a positive integer")
        if type(self.image_max_side) is not int or self.image_max_side < 0:
            raise ValueError("observer image_max_side must be a non-negative integer")
        if self.image_format not in {"jpeg", "png"}:
            raise ValueError("observer image_format must be 'jpeg' or 'png'")
        if type(self.jpeg_quality) is not int or not 1 <= self.jpeg_quality <= 100:
            raise ValueError("observer jpeg_quality must be between 1 and 100")
        if (
            not math.isfinite(self.planning_poll_interval_s)
            or self.planning_poll_interval_s < 0
        ):
            raise ValueError(
                "observer planning_poll_interval_s must be finite and >= 0"
            )
        if (
            not math.isfinite(self.planning_diff_threshold)
            or self.planning_diff_threshold < 0
        ):
            raise ValueError("observer planning_diff_threshold must be finite and >= 0")
        if (
            not math.isfinite(self.mid_act_min_interval_s)
            or self.mid_act_min_interval_s < 0
        ):
            raise ValueError("observer mid_act_min_interval_s must be finite and >= 0")
        if (
            not math.isfinite(self.mid_act_pixel_diff_threshold)
            or self.mid_act_pixel_diff_threshold < 0
        ):
            raise ValueError(
                "observer mid_act_pixel_diff_threshold must be finite and >= 0"
            )
        if type(self.mid_act_min_steps) is not int or self.mid_act_min_steps < 1:
            raise ValueError("observer mid_act_min_steps must be a positive integer")
        if (
            type(self.mid_act_confirm_count) is not int
            or self.mid_act_confirm_count < 1
        ):
            raise ValueError(
                "observer mid_act_confirm_count must be a positive integer"
            )
        if (
            not math.isfinite(self.mid_act_poll_interval_s)
            or self.mid_act_poll_interval_s < 0
        ):
            raise ValueError("observer mid_act_poll_interval_s must be finite and >= 0")

    @classmethod
    def for_camera_stream(
        cls,
        *,
        base_url: str,
        model: str,
        stream_interval_s: float = 1.5,
        **overrides: Any,
    ) -> "AsyncObserverConfig":
        """Build an observer config tuned for a real-robot timed camera stream."""
        if not math.isfinite(stream_interval_s) or stream_interval_s <= 0:
            raise ValueError("stream_interval_s must be finite and positive")
        defaults: dict[str, Any] = {
            "mid_act_poll_interval_s": float(stream_interval_s),
            "planning_poll_interval_s": float(stream_interval_s),
            "mid_act_min_steps": 1,
            "mid_act_confirm_count": 1 if stream_interval_s >= 1.0 else 2,
        }
        defaults.update(overrides)
        return cls(base_url=base_url, model=model, **defaults)

    @classmethod
    def from_endpoint(
        cls,
        endpoint: RoleEndpointConfig,
        **overrides: Any,
    ) -> "AsyncObserverConfig":
        """Build an observer config from a resolved :class:`RoleEndpointConfig`."""
        base_url = overrides.pop("base_url", None) or endpoint.url
        model = overrides.pop("model", None) or endpoint.model_id
        if not base_url or not str(base_url).strip():
            raise ValueError("observer endpoint must define a non-empty url")
        if not model or not str(model).strip():
            raise ValueError("observer endpoint must define a non-empty model_id")
        api_key = overrides.pop("api_key", None) or endpoint.api_key or "EMPTY"
        if endpoint.timeout_s is not None and "timeout_s" not in overrides:
            overrides["timeout_s"] = endpoint.timeout_s
        return cls(
            base_url=str(base_url),
            model=str(model),
            api_key=str(api_key),
            **overrides,
        )

    @classmethod
    def from_inference_context(
        cls,
        context: InferenceContext,
        **overrides: Any,
    ) -> "AsyncObserverConfig":
        """Build an observer config from ``context.observer``."""
        endpoint = context.observer
        if endpoint is None:
            raise ValueError("InferenceContext does not define an 'observer' endpoint")
        return cls.from_endpoint(endpoint, **overrides)


@dataclass(frozen=True)
class ActObservationEvent:
    """Snapshot of a completed robot ACT sent to the asynchronous observer."""

    request_id: str
    cell_index: int
    act_index: int
    tool_name: str
    arguments: dict[str, Any]
    receipt: dict[str, Any]
    task_description: str
    cell_code: str
    images: list[TurnImage] = field(default_factory=list)
    reference_images: list[TurnImage] = field(default_factory=list)
    mode: Literal["post_act", "mid_act", "planning"] = "post_act"
    target_query: str | None = None
    submitted_at: float = field(default_factory=time.monotonic)


@dataclass(frozen=True)
class MidActStepSnapshot:
    """Latest raw control-step snapshot buffered for single-flight mid-ACT checks."""

    cell_index: int
    act_index: int
    tool_name: str
    arguments: dict[str, Any]
    step_index: int
    control_steps: int | None
    eef_pos: list[float] | None
    gripper_qpos: list[float] | None
    target_pos: list[float] | None
    raw_frames: tuple[tuple[str, Any], ...]
    before_images: tuple[TurnImage, ...]
    task_description: str
    cell_code: str
    target_query: str | None = None
    captured_at: float = field(default_factory=time.monotonic)


@dataclass
class ObserverVerdict:
    """Outcome of one asynchronous ACT observation request."""

    request_id: str
    cell_index: int
    act_index: int
    tool_name: str
    observation_id: str | None
    status: Literal["ok", "anomaly", "error", "stale"]
    anomaly: bool
    severity: Literal["none", "warning", "critical"]
    summary: str
    recommended_action: str
    raw_response: str
    latency_s: float
    triggered_interrupt: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize verdict into a JSON-friendly dictionary."""
        return asdict(self)

    def to_planner_alert(self) -> dict[str, Any]:
        """Return concise alert metadata for Coder LLM replanning."""
        return {
            "request_id": self.request_id,
            "cell_index": self.cell_index,
            "act_index": self.act_index,
            "tool_name": self.tool_name,
            "observation_id": self.observation_id,
            "severity": self.severity,
            "summary": self.summary,
            "recommended_action": self.recommended_action,
        }


class AsyncEnvironmentObserver:
    """Dispatches non-blocking VLM observation checks after each selected ACT.

    When an observation detects an environment anomaly in the latest cell, it
    interrupts either the currently executing Python cell or the in-flight
    planner generation turn, and queues the alert for the next Coder turn.
    """

    def __init__(
        self,
        config: AsyncObserverConfig | None = None,
        *,
        inference_context: InferenceContext | None = None,
        output_dir: str | Path | None = None,
        infer_fn: Callable[[ActObservationEvent], str] | None = None,
    ) -> None:
        if config is None:
            if inference_context is None:
                raise ValueError(
                    "AsyncEnvironmentObserver requires config or inference_context"
                )
            config = AsyncObserverConfig.from_inference_context(inference_context)
        self.config = config
        self._inference_context = inference_context
        self._session_id: str | None = None
        self._obs_seq = 0
        self._trigger_acts = frozenset(config.trigger_acts)
        self._mid_act_skip_tools = frozenset(config.mid_act_skip_tools)
        self._model_name = _strip_model_prefix(config.model)
        self._infer_fn = infer_fn
        self._output_dir: Path | None = Path(output_dir) if output_dir else None
        self._lock = threading.Lock()
        self._mid_act_cond = threading.Condition(self._lock)
        self._log_lock = threading.Lock()
        self._closed = False
        self._phase: Literal["idle", "planning", "executing"] = "idle"
        self._active_cell = 0
        self._last_executed_cell = 0
        self._active_cell_code = ""
        self._active_reference_images: list[TurnImage] = []
        self._active_act_key: tuple[int, int] | None = None
        self._active_act_before_images: list[TurnImage] = []
        self._latest_before_act_images: list[TurnImage] = []
        self._ended_acts: set[tuple[int, int]] = set()
        self._mid_act_mailbox: MidActStepSnapshot | None = None
        self._mid_act_in_flight = False
        self._mid_act_in_flight_cell: int | None = None
        self._mid_act_in_flight_act: tuple[int, int] | None = None
        self._mid_act_req_seq = 0
        self._mid_act_thread: threading.Thread | None = None
        self._mid_act_poll_stop_event: threading.Event | None = None
        self._mid_act_poll_threads: set[threading.Thread] = set()
        self._active_act_step_driven = False
        self._mid_act_windows: dict[tuple[int, int], deque[bool]] = {}
        self._approach_anchor_primary: TurnImage | None = None
        self._approach_anchor_query: str | None = None
        self._planning_turn: int | None = None
        self._planning_allow_interrupt = True
        self._planning_stop_event: threading.Event | None = None
        self._planning_thread: threading.Thread | None = None
        self._planning_threads: set[threading.Thread] = set()
        self._planning_reference_images: list[TurnImage] = []
        self._capture_inflight_lock = threading.Lock()
        self._client_lock = threading.Lock()
        self._mid_act_client_lock = threading.Lock()
        self._mid_act_http_client: Any = None
        self._mid_act_client: Any = None
        self._mid_act_abort_seq = 0
        self._clients_closed = False
        self._task_description = ""
        self._anomaly_cells: set[int] = set()
        self._interrupted_cells: set[int] = set()
        self._pending_anomalies: list[ObserverVerdict] = []
        self._cell_interrupt_cb: Callable[[ObserverVerdict], bool] | None = None
        self._planner_interrupt_cb: Callable[[ObserverVerdict], bool] | None = None
        self._capture_live_images_cb: (
            Callable[[], tuple[list[dict[str, Any]], list[bytes]]] | None
        ) = None
        self._futures: set[concurrent.futures.Future[ObserverVerdict]] = set()
        self._cell_futures: dict[
            int, set[concurrent.futures.Future[ObserverVerdict]]
        ] = {}
        self._latencies_s: list[float] = []
        self._stats: dict[str, int] = {
            "submitted": 0,
            "completed": 0,
            "ok": 0,
            "anomalies": 0,
            "errors": 0,
            "stale": 0,
            "cell_interrupts": 0,
            "planner_interrupts": 0,
            "suppressed_planner_interrupts": 0,
            "planning_polls": 0,
            "planning_polls_unchanged": 0,
            "planning_polls_changed": 0,
            "planning_vlm_checks": 0,
            "planning_monitor_interrupts": 0,
            "mid_act_steps_received": 0,
            "mid_act_polls": 0,
            "mid_act_polls_unchanged": 0,
            "mid_act_submitted": 0,
            "mid_act_anomalies": 0,
            "mid_act_unconfirmed_anomalies": 0,
            "mid_act_cell_interrupts": 0,
        }
        self._client: Any = None
        self._http_client: Any = None
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=config.max_concurrency,
            thread_name_prefix="async-observer",
        )

    @classmethod
    def from_inference_context(
        cls,
        context: InferenceContext,
        *,
        output_dir: str | Path | None = None,
        infer_fn: Callable[[ActObservationEvent], str] | None = None,
        **config_overrides: Any,
    ) -> "AsyncEnvironmentObserver":
        """Construct an observer bound to ``context.observer`` with all 3 stages enabled."""
        config = AsyncObserverConfig.from_inference_context(context, **config_overrides)
        return cls(config, output_dir=output_dir, infer_fn=infer_fn)

    def set_output_dir(self, output_dir: str | Path) -> None:
        """Set or update the directory where ``async_observer.jsonl`` is written."""
        with self._log_lock:
            self._output_dir = Path(output_dir)

    def _stop_mid_act_poll_locked(self) -> bool:
        had_poller = self._mid_act_poll_stop_event is not None
        if self._mid_act_poll_stop_event is not None:
            self._mid_act_poll_stop_event.set()
            self._mid_act_poll_stop_event = None
        return had_poller

    def _stop_planning_locked(self) -> bool:
        had_monitor = self._planning_thread is not None
        if self._planning_stop_event is not None:
            self._planning_stop_event.set()
            self._planning_stop_event = None
        self._planning_turn = None
        self._planning_reference_images = []
        self._planning_thread = None
        return had_monitor

    def bind_session(
        self,
        *,
        task_description: str,
        on_cell_interrupt: Callable[[ObserverVerdict], bool] | None,
        on_planner_interrupt: Callable[[ObserverVerdict], bool] | None,
        on_capture_live_images: (
            Callable[[], tuple[list[dict[str, Any]], list[bytes]]] | None
        ) = None,
    ) -> None:
        """Bind episode task context, interrupt callbacks, and live image sampler."""
        with self._lock:
            self._task_description = task_description
            self._cell_interrupt_cb = on_cell_interrupt
            self._planner_interrupt_cb = on_planner_interrupt
            self._capture_live_images_cb = on_capture_live_images

    def begin_planning(
        self,
        turn: int,
        reference_images: Sequence[TurnImage] = (),
        *,
        allow_interrupt: bool = True,
    ) -> None:
        """Mark planning active and start staggered live camera polling if configured."""
        with self._lock:
            self._stop_planning_locked()
            self._phase = "planning"
            self._planning_turn = turn
            self._planning_allow_interrupt = bool(allow_interrupt)
            self._planning_reference_images = (
                list(reference_images)[:2] if self.config.include_images else []
            )
            should_poll = (
                not self._closed
                and self._planning_allow_interrupt
                and self.config.include_images
                and self.config.planning_poll_interval_s > 0
                and self._capture_live_images_cb is not None
                and self._planner_interrupt_cb is not None
                and bool(self._planning_reference_images)
            )
            if should_poll:
                stop_ev = threading.Event()
                self._planning_stop_event = stop_ev
                thread = threading.Thread(
                    target=self._planning_monitor_loop,
                    args=(turn, stop_ev),
                    name=f"obs-plan-{turn}",
                    daemon=True,
                )
                self._planning_thread = thread
                self._planning_threads.add(thread)
                thread.start()

    def end_planning(self, turn: int | None = None) -> None:
        """Stop live planning camera monitoring and drain any in-flight capture."""
        with self._lock:
            if turn is not None and self._planning_turn not in (None, turn):
                return
            stopped_monitor = self._stop_planning_locked()
            if self._phase == "planning":
                self._phase = "idle"
        if stopped_monitor:
            with self._capture_inflight_lock:
                pass

    def begin_cell(
        self,
        cell_index: int,
        code: str,
        reference_images: Sequence[TurnImage] = (),
    ) -> None:
        """Mark that Python ``cell_index`` is currently executing."""
        calls_loc, code_query = _analyze_cell_localization(code)
        selected_refs = (
            select_observer_reference_images(reference_images)
            if self.config.include_images
            else []
        )
        loc_primary = _select_primary_image(selected_refs) if calls_loc else None
        with self._mid_act_cond:
            stopped_monitor = self._stop_planning_locked()
            stopped_poller = self._stop_mid_act_poll_locked()
            self._phase = "executing"
            self._active_cell = cell_index
            self._last_executed_cell = max(self._last_executed_cell, cell_index)
            self._active_cell_code = code
            self._active_reference_images = selected_refs
            self._latest_before_act_images = list(self._active_reference_images)
            if calls_loc:
                if loc_primary is not None:
                    self._approach_anchor_primary = loc_primary
                if code_query is not None:
                    self._approach_anchor_query = code_query
            self._active_act_key = None
            self._active_act_before_images = []
            self._mid_act_mailbox = None
            if self._pending_anomalies:
                self._pending_anomalies = [
                    item
                    for item in self._pending_anomalies
                    if item.cell_index >= cell_index
                ]
            self._mid_act_cond.notify_all()
        if stopped_monitor or stopped_poller:
            with self._capture_inflight_lock:
                pass

    def end_cell(self, cell_index: int) -> None:
        """Mark that Python ``cell_index`` has finished executing."""
        stopped_poller = False
        abort_req_seq: int | None = None
        with self._mid_act_cond:
            if self._phase == "executing" and self._active_cell == cell_index:
                self._phase = "idle"
                self._active_reference_images = []
                self._latest_before_act_images = []
            if (
                self._active_act_key is not None
                and self._active_act_key[0] == cell_index
            ):
                stopped_poller = self._stop_mid_act_poll_locked()
                self._ended_acts.add(self._active_act_key)
                self._active_act_key = None
                self._active_act_before_images = []
                self._active_act_step_driven = False
            if (
                self._mid_act_mailbox is not None
                and self._mid_act_mailbox.cell_index == cell_index
            ):
                self._mid_act_mailbox = None
                self._mid_act_cond.notify_all()
            if self._mid_act_in_flight and self._mid_act_in_flight_cell == cell_index:
                self._mid_act_abort_seq += 1
                abort_req_seq = self._mid_act_req_seq
        if abort_req_seq is not None:
            self._abort_mid_act_http(expected_req_seq=abort_req_seq)
        if stopped_poller:
            with self._capture_inflight_lock:
                pass

    def should_observe_mid_act(
        self, tool_name: str, arguments: Mapping[str, Any] | None = None
    ) -> bool:
        """Return whether ``tool_name`` (and optional args) should trigger mid-ACT monitoring."""
        if not (
            self.config.enable_mid_act_observer
            and tool_name in self._trigger_acts
            and tool_name not in self._mid_act_skip_tools
        ):
            return False
        if arguments is not None and _is_open_retreat(tool_name, arguments):
            return False
        return True

    def _update_anchor_on_act_locked(
        self, tool_name: str, arguments: Mapping[str, Any] | None
    ) -> None:
        args_map = arguments if isinstance(arguments, Mapping) else {}
        if tool_name in {"set_gripper", "release"}:
            self._approach_anchor_primary = None
            self._approach_anchor_query = None
            return
        query = _extract_target_query_from_args(args_map)
        if query is not None:
            self._approach_anchor_query = query

    def _clear_approach_anchor_locked(self) -> None:
        self._approach_anchor_primary = None
        self._approach_anchor_query = None

    def begin_act(
        self,
        *,
        cell_index: int,
        act_index: int,
        tool_name: str,
        arguments: Mapping[str, Any] | None = None,
        before_images: Sequence[TurnImage] = (),
    ) -> None:
        """Activate mid-ACT monitoring context right before a robot primitive runs."""
        with self._mid_act_cond:
            stopped_poller = self._stop_mid_act_poll_locked()
            if not self._closed:
                self._update_anchor_on_act_locked(tool_name, arguments)
            if self._closed or not self.should_observe_mid_act(tool_name, arguments):
                poll_thread = None
                stopped_for_drain = stopped_poller
            else:
                act_key = (cell_index, act_index)
                self._last_executed_cell = max(self._last_executed_cell, cell_index)
                self._ended_acts.discard(act_key)
                self._active_act_key = act_key
                self._active_act_step_driven = False
                window_len = (
                    1
                    if self.config.mid_act_confirm_count == 1
                    else self.config.mid_act_confirm_count + 1
                )
                self._mid_act_windows[act_key] = deque(maxlen=window_len)
                if not self.config.include_images:
                    self._active_act_before_images = []
                elif before_images:
                    self._active_act_before_images = select_observer_reference_images(
                        before_images
                    )
                else:
                    self._active_act_before_images = list(
                        self._latest_before_act_images
                    )
                if (
                    self._mid_act_mailbox is not None
                    and (
                        self._mid_act_mailbox.cell_index,
                        self._mid_act_mailbox.act_index,
                    )
                    != act_key
                ):
                    self._mid_act_mailbox = None
                    self._mid_act_cond.notify_all()
                stopped_for_drain = stopped_poller
                should_poll = (
                    self.config.mid_act_poll_interval_s > 0
                    and self.config.include_images
                    and self._capture_live_images_cb is not None
                )
                if should_poll:
                    stop_ev = threading.Event()
                    self._mid_act_poll_stop_event = stop_ev
                    args_copy = (
                        dict(arguments) if isinstance(arguments, Mapping) else {}
                    )
                    initial_sig = (
                        tuple(img.png_bytes for img in self._active_act_before_images)
                        if self._active_act_before_images
                        else None
                    )
                    poll_thread = threading.Thread(
                        target=self._mid_act_poll_loop,
                        args=(act_key, tool_name, args_copy, initial_sig, stop_ev),
                        name=f"obs-midpoll-{cell_index}-{act_index}",
                        daemon=True,
                    )
                    self._mid_act_poll_threads.add(poll_thread)
                else:
                    poll_thread = None
        if stopped_for_drain:
            with self._capture_inflight_lock:
                pass
        if poll_thread is not None:
            poll_thread.start()

    def end_act(self, *, cell_index: int, act_index: int) -> None:
        """Clear active mid-ACT context and discard un-dispatched step frames."""
        act_key = (cell_index, act_index)
        stopped_poller = False
        abort_req_seq: int | None = None
        with self._mid_act_cond:
            self._ended_acts.add(act_key)
            if self._active_act_key == act_key:
                stopped_poller = self._stop_mid_act_poll_locked()
                self._active_act_key = None
                self._active_act_before_images = []
                self._active_act_step_driven = False
            if not self._mid_act_in_flight:
                self._mid_act_windows.pop(act_key, None)
            elif self._mid_act_in_flight_act == act_key:
                self._mid_act_abort_seq += 1
                abort_req_seq = self._mid_act_req_seq
            if (
                self._mid_act_mailbox is not None
                and self._mid_act_mailbox.cell_index == cell_index
                and self._mid_act_mailbox.act_index == act_index
            ):
                self._mid_act_mailbox = None
                self._mid_act_cond.notify_all()
        if abort_req_seq is not None:
            self._abort_mid_act_http(expected_req_seq=abort_req_seq)
        if stopped_poller:
            with self._capture_inflight_lock:
                pass

    def submit_act_step(
        self,
        *,
        cell_index: int,
        act_index: int,
        tool_name: str,
        arguments: Mapping[str, Any],
        step_index: int,
        frames: Sequence[TurnImage | Mapping[str, Any]] = (),
        eef_pos: Sequence[float] | None = None,
        gripper_qpos: Sequence[float] | None = None,
        target_pos: Sequence[float] | None = None,
        control_steps: int | None = None,
        before_images: Sequence[TurnImage] | None = None,
        _from_poller: bool = False,
    ) -> bool:
        """Buffer the latest mid-ACT step snapshot without blocking the control loop.

        Returns ``True`` when the step was accepted for mid-ACT monitoring, or
        ``False`` when mid-ACT monitoring is disabled, closed, or ignores ``tool_name``.
        """
        if not self.should_observe_mid_act(tool_name, arguments):
            return False

        act_key = (cell_index, act_index)
        with self._mid_act_cond:
            if self._closed or act_key in self._ended_acts:
                return False
            if not _from_poller and self._active_act_key == act_key:
                self._active_act_step_driven = True
            self._last_executed_cell = max(self._last_executed_cell, cell_index)
            self._stats["mid_act_steps_received"] += 1
            if (
                step_index < self.config.mid_act_min_steps
                or cell_index in self._interrupted_cells
            ):
                return True
            raw_frames: list[tuple[str, Any]] = []
            if self.config.include_images:
                for idx, item in enumerate(frames):
                    if isinstance(item, TurnImage):
                        cam = str(
                            item.meta.get("camera") or item.label or f"camera_{idx}"
                        )
                        raw_frames.append((cam, item))
                    elif isinstance(item, Mapping):
                        cam = str(item.get("camera") or f"camera_{idx}")
                        frame_data = item.get("rgb")
                        if frame_data is None:
                            frame_data = item.get("png_bytes")
                        if frame_data is not None:
                            raw_frames.append((cam, frame_data))
            if before_images is not None:
                ref_imgs = (
                    tuple(select_observer_reference_images(before_images))
                    if self.config.include_images
                    else ()
                )
            elif self._active_act_key == act_key and self._active_act_before_images:
                ref_imgs = tuple(self._active_act_before_images)
            else:
                ref_imgs = (
                    tuple(self._active_reference_images)
                    if self.config.include_images
                    else ()
                )
            if (
                self.config.include_images
                and self._approach_anchor_primary is not None
                and _is_descent_move_delta(tool_name, arguments, allow_hold=True)
            ):
                ref_imgs = tuple(
                    _with_approach_anchor(ref_imgs, self._approach_anchor_primary)
                )
            target_query = (
                _extract_target_query_from_args(arguments)
                or self._approach_anchor_query
            )
            self._mid_act_mailbox = MidActStepSnapshot(
                cell_index=cell_index,
                act_index=act_index,
                tool_name=tool_name,
                arguments=dict(arguments),
                step_index=step_index,
                control_steps=control_steps,
                eef_pos=(
                    [round(float(v), 4) for v in eef_pos]
                    if eef_pos is not None
                    else None
                ),
                gripper_qpos=(
                    [round(float(v), 4) for v in gripper_qpos]
                    if gripper_qpos is not None
                    else None
                ),
                target_pos=(
                    [round(float(v), 4) for v in target_pos]
                    if target_pos is not None
                    else None
                ),
                raw_frames=tuple(raw_frames),
                before_images=ref_imgs,
                task_description=self._task_description,
                cell_code=self._active_cell_code,
                target_query=target_query,
            )
            if self._mid_act_thread is None:
                thread = threading.Thread(
                    target=self._mid_act_worker_loop,
                    name="async-observer-mid-act",
                    daemon=True,
                )
                self._mid_act_thread = thread
                thread.start()
            self._mid_act_cond.notify_all()
        return True

    def should_observe(self, tool_name: str) -> bool:
        """Return whether ``tool_name`` should trigger an async observation."""
        return tool_name in self._trigger_acts

    @property
    def has_before_act_reference(self) -> bool:
        """Whether a cached BEFORE-ACT reference image is already available."""
        with self._lock:
            return bool(self._latest_before_act_images or self._active_reference_images)

    def submit_act(
        self,
        *,
        cell_index: int,
        act_index: int,
        tool_name: str,
        arguments: Mapping[str, Any],
        receipt: Mapping[str, Any],
        images: Sequence[TurnImage] = (),
    ) -> concurrent.futures.Future[ObserverVerdict] | None:
        """Submit an asynchronous observation request without blocking the caller."""
        if not self.should_observe(tool_name):
            return None
        next_before_refs = (
            select_observer_reference_images(images)
            if self.config.include_images and images
            else []
        )
        bounded_images = (
            select_observer_reference_images(images, max_images=2)
            if self.config.include_images and len(images) > 2
            else (list(images) if self.config.include_images else [])
        )
        with self._lock:
            if self._closed:
                return None
            self._last_executed_cell = max(self._last_executed_cell, cell_index)
            self._update_anchor_on_act_locked(tool_name, arguments)
            task_description = self._task_description
            cell_code = self._active_cell_code
            ref_images = (
                list(self._active_reference_images)
                if self.config.include_images
                else []
            )
            if (
                self.config.include_images
                and self._approach_anchor_primary is not None
                and _is_descent_move_delta(tool_name, arguments, allow_hold=True)
            ):
                ref_images = _with_approach_anchor(
                    ref_images, self._approach_anchor_primary
                )
            target_query = (
                _extract_target_query_from_args(arguments)
                or self._approach_anchor_query
            )
            if next_before_refs:
                self._latest_before_act_images = next_before_refs
            event = ActObservationEvent(
                request_id=f"obs_{cell_index:04d}_{act_index:04d}_{uuid4().hex[:8]}",
                cell_index=cell_index,
                act_index=act_index,
                tool_name=tool_name,
                arguments=dict(arguments),
                receipt=dict(receipt),
                task_description=task_description,
                cell_code=cell_code,
                images=bounded_images,
                reference_images=ref_images,
                target_query=target_query,
            )
            future = self._executor.submit(self._run_event, event)
            self._stats["submitted"] += 1
            self._futures.add(future)
            self._cell_futures.setdefault(cell_index, set()).add(future)
        future.add_done_callback(
            lambda fut, cid=cell_index: self._discard_future(fut, cid)
        )
        return future

    def _discard_future(
        self,
        future: concurrent.futures.Future[ObserverVerdict],
        cell_index: int | None = None,
    ) -> None:
        with self._lock:
            self._futures.discard(future)
            if cell_index is not None and cell_index in self._cell_futures:
                bucket = self._cell_futures[cell_index]
                bucket.discard(future)
                if not bucket:
                    del self._cell_futures[cell_index]

    def has_cell_anomaly(self, cell_index: int) -> bool:
        """Return whether any non-stale anomaly was recorded for ``cell_index``."""
        with self._lock:
            return cell_index in self._anomaly_cells

    def await_cell_pending(self, cell_index: int, timeout_s: float = 0.6) -> bool:
        """Wait up to ``timeout_s`` for all pending observer checks on ``cell_index``."""
        deadline = time.monotonic() + timeout_s
        while True:
            with self._lock:
                pending = list(self._cell_futures.get(cell_index, ()))
            if not pending:
                break
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                return False
            done, not_done = concurrent.futures.wait(pending, timeout=rem)
            if not_done:
                return False
        with self._mid_act_cond:
            while not self._closed and (
                (
                    self._mid_act_mailbox is not None
                    and self._mid_act_mailbox.cell_index == cell_index
                )
                or (
                    self._mid_act_in_flight
                    and self._mid_act_in_flight_cell == cell_index
                )
            ):
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    return False
                self._mid_act_cond.wait(timeout=rem)
        return True

    def consume_pending_anomalies(self) -> list[ObserverVerdict]:
        """Drain queued anomaly verdicts to surface to the Coder LLM."""
        with self._lock:
            drained = list(self._pending_anomalies)
            self._pending_anomalies.clear()
            return drained

    def wait_pending(self, timeout_s: float | None = None) -> None:
        """Wait for currently submitted post-ACT and mid-ACT observer requests to finish."""
        deadline = None if timeout_s is None else time.monotonic() + timeout_s
        with self._lock:
            pending = list(self._futures)
        if pending:
            rem = None if deadline is None else max(0.0, deadline - time.monotonic())
            concurrent.futures.wait(pending, timeout=rem)
        with self._mid_act_cond:
            while not self._closed and (
                self._mid_act_mailbox is not None or self._mid_act_in_flight
            ):
                rem = None if deadline is None else deadline - time.monotonic()
                if rem is not None and rem <= 0.0:
                    break
                self._mid_act_cond.wait(timeout=rem)

    def stats(self) -> dict[str, Any]:
        """Return aggregate counts, config, and latency metrics for reporting."""
        with self._lock:
            counts = dict(self._stats)
            pending = len(self._pending_anomalies)
            in_flight = len(self._futures) + (1 if self._mid_act_in_flight else 0)
            latencies = list(self._latencies_s)
        mean_lat = round(sum(latencies) / len(latencies), 4) if latencies else 0.0
        max_lat = round(max(latencies), 4) if latencies else 0.0
        return {
            "model": self.config.model,
            "base_url": self.config.base_url,
            "trigger_acts": list(self.config.trigger_acts),
            "image_format": self.config.image_format,
            "image_max_side": self.config.image_max_side,
            "max_tokens": self.config.max_tokens,
            "planning_poll_interval_s": self.config.planning_poll_interval_s,
            "enable_mid_act_observer": self.config.enable_mid_act_observer,
            "mid_act_min_interval_s": self.config.mid_act_min_interval_s,
            "mid_act_pixel_diff_threshold": self.config.mid_act_pixel_diff_threshold,
            "mid_act_min_steps": self.config.mid_act_min_steps,
            "mid_act_poll_interval_s": self.config.mid_act_poll_interval_s,
            "mid_act_skip_tools": list(self.config.mid_act_skip_tools),
            "mid_act_confirm_count": self.config.mid_act_confirm_count,
            "mean_latency_s": mean_lat,
            "max_latency_s": max_lat,
            "pending_alerts": pending,
            "in_flight": in_flight,
            **counts,
        }

    def close(self) -> None:
        """Stop accepting new requests, drain active workers, and close HTTP client."""
        with self._mid_act_cond:
            self._closed = True
            self._stop_planning_locked()
            self._stop_mid_act_poll_locked()
            planning_threads = list(self._planning_threads)
            poll_threads = list(self._mid_act_poll_threads)
            self._mid_act_mailbox = None
            mid_act_thread = self._mid_act_thread
            self._mid_act_thread = None
            if self._mid_act_in_flight:
                self._mid_act_abort_seq += 1
            self._mid_act_cond.notify_all()
            pending = list(self._futures)
        for thread in planning_threads + poll_threads:
            if thread is not threading.current_thread():
                thread.join(timeout=5.0)
        for fut in pending:
            fut.cancel()
        self._executor.shutdown(wait=True, cancel_futures=True)
        self._abort_mid_act_http()
        if (
            mid_act_thread is not None
            and mid_act_thread is not threading.current_thread()
        ):
            mid_act_thread.join(timeout=5.0)
        with self._client_lock:
            self._clients_closed = True
            if self._client is not None:
                try:
                    self._client.close()
                except Exception:
                    pass
                self._client = None
            if self._http_client is not None:
                try:
                    self._http_client.close()
                except Exception:
                    pass
                self._http_client = None
        self._abort_mid_act_http()
        with self._mid_act_client_lock:
            if self._mid_act_client is not None:
                try:
                    self._mid_act_client.close()
                except Exception:
                    pass
                self._mid_act_client = None
            if self._mid_act_http_client is not None:
                try:
                    self._mid_act_http_client.close()
                except Exception:
                    pass
                self._mid_act_http_client = None

    def _abort_mid_act_http(self, *, expected_req_seq: int | None = None) -> None:
        """Immediately close active TCP socket(s) of the dedicated mid-ACT client."""
        if expected_req_seq is not None:
            with self._lock:
                if (
                    not self._mid_act_in_flight
                    or self._mid_act_req_seq != expected_req_seq
                ):
                    return
        with self._mid_act_client_lock:
            http_client = self._mid_act_http_client
        if http_client is None:
            return
        pool = getattr(getattr(http_client, "_transport", None), "_pool", None)
        conns = list(getattr(pool, "connections", ()) or ())
        for conn in conns:
            if expected_req_seq is not None:
                with self._lock:
                    if (
                        not self._mid_act_in_flight
                        or self._mid_act_req_seq != expected_req_seq
                    ):
                        return
            stream = getattr(
                getattr(conn, "_connection", None), "_network_stream", None
            )
            raw_sock = getattr(stream, "_sock", None)
            if raw_sock is None:
                continue
            try:
                raw_sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                raw_sock.close()
            except OSError:
                pass

    def _ensure_mid_act_client(self) -> Any:
        with self._mid_act_client_lock:
            if self._clients_closed:
                raise RuntimeError("AsyncEnvironmentObserver is closed")
            if self._mid_act_client is None:
                import httpx
                from openai import OpenAI

                trust_env = not _is_loopback_url(self.config.base_url)
                self._mid_act_http_client = httpx.Client(
                    trust_env=trust_env,
                    timeout=self.config.timeout_s,
                    limits=httpx.Limits(
                        max_connections=2,
                        max_keepalive_connections=1,
                        keepalive_expiry=30.0,
                    ),
                )
                self._mid_act_client = OpenAI(
                    base_url=self.config.base_url,
                    api_key=self.config.api_key,
                    timeout=self.config.timeout_s,
                    http_client=self._mid_act_http_client,
                    max_retries=0,
                )
            return self._mid_act_client

    def _ensure_client(self) -> Any:
        with self._client_lock:
            if self._clients_closed:
                raise RuntimeError("AsyncEnvironmentObserver is closed")
            if self._client is None:
                import httpx
                from openai import OpenAI

                trust_env = not _is_loopback_url(self.config.base_url)
                self._http_client = httpx.Client(
                    trust_env=trust_env,
                    timeout=self.config.timeout_s,
                    limits=httpx.Limits(
                        max_connections=max(4, self.config.max_concurrency + 2),
                        max_keepalive_connections=max(4, self.config.max_concurrency),
                        keepalive_expiry=30.0,
                    ),
                )
                self._client = OpenAI(
                    base_url=self.config.base_url,
                    api_key=self.config.api_key,
                    timeout=self.config.timeout_s,
                    http_client=self._http_client,
                    max_retries=2,
                )
            return self._client

    def set_session_id(self, session_id: str | None) -> None:
        """Bind current episode/session ID for RUAInfer frame store & stale control."""
        with self._lock:
            self._session_id = session_id

    def _register_frame_refs(
        self, images: Sequence[TurnImage], *, observation_id: str | None = None
    ) -> None:
        ctx = self._inference_context
        if ctx is None or not getattr(ctx, "supports_observation_store", False):
            return
        sid = self._session_id or "default"
        missing: list[tuple[int, TurnImage]] = [
            (i, img)
            for i, img in enumerate(images)
            if not img.meta.get("frame_ref") and img.png_bytes
        ]
        if not missing:
            return
        frames_payload = [
            {
                "camera": str(
                    img.meta.get("camera") or img.meta.get("camera_id") or f"cam_{idx}"
                ),
                "bytes": img.png_bytes,
                "meta": dict(img.meta),
            }
            for idx, img in missing
        ]
        res = ctx.put_observation(
            sid, frames=frames_payload, observation_id=observation_id
        )
        if not res or not isinstance(res.get("frames"), list):
            return
        for (_, img), entry in zip(missing, res["frames"], strict=False):
            ref = entry.get("frame_ref")
            if ref:
                img.meta["frame_ref"] = str(ref)

    def _encode_image_parts(
        self, prefix: str, images: Sequence[TurnImage]
    ) -> list[dict[str, Any]]:
        return encode_observer_image_parts(
            prefix,
            images,
            max_side=self.config.image_max_side,
            image_format=self.config.image_format,
            jpeg_quality=self.config.jpeg_quality,
        )

    def _build_mid_act_user_message(
        self, event: ActObservationEvent
    ) -> list[dict[str, Any]]:
        """Build the multimodal user message for an IN-PROGRESS mid-ACT check."""
        use_refs = bool(
            self._inference_context is not None
            and getattr(self._inference_context, "supports_media_ingress", False)
        )
        if use_refs:
            self._register_frame_refs([*event.reference_images, *event.images])
        return build_mid_act_user_message(
            event,
            max_side=self.config.image_max_side,
            image_format=self.config.image_format,
            jpeg_quality=self.config.jpeg_quality,
            use_frame_refs=use_refs,
        )

    def _build_act_user_message(
        self, event: ActObservationEvent
    ) -> list[dict[str, Any]]:
        """Build the multimodal user message for post-ACT or planning observation."""
        use_refs = bool(
            self._inference_context is not None
            and getattr(self._inference_context, "supports_media_ingress", False)
        )
        if use_refs:
            self._register_frame_refs([*event.reference_images, *event.images])
        return build_act_user_message(
            event,
            max_side=self.config.image_max_side,
            image_format=self.config.image_format,
            jpeg_quality=self.config.jpeg_quality,
            use_frame_refs=use_refs,
        )

    def _call_openai(self, event: ActObservationEvent) -> str:
        client = (
            self._ensure_mid_act_client()
            if event.mode == "mid_act"
            else self._ensure_client()
        )
        if event.mode == "mid_act":
            system_prompt = _MID_ACT_OBSERVER_SYSTEM_PROMPT
            user_content = self._build_mid_act_user_message(event)
        else:
            system_prompt = _OBSERVER_SYSTEM_PROMPT
            user_content = self._build_act_user_message(event)
        kwargs: dict[str, Any] = {
            "model": self._model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }
        if "qwen" in self._model_name.lower():
            kwargs["extra_body"] = {
                "chat_template_kwargs": {"enable_thinking": self.config.enable_thinking}
            }
        ctx = self._inference_context
        if ctx is not None and getattr(ctx, "supports_session_control", False):
            with self._lock:
                self._obs_seq += 1
                seq_num = self._obs_seq
                sid = self._session_id or "default"
            kwargs["extra_headers"] = {
                "X-RUAInfer-Session-Id": sid,
                "X-RUAInfer-Supersede-Group": f"observer_{event.mode}",
                "X-RUAInfer-Observation-Seq": str(seq_num),
            }
        response = client.chat.completions.create(**kwargs)
        choice = response.choices[0] if response.choices else None
        message = getattr(choice, "message", None)
        content = getattr(message, "content", None)
        if isinstance(content, list):
            parts = [
                str(part.get("text", ""))
                for part in content
                if isinstance(part, Mapping) and part.get("type") == "text"
            ]
            return "\n".join(parts)
        return str(content or "")

    def _extract_observation_id(self, receipt: Mapping[str, Any]) -> str | None:
        result_part = receipt.get("result")
        if isinstance(result_part, Mapping) and result_part.get("observation_id"):
            return str(result_part["observation_id"])
        state_part = receipt.get("state")
        if isinstance(state_part, Mapping) and state_part.get("observation_id"):
            return str(state_part["observation_id"])
        if receipt.get("observation_id"):
            return str(receipt["observation_id"])
        return None

    def _record_verdict(self, verdict: ObserverVerdict) -> None:
        with self._log_lock:
            output_dir = self._output_dir
            if output_dir is None:
                return
            output_dir.mkdir(parents=True, exist_ok=True)
            log_path = output_dir / "async_observer.jsonl"
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(verdict.to_dict(), ensure_ascii=False, default=str)
                    + "\n"
                )

    def _infer_verdict(
        self,
        event: ActObservationEvent,
        observation_id: str | None,
    ) -> ObserverVerdict:
        started = time.monotonic()
        with self._lock:
            abort_seq_before = (
                self._mid_act_abort_seq if event.mode == "mid_act" else -1
            )
        raw_response = ""
        try:
            raw_response = (
                self._infer_fn(event)
                if self._infer_fn is not None
                else self._call_openai(event)
            )
            parsed = _parse_verdict_json(raw_response)
            if parsed is None:
                raise ValueError("observer response did not contain valid verdict JSON")
            anomaly, severity, summary, recommended_action = parsed
        except Exception as exc:
            with self._lock:
                aborted_mid_act = (
                    event.mode == "mid_act"
                    and self._mid_act_abort_seq != abort_seq_before
                )
            status_code = getattr(exc, "status_code", None)
            if aborted_mid_act or status_code == 409 or "stale_dropped" in str(exc):
                verdict = ObserverVerdict(
                    request_id=event.request_id,
                    cell_index=event.cell_index,
                    act_index=event.act_index,
                    tool_name=event.tool_name,
                    observation_id=observation_id,
                    status="stale",
                    anomaly=False,
                    severity="none",
                    summary=(
                        "Aborted in-flight mid-ACT observer on act/cell end"
                        if aborted_mid_act
                        else "Dropped as stale by RUAInfer session control (409)"
                    ),
                    recommended_action="",
                    raw_response="",
                    latency_s=round(time.monotonic() - started, 4),
                )
                with self._lock:
                    self._stats["completed"] += 1
                    self._stats["stale"] += 1
                self._record_verdict(verdict)
                return verdict
            logger.warning(
                "Async observer request %s (%s) failed: %s",
                event.request_id,
                event.tool_name,
                exc,
            )
            verdict = ObserverVerdict(
                request_id=event.request_id,
                cell_index=event.cell_index,
                act_index=event.act_index,
                tool_name=event.tool_name,
                observation_id=observation_id,
                status="error",
                anomaly=False,
                severity="none",
                summary=f"{type(exc).__name__}: {exc}",
                recommended_action="",
                raw_response=raw_response[:1000],
                latency_s=round(time.monotonic() - started, 4),
            )
            with self._lock:
                self._stats["completed"] += 1
                self._stats["errors"] += 1
            self._record_verdict(verdict)
            return verdict

        verdict = ObserverVerdict(
            request_id=event.request_id,
            cell_index=event.cell_index,
            act_index=event.act_index,
            tool_name=event.tool_name,
            observation_id=observation_id,
            status="anomaly" if anomaly else "ok",
            anomaly=anomaly,
            severity=severity,  # type: ignore[arg-type]
            summary=summary,
            recommended_action=recommended_action,
            raw_response=raw_response[:1000],
            latency_s=round(time.monotonic() - started, 4),
        )
        with self._lock:
            self._latencies_s.append(verdict.latency_s)
        return verdict

    def _run_event(self, event: ActObservationEvent) -> ObserverVerdict:
        obs_id = self._extract_observation_id(event.receipt)
        with self._lock:
            closed = self._closed
        if closed:
            verdict = ObserverVerdict(
                request_id=event.request_id,
                cell_index=event.cell_index,
                act_index=event.act_index,
                tool_name=event.tool_name,
                observation_id=obs_id,
                status="stale",
                anomaly=False,
                severity="none",
                summary="observer closed before inference",
                recommended_action="",
                raw_response="",
                latency_s=0.0,
            )
            self._record_verdict(verdict)
            return verdict

        verdict = self._infer_verdict(event, obs_id)
        if verdict.status == "error":
            return verdict
        if not verdict.anomaly:
            with self._lock:
                self._stats["completed"] += 1
                self._stats["ok"] += 1
            self._record_verdict(verdict)
            return verdict

        receipt_failed = _receipt_reports_failure(event.receipt)
        allow_post_act_planner_interrupt = (
            self.config.interrupt_planner_on_post_act and not receipt_failed
        )
        interrupt_phase: Literal["none", "executing", "planning"] = "none"
        cell_cb: Callable[[ObserverVerdict], bool] | None = None
        planner_cb: Callable[[ObserverVerdict], bool] | None = None
        with self._lock:
            self._stats["completed"] += 1
            if self._closed or event.cell_index < self._last_executed_cell:
                verdict.status = "stale"
                self._stats["stale"] += 1
            elif event.cell_index in self._interrupted_cells:
                self._stats["anomalies"] += 1
            elif self._phase == "executing" and self._active_cell == event.cell_index:
                self._stats["anomalies"] += 1
                self._anomaly_cells.add(event.cell_index)
                self._interrupted_cells.add(event.cell_index)
                self._clear_approach_anchor_locked()
                self._pending_anomalies.append(verdict)
                interrupt_phase = "executing"
                cell_cb = self._cell_interrupt_cb
            else:
                self._stats["anomalies"] += 1
                self._anomaly_cells.add(event.cell_index)
                self._clear_approach_anchor_locked()
                # Always preserve silent visual anomalies (ok=True/completed) in
                # _pending_anomalies so the Coder receives them even if the cell
                # ended before the observer VLM returned.
                if not receipt_failed:
                    self._interrupted_cells.add(event.cell_index)
                    self._pending_anomalies.append(verdict)
                if self._phase == "planning":
                    if (
                        allow_post_act_planner_interrupt
                        and self._planning_allow_interrupt
                    ):
                        interrupt_phase = "planning"
                        planner_cb = self._planner_interrupt_cb
                    else:
                        self._stats["suppressed_planner_interrupts"] += 1
                elif receipt_failed:
                    self._stats["suppressed_planner_interrupts"] += 1

        self._invoke_interrupt_callbacks(
            verdict,
            interrupt_phase=interrupt_phase,
            cell_cb=cell_cb,
            planner_cb=planner_cb,
            allow_planner_interrupt=allow_post_act_planner_interrupt,
            receipt_failed=receipt_failed,
            log_prefix="Async observer",
        )
        self._record_verdict(verdict)
        return verdict

    def _invoke_interrupt_callbacks(
        self,
        verdict: ObserverVerdict,
        *,
        interrupt_phase: Literal["none", "executing", "planning"],
        cell_cb: Callable[[ObserverVerdict], bool] | None,
        planner_cb: Callable[[ObserverVerdict], bool] | None,
        allow_planner_interrupt: bool,
        receipt_failed: bool = False,
        is_mid_act: bool = False,
        is_planning_monitor: bool = False,
        log_prefix: str = "Async observer",
    ) -> bool:
        """Execute cell/planner interrupt callbacks outside locks and update stats."""
        if interrupt_phase == "executing" and cell_cb is not None:
            try:
                if cell_cb(verdict):
                    verdict.triggered_interrupt = True
                    with self._lock:
                        self._stats["cell_interrupts"] += 1
                        if is_mid_act:
                            self._stats["mid_act_cell_interrupts"] += 1
                    return True
                # Cell finished between lock release and callback.
                # Only drop the alert if the receipt already reported failure.
                if receipt_failed:
                    with self._lock:
                        try:
                            self._pending_anomalies.remove(verdict)
                        except ValueError:
                            pass
                        self._stats["suppressed_planner_interrupts"] += 1
                elif allow_planner_interrupt:
                    with self._lock:
                        if (
                            self._phase == "planning"
                            and self._planning_allow_interrupt
                            and verdict.cell_index >= self._last_executed_cell
                        ):
                            planner_cb = self._planner_interrupt_cb
                    if planner_cb is not None and planner_cb(verdict):
                        verdict.triggered_interrupt = True
                        with self._lock:
                            self._stats["planner_interrupts"] += 1
                            if is_planning_monitor:
                                self._stats["planning_monitor_interrupts"] += 1
                        return True
                else:
                    with self._lock:
                        if self._phase == "planning":
                            self._stats["suppressed_planner_interrupts"] += 1
            except Exception as exc:
                logger.warning("%s cell interrupt failed: %s", log_prefix, exc)
        elif interrupt_phase == "planning" and planner_cb is not None:
            try:
                if planner_cb(verdict):
                    verdict.triggered_interrupt = True
                    with self._lock:
                        self._stats["planner_interrupts"] += 1
                        if is_planning_monitor:
                            self._stats["planning_monitor_interrupts"] += 1
                    return True
            except Exception as exc:
                logger.warning("%s planner interrupt failed: %s", log_prefix, exc)
        return False

    def _planning_monitor_loop(self, turn: int, stop_event: threading.Event) -> None:
        """Poll live camera frames at t_k > t0 while Coder is planning."""
        try:
            self._run_planning_monitor_loop(turn, stop_event)
        finally:
            with self._lock:
                self._planning_threads.discard(threading.current_thread())

    def _run_planning_monitor_loop(
        self, turn: int, stop_event: threading.Event
    ) -> None:
        interval = self.config.planning_poll_interval_s
        threshold = self.config.planning_diff_threshold
        poll_idx = 0
        cached_ref_source: list[TurnImage] | None = None
        cached_ref_thumbs: list[Any] | None = None
        while not stop_event.wait(interval):
            poll_idx += 1
            with self._lock:
                if (
                    self._closed
                    or self._phase != "planning"
                    or self._planning_turn != turn
                    or stop_event.is_set()
                ):
                    return
                capture_cb = self._capture_live_images_cb
                planner_cb = self._planner_interrupt_cb
                ref_source = self._planning_reference_images
                ref_images = list(ref_source)
                last_cell = self._last_executed_cell
                task_desc = self._task_description
            if capture_cb is None or planner_cb is None or not ref_images:
                return
            if ref_source is not cached_ref_source:
                cached_ref_source = ref_source
                cached_ref_thumbs = _compute_image_thumbnails(ref_images)
            try:
                with self._capture_inflight_lock:
                    if stop_event.is_set():
                        return
                    metas, pngs = capture_cb()
            except Exception as exc:
                logger.warning("Planning camera monitor capture failed: %s", exc)
                continue
            if not pngs or stop_event.is_set():
                continue
            live_images: list[TurnImage] = []
            for idx, png in enumerate(pngs[: len(ref_images)]):
                meta = (
                    dict(metas[idx])
                    if idx < len(metas) and isinstance(metas[idx], Mapping)
                    else {}
                )
                label = ref_images[idx].label or str(
                    meta.get("camera") or f"camera_{idx}"
                )
                live_images.append(TurnImage(label=label, png_bytes=png, meta=meta))
            if not live_images:
                continue

            diff = _compute_images_diff(
                ref_images, live_images, ref_thumbs=cached_ref_thumbs
            )
            with self._lock:
                self._stats["planning_polls"] += 1
                if diff < threshold:
                    self._stats["planning_polls_unchanged"] += 1
                    continue
                self._stats["planning_polls_changed"] += 1
                self._stats["planning_vlm_checks"] += 1

            event = ActObservationEvent(
                request_id=f"plan_{turn:04d}_{poll_idx:04d}_{uuid4().hex[:8]}",
                cell_index=last_cell,
                act_index=poll_idx,
                tool_name="planning_camera_monitor",
                arguments={
                    "turn": turn,
                    "poll": poll_idx,
                    "pixel_diff": round(diff, 2),
                },
                receipt={
                    "status": "live_poll",
                    "ok": True,
                    "diff_score": round(diff, 2),
                },
                task_description=task_desc,
                cell_code="",
                images=live_images,
                reference_images=ref_images,
                mode="planning",
            )
            verdict = self._infer_verdict(event, None)
            if verdict.status == "error":
                continue
            cell_cb: Callable[[ObserverVerdict], bool] | None = None
            should_record_and_return = False
            should_record_and_continue = False
            with self._lock:
                if self._closed or (
                    self._phase == "planning" and self._planning_turn != turn
                ):
                    verdict.status = "stale"
                    self._stats["completed"] += 1
                    self._stats["stale"] += 1
                    should_record_and_return = True
                elif stop_event.is_set() or self._phase != "planning":
                    if not verdict.anomaly:
                        verdict.status = "stale"
                        self._stats["completed"] += 1
                        self._stats["stale"] += 1
                        should_record_and_return = True
                    else:
                        self._stats["completed"] += 1
                        self._stats["anomalies"] += 1
                        self._clear_approach_anchor_locked()
                        if (
                            self._phase == "executing"
                            and self._active_cell > last_cell
                            and self._active_cell not in self._interrupted_cells
                        ):
                            self._anomaly_cells.add(self._active_cell)
                            self._interrupted_cells.add(self._active_cell)
                            self._pending_anomalies.append(verdict)
                            cell_cb = self._cell_interrupt_cb
                        elif self._phase == "idle":
                            self._pending_anomalies.append(verdict)
                        planner_cb = None
                else:
                    self._stats["completed"] += 1
                    if not verdict.anomaly:
                        self._stats["ok"] += 1
                        # Advance baseline so a benign static diff isn't re-checked every tick.
                        self._planning_reference_images = live_images
                        should_record_and_continue = True
                    else:
                        self._stats["anomalies"] += 1
                        self._clear_approach_anchor_locked()
                        self._pending_anomalies.append(verdict)
                        if not self._planning_allow_interrupt:
                            planner_cb = None

            if should_record_and_return:
                self._record_verdict(verdict)
                return
            if should_record_and_continue:
                self._record_verdict(verdict)
                continue

            if cell_cb is not None:
                try:
                    if cell_cb(verdict):
                        verdict.triggered_interrupt = True
                        with self._lock:
                            self._stats["cell_interrupts"] += 1
                except Exception as exc:
                    logger.warning("Planning monitor cell interrupt failed: %s", exc)
                self._record_verdict(verdict)
                return

            if planner_cb is not None:
                try:
                    if planner_cb(verdict):
                        if (
                            self._inference_context is not None
                            and self._session_id is not None
                            and getattr(
                                self._inference_context,
                                "supports_session_control",
                                False,
                            )
                        ):
                            self._inference_context.abort_session(
                                self._session_id,
                                role="planner",
                                reason="observer_interrupt",
                            )
                        verdict.triggered_interrupt = True
                        with self._lock:
                            self._stats["planner_interrupts"] += 1
                            self._stats["planning_monitor_interrupts"] += 1
                        self._record_verdict(verdict)
                        return
                except Exception as exc:
                    logger.warning("Planning camera monitor interrupt failed: %s", exc)
            with self._lock:
                if not stop_event.is_set() and self._planning_turn == turn:
                    self._planning_reference_images = live_images
            self._record_verdict(verdict)
            if stop_event.is_set():
                return

    def _mid_act_poll_loop(
        self,
        act_key: tuple[int, int],
        tool_name: str,
        arguments: dict[str, Any],
        initial_sig: tuple[bytes, ...] | None,
        stop_event: threading.Event,
    ) -> None:
        """Poll live camera frames periodically during blocking motion primitives."""
        try:
            interval = self.config.mid_act_poll_interval_s
            last_frame_sig = initial_sig
            sample_idx = 0
            cell_index, act_index = act_key
            while not stop_event.wait(interval):
                with self._lock:
                    if (
                        self._closed
                        or stop_event.is_set()
                        or self._active_act_key != act_key
                        or cell_index in self._interrupted_cells
                        or self._active_act_step_driven
                    ):
                        return
                    capture_cb = self._capture_live_images_cb
                    ref_labels = [img.label for img in self._active_act_before_images]
                if capture_cb is None:
                    return
                try:
                    with self._capture_inflight_lock:
                        if stop_event.is_set():
                            return
                        metas, pngs = capture_cb()
                except Exception as exc:
                    logger.warning("Mid-ACT live camera poll failed: %s", exc)
                    continue
                if not pngs or stop_event.is_set():
                    continue
                frame_sig = tuple(bytes(p) for p in pngs)
                with self._lock:
                    if (
                        self._closed
                        or stop_event.is_set()
                        or self._active_act_key != act_key
                        or cell_index in self._interrupted_cells
                        or self._active_act_step_driven
                    ):
                        return
                    self._stats["mid_act_polls"] += 1
                    if last_frame_sig is not None and frame_sig == last_frame_sig:
                        self._stats["mid_act_polls_unchanged"] += 1
                        continue
                last_frame_sig = frame_sig
                sample_idx += 1
                live_images: list[TurnImage] = []
                for idx, png in enumerate(pngs[:2]):
                    meta = (
                        dict(metas[idx])
                        if idx < len(metas) and isinstance(metas[idx], Mapping)
                        else {}
                    )
                    cam = str(meta.get("camera") or f"camera_{idx}")
                    fallback = (
                        ref_labels[idx]
                        if idx < len(ref_labels) and ref_labels[idx]
                        else f"Mid-ACT camera: {cam}"
                    )
                    live_images.append(
                        TurnImage(
                            label=fallback,
                            png_bytes=bytes(png),
                            meta={**meta, "mid_act": True, "step_index": sample_idx},
                        )
                    )
                if not live_images:
                    continue
                self.submit_act_step(
                    cell_index=cell_index,
                    act_index=act_index,
                    tool_name=tool_name,
                    arguments=arguments,
                    step_index=sample_idx,
                    frames=live_images,
                    _from_poller=True,
                )
        finally:
            with self._lock:
                self._mid_act_poll_threads.discard(threading.current_thread())

    def _materialize_mid_act_images(
        self, snapshot: MidActStepSnapshot
    ) -> list[TurnImage]:
        """Encode raw step RGB arrays into TurnImages inside the background worker."""
        images: list[TurnImage] = []
        for camera, frame_data in snapshot.raw_frames:
            if isinstance(frame_data, TurnImage):
                images.append(frame_data)
                continue
            if isinstance(frame_data, (bytes, bytearray)):
                images.append(
                    TurnImage(
                        label=f"Mid-ACT camera: {camera} (step {snapshot.step_index})",
                        png_bytes=bytes(frame_data),
                        meta={
                            "camera": camera,
                            "mid_act": True,
                            "step_index": snapshot.step_index,
                        },
                    )
                )
                continue
            fmt, encoded = _encode_rgb_array(
                frame_data,
                max_side=self.config.image_max_side,
                image_format=self.config.image_format,
                jpeg_quality=self.config.jpeg_quality,
            )
            images.append(
                TurnImage(
                    label=f"Mid-ACT camera: {camera} (step {snapshot.step_index})",
                    png_bytes=encoded,
                    meta={
                        "camera": camera,
                        "mid_act": True,
                        "step_index": snapshot.step_index,
                        "encoded_format": fmt,
                    },
                )
            )
        return images

    def _mid_act_worker_loop(self) -> None:
        """Single-flight background worker consuming latest-wins mid-ACT snapshots."""
        last_eval_at: float | None = None
        last_eval_key: tuple[int, int] | None = None
        last_eval_frames: list[TurnImage] = []
        while True:
            with self._mid_act_cond:
                while not self._closed and self._mid_act_mailbox is None:
                    self._mid_act_cond.wait()
                if self._closed:
                    return
                snapshot = self._mid_act_mailbox
                if snapshot is None:
                    continue
                act_key = (snapshot.cell_index, snapshot.act_index)
                min_interval = self.config.mid_act_min_interval_s
                if (
                    min_interval > 0.0
                    and last_eval_at is not None
                    and last_eval_key == act_key
                ):
                    remaining = min_interval - (time.monotonic() - last_eval_at)
                    if remaining > 0.0:
                        self._mid_act_cond.wait(timeout=remaining)
                        continue
                self._mid_act_mailbox = None
                if (
                    snapshot.cell_index in self._interrupted_cells
                    or act_key in self._ended_acts
                    or (
                        self._active_act_key is not None
                        and self._active_act_key != act_key
                    )
                    or (
                        self._phase == "executing"
                        and self._active_cell != snapshot.cell_index
                    )
                ):
                    self._mid_act_cond.notify_all()
                    continue
                self._mid_act_in_flight = True
                self._mid_act_in_flight_cell = snapshot.cell_index
                self._mid_act_in_flight_act = act_key
                self._mid_act_req_seq += 1

            try:
                cur_images = self._materialize_mid_act_images(snapshot)
                if (
                    self.config.mid_act_pixel_diff_threshold > 0.0
                    and last_eval_key == act_key
                    and last_eval_frames
                    and cur_images
                ):
                    diff = _compute_images_diff(last_eval_frames, cur_images)
                    if diff < self.config.mid_act_pixel_diff_threshold:
                        continue

                with self._lock:
                    if (
                        self._closed
                        or snapshot.cell_index in self._interrupted_cells
                        or act_key in self._ended_acts
                        or (
                            self._active_act_key is not None
                            and self._active_act_key != act_key
                        )
                    ):
                        continue
                    self._stats["mid_act_submitted"] += 1

                telemetry: dict[str, Any] = {}
                if snapshot.eef_pos is not None:
                    telemetry["eef_pos"] = snapshot.eef_pos
                if snapshot.gripper_qpos is not None:
                    telemetry["gripper_qpos"] = snapshot.gripper_qpos
                    if len(snapshot.gripper_qpos) == 2:
                        telemetry["finger_gap_m"] = round(
                            abs(
                                float(snapshot.gripper_qpos[0])
                                - float(snapshot.gripper_qpos[1])
                            ),
                            4,
                        )
                if snapshot.target_pos is not None:
                    telemetry["target_pos"] = snapshot.target_pos

                event = ActObservationEvent(
                    request_id=(
                        f"mid_{snapshot.cell_index:04d}_{snapshot.act_index:04d}"
                        f"_s{snapshot.step_index:04d}_{uuid4().hex[:6]}"
                    ),
                    cell_index=snapshot.cell_index,
                    act_index=snapshot.act_index,
                    tool_name=snapshot.tool_name,
                    arguments=snapshot.arguments,
                    receipt={
                        "status": "in_progress",
                        "mid_act": True,
                        "step_index": snapshot.step_index,
                        "control_steps": snapshot.control_steps,
                        "telemetry": telemetry,
                    },
                    task_description=snapshot.task_description,
                    cell_code=snapshot.cell_code,
                    images=cur_images,
                    reference_images=list(snapshot.before_images),
                    mode="mid_act",
                    target_query=snapshot.target_query,
                )
                verdict = self._infer_verdict(event, None)
                if verdict.status == "stale":
                    continue
                if verdict.status == "error":
                    with self._mid_act_cond:
                        if not self._closed:
                            self._mid_act_cond.wait(timeout=0.1)
                    continue
                last_eval_at = time.monotonic()
                last_eval_key = act_key
                last_eval_frames = cur_images
                self._handle_mid_act_verdict(event, verdict)
            except Exception as exc:
                logger.warning("Mid-ACT observer worker iteration failed: %s", exc)
            finally:
                with self._mid_act_cond:
                    self._mid_act_in_flight = False
                    self._mid_act_in_flight_cell = None
                    self._mid_act_in_flight_act = None
                    if act_key in self._ended_acts:
                        self._mid_act_windows.pop(act_key, None)
                    self._mid_act_cond.notify_all()

    def _handle_mid_act_verdict(
        self, event: ActObservationEvent, verdict: ObserverVerdict
    ) -> None:
        act_key = (event.cell_index, event.act_index)
        window_len = (
            1
            if self.config.mid_act_confirm_count == 1
            else self.config.mid_act_confirm_count + 1
        )
        if not verdict.anomaly:
            with self._mid_act_cond:
                self._stats["completed"] += 1
                stale_act = self._phase == "executing" and (
                    act_key in self._ended_acts
                    or (
                        self._active_act_key is not None
                        and self._active_act_key != act_key
                    )
                )
                if (
                    self._closed
                    or event.cell_index < self._last_executed_cell
                    or stale_act
                ):
                    verdict.status = "stale"
                    self._stats["stale"] += 1
                else:
                    win = self._mid_act_windows.get(act_key)
                    if win is None:
                        win = deque(maxlen=window_len)
                        self._mid_act_windows[act_key] = win
                    win.append(False)
                    self._stats["ok"] += 1
                if act_key in self._ended_acts:
                    self._mid_act_windows.pop(act_key, None)
            self._record_verdict(verdict)
            return

        interrupt_phase: Literal["none", "executing", "planning"] = "none"
        cell_cb: Callable[[ObserverVerdict], bool] | None = None
        planner_cb: Callable[[ObserverVerdict], bool] | None = None
        with self._mid_act_cond:
            self._stats["completed"] += 1
            stale_act = self._phase == "executing" and (
                act_key in self._ended_acts
                or (
                    self._active_act_key is not None and self._active_act_key != act_key
                )
            )
            if self._closed or event.cell_index < self._last_executed_cell or stale_act:
                verdict.status = "stale"
                self._stats["stale"] += 1
            elif event.cell_index in self._interrupted_cells:
                self._stats["anomalies"] += 1
                self._stats["mid_act_anomalies"] += 1
            else:
                win = self._mid_act_windows.get(act_key)
                if win is None:
                    win = deque(maxlen=window_len)
                    self._mid_act_windows[act_key] = win
                win.append(True)
                confirmed = sum(win) >= self.config.mid_act_confirm_count
                if not confirmed:
                    self._stats["mid_act_unconfirmed_anomalies"] += 1
                elif (
                    self._phase == "executing" and self._active_cell == event.cell_index
                ):
                    self._stats["anomalies"] += 1
                    self._stats["mid_act_anomalies"] += 1
                    self._anomaly_cells.add(event.cell_index)
                    self._interrupted_cells.add(event.cell_index)
                    self._clear_approach_anchor_locked()
                    self._pending_anomalies.append(verdict)
                    self._mid_act_mailbox = None
                    interrupt_phase = "executing"
                    cell_cb = self._cell_interrupt_cb
                else:
                    self._stats["anomalies"] += 1
                    self._stats["mid_act_anomalies"] += 1
                    self._anomaly_cells.add(event.cell_index)
                    self._interrupted_cells.add(event.cell_index)
                    self._clear_approach_anchor_locked()
                    self._pending_anomalies.append(verdict)
                    if self._phase == "planning":
                        if (
                            self.config.interrupt_planner_on_post_act
                            and self._planning_allow_interrupt
                        ):
                            interrupt_phase = "planning"
                            planner_cb = self._planner_interrupt_cb
                        else:
                            self._stats["suppressed_planner_interrupts"] += 1

        self._invoke_interrupt_callbacks(
            verdict,
            interrupt_phase=interrupt_phase,
            cell_cb=cell_cb,
            planner_cb=planner_cb,
            allow_planner_interrupt=self.config.interrupt_planner_on_post_act,
            is_mid_act=True,
            log_prefix="Mid-ACT observer",
        )
        with self._mid_act_cond:
            if act_key in self._ended_acts:
                self._mid_act_windows.pop(act_key, None)

        self._record_verdict(verdict)
