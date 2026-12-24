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

"""Per-session robot state and artifact storage."""

from __future__ import annotations

import base64
import copy
import json
import math
import os
import threading
from collections.abc import Callable, Generator, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, fields, is_dataclass
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from typing import IO, Any, Literal
from uuid import uuid4

import imageio.v2 as imageio
import numpy as np

from rpent.session.records import (
    ActionRecord,
    ArtifactRef,
    DataRef,
    MissingInfo,
    ObservationRecord,
    Payload,
    PlannerRecord,
    PredictionRecord,
    TaskRecord,
    ToolCallRecord,
)
from rpent.session.store_backend import (
    WAIT_FOR_DISK,
    PendingItem,
    StoreBackend,
    _estimate_size,
    _Format,
    _normalize_suffix,
    build_format,
)
from rpent.utils.logging import get_logger

logger = get_logger("env_state")

_MANIFEST_NAME = "states.json"
_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}
_TEXT_SUFFIXES = {".txt", ".md"}
_SUPPORTED_SUFFIXES = (
    _IMAGE_SUFFIXES
    | {
        ".npy",
        ".npz",
        ".json",
        ".jsonl",
        ".mp4",
        ".bin",
    }
    | _TEXT_SUFFIXES
)


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


@dataclass
class StepRecord:
    """One motion step and the artifact base names captured for it."""

    step_idx: int
    state: dict[str, Any]
    terminated: bool = False
    truncated: bool = False
    artifacts: set[str] = field(default_factory=set)
    command: dict | None = None
    result: dict | None = None
    elapsed_s: float | None = None
    extras: dict[str, Any] = field(default_factory=dict)

    def to_blob(self) -> dict[str, Any]:
        blob: dict[str, Any] = {
            "step_idx": self.step_idx,
            "state": self.state,
            "terminated": self.terminated,
            "truncated": self.truncated,
            "artifacts": sorted(self.artifacts),
        }
        if self.command is not None:
            blob["command"] = self.command
        if self.result is not None:
            blob["result"] = self.result
        if self.elapsed_s is not None:
            blob["elapsed_s"] = self.elapsed_s
        if self.extras:
            blob["extras"] = self.extras
        return blob


class EnvState:
    """Own task records, legacy tool steps, and stored artifacts."""

    def __init__(self, output_dir: Path | str):
        self._output_dir = Path(output_dir)
        self._artifact_lock = threading.Lock()
        self._writer = StoreBackend(128 * 1024**2)
        self._formats: dict[str, _Format] = {}
        self._records_lock = threading.Lock()
        self._task: TaskRecord | None = None
        self._planners: dict[str, PlannerRecord] = {}
        self._tool_calls: dict[str, ToolCallRecord] = {}
        self._observations: dict[str, ObservationRecord] = {}
        self._actions: dict[str, ActionRecord] = {}
        self._predictions: dict[str, PredictionRecord] = {}
        self._id_counters = dict.fromkeys(("P", "T", "O", "A", "V"), 0)
        self.reset()

    # -- private file resolution -----------------------------------------

    def _validate_name(self, name: str) -> str:
        if not isinstance(name, str) or not name:
            raise ValueError("artifact name must be a non-empty string")
        path = Path(name)
        if path.name != name or path.is_absolute() or name in {".", ".."}:
            raise ValueError(f"artifact name must be a base filename: {name!r}")
        if name == _MANIFEST_NAME:
            raise ValueError(f"{_MANIFEST_NAME!r} is reserved")
        suffix = path.suffix.lower()
        if suffix not in _SUPPORTED_SUFFIXES and suffix not in self._formats:
            raise ValueError(f"unsupported artifact suffix: {path.suffix or '<none>'}")
        return name

    def _artifact_file(self, name: str, step: int | None) -> Path:
        name = self._validate_name(name)
        if step is None:
            return self._output_dir / name
        if step < 0:
            raise ValueError("artifact writes require a nonnegative step")
        artifact = Path(name)
        return self._output_dir / name / f"{step:02d}{artifact.suffix}"

    def _manifest_file(self) -> Path:
        return self._output_dir / _MANIFEST_NAME

    def _temporary_file(self, destination: Path) -> Path:
        return destination.with_name(f".{destination.stem}.tmp{destination.suffix}")

    def _record_for(self, step: int) -> StepRecord:
        """Return the live step record at ``step`` for in-place updates."""
        if 0 <= step < len(self._steps):
            return self._steps[step]
        raise KeyError(f"step {step} not present in state trace")

    # -- manifest --------------------------------------------------------

    def _write_manifest(self) -> None:
        destination = self._manifest_file()
        temporary = self._temporary_file(destination)
        manifest = {
            "run_artifacts": sorted(self._run_artifacts),
            "steps": [record.to_blob() for record in self._steps],
        }
        try:
            with temporary.open("w") as file:
                json.dump(manifest, file, indent=2, default=_json_default)
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)

    # -- task lifecycle -------------------------------------------------

    def start_task(self, *, instruction: str, config: Payload) -> str:
        """Start this store's single task and return its ID.

        A new task needs a new EnvState; reset() does not clear task records.
        """
        with self._records_lock:
            if self._task is not None:
                raise RuntimeError("a task has already been started")
            self._task = TaskRecord(
                task_id=uuid4().hex,
                instruction=instruction,
                config=copy.deepcopy(config),
                status="running",
                started_at=datetime.now(timezone.utc),
            )
            return self._task.task_id

    def end_task(
        self,
        *,
        status: Literal["completed", "failed", "cancelled"],
        stop_reason: str,
        result: Payload | None = None,
    ) -> None:
        """Record task completion after all execution and capture have settled."""
        if status not in {"completed", "failed", "cancelled"}:
            raise ValueError(f"invalid task end status: {status!r}")
        with self._records_lock:
            task = self._running_task()
            result = copy.deepcopy(result)
            task.status = status
            task.stop_reason = stop_reason
            task.result = result
            task.ended_at = datetime.now(timezone.utc)

    def get_task(self) -> TaskRecord | None:
        """Return a task snapshot, or None before start_task()."""
        with self._records_lock:
            return copy.deepcopy(self._task)

    def _running_task(self) -> TaskRecord:
        if self._task is None or self._task.status != "running":
            raise RuntimeError("task is not running")
        return self._task

    def _new_record_id(self, kind: Literal["P", "T", "O", "A", "V"]) -> str:
        """Allocate an ID while holding the records lock."""
        self._id_counters[kind] += 1
        return f"{kind}{self._id_counters[kind]}"

    # -- task record registration ---------------------------------------

    def register_planner(
        self,
        *,
        backend: str,
        status: Literal["open", "completed", "failed", "cancelled"] = "open",
        request: Payload | None = None,
        response: Payload | None = None,
        source_ids: dict[str, str] | None = None,
        started_at: datetime | None = None,
        ended_at: datetime | None = None,
        missing: dict[str, MissingInfo] | None = None,
    ) -> str:
        """Register one model call; tool calls are registered separately."""
        with self._records_lock:
            self._running_task()
            record = copy.deepcopy(
                PlannerRecord(
                    planner_id=self._new_record_id("P"),
                    backend=backend,
                    status=status,
                    request=request,
                    response=response,
                    source_ids=source_ids or {},
                    started_at=started_at,
                    ended_at=ended_at,
                    missing=missing or {},
                )
            )
            self._planners[record.planner_id] = record
            return record.planner_id

    def register_tool_call(
        self,
        *,
        planner_id: str | None,
        name: str,
        arguments: Payload,
        origin: Literal["model", "program", "unknown"] = "model",
        status: Literal[
            "requested",
            "running",
            "completed",
            "failed",
            "cancelled",
            "not_executed",
            "unknown",
        ] = "requested",
        source_ids: dict[str, str] | None = None,
        effective_instruction: str | None = None,
        model_config: Payload | None = None,
        started_at: datetime | None = None,
        ended_at: datetime | None = None,
        raw_result: Payload | None = None,
        feedback: Payload | None = None,
        before_observation_id: str | None = None,
        after_observation_id: str | None = None,
        missing: dict[str, MissingInfo] | None = None,
    ) -> str:
        """Register a tool call, optionally linking it to a model response."""
        with self._records_lock:
            self._running_task()
            planner = self._planners[planner_id] if planner_id is not None else None
            record = copy.deepcopy(
                ToolCallRecord(
                    tool_call_id=self._new_record_id("T"),
                    planner_id=planner_id,
                    origin=origin,
                    name=name,
                    arguments=arguments,
                    status=status,
                    source_ids=source_ids or {},
                    effective_instruction=effective_instruction,
                    model_config=model_config,
                    started_at=started_at,
                    ended_at=ended_at,
                    raw_result=raw_result,
                    feedback=feedback,
                    before_observation_id=before_observation_id,
                    after_observation_id=after_observation_id,
                    missing=missing or {},
                )
            )
            if planner is not None:
                planner.tool_calls.append(record)
            self._tool_calls[record.tool_call_id] = record
            return record.tool_call_id

    def register_observation(
        self,
        *,
        payload: Payload,
        captured_at: datetime | None = None,
        missing: dict[str, MissingInfo] | None = None,
    ) -> str:
        """Register a new capture in acquisition order; reuse its ID to share it."""
        with self._records_lock:
            self._running_task()
            record = copy.deepcopy(
                ObservationRecord(
                    observation_id=self._new_record_id("O"),
                    payload=payload,
                    captured_at=captured_at,
                    missing=missing or {},
                )
            )
            self._observations[record.observation_id] = record
            return record.observation_id

    def register_action(
        self,
        *,
        tool_call_id: str,
        source: Literal["vla", "tool_computed", "direct"],
        action: Payload,
        before_observation_id: str | None,
        after_observation_id: str | None,
        executed_at: datetime | None = None,
        result: Payload | None = None,
        prediction_id: str | None = None,
        missing: dict[str, MissingInfo] | None = None,
    ) -> str:
        """Register a confirmed action and link it to its VLA prediction, if given."""
        with self._records_lock:
            self._running_task()
            if tool_call_id not in self._tool_calls:
                raise KeyError(tool_call_id)
            prediction = (
                self._predictions[prediction_id] if prediction_id is not None else None
            )
            if prediction is not None and (
                source != "vla" or prediction.tool_call_id != tool_call_id
            ):
                raise ValueError(
                    "prediction requires a VLA action from the same tool call"
                )
            record = copy.deepcopy(
                ActionRecord(
                    action_id=self._new_record_id("A"),
                    tool_call_id=tool_call_id,
                    source=source,
                    action=action,
                    before_observation_id=before_observation_id,
                    after_observation_id=after_observation_id,
                    executed_at=executed_at,
                    result=result,
                    missing=missing or {},
                )
            )
            self._actions[record.action_id] = record
            if prediction is not None:
                prediction.action_ids.append(record.action_id)
            return record.action_id

    def register_prediction(
        self,
        *,
        tool_call_id: str,
        instruction: str,
        action_ids: list[str] | None = None,
        missing: dict[str, MissingInfo] | None = None,
    ) -> str:
        """Register a VLA prediction, optionally linking already executed actions."""
        with self._records_lock:
            self._running_task()
            tool_call = self._tool_calls[tool_call_id]
            action_ids = action_ids or []
            for action_id in action_ids:
                if self._actions[action_id].tool_call_id != tool_call_id:
                    raise ValueError(
                        f"action {action_id!r} does not belong to tool call {tool_call_id!r}"
                    )
            record = copy.deepcopy(
                PredictionRecord(
                    prediction_id=self._new_record_id("V"),
                    planner_id=tool_call.planner_id,
                    tool_call_id=tool_call_id,
                    instruction=instruction,
                    action_ids=action_ids,
                    missing=missing or {},
                )
            )
            self._predictions[record.prediction_id] = record
            return record.prediction_id

    # -- task record updates --------------------------------------------

    def update_planner(
        self,
        planner_id: str,
        *,
        status: Literal["open", "completed", "failed", "cancelled"] | None = None,
        response: Payload | None = None,
        source_ids: dict[str, str] | None = None,
        ended_at: datetime | None = None,
        missing: dict[str, MissingInfo | None] | None = None,
    ) -> None:
        """Update a model call while its task is running.

        None leaves fields unchanged; response can only be filled once.
        Source IDs merge by key; None values in ``missing`` remove reasons.
        """
        with self._records_lock:
            self._running_task()
            record = self._planners[planner_id]
            if status is not None and status not in {
                "open",
                "completed",
                "failed",
                "cancelled",
            }:
                raise ValueError(f"invalid planner status: {status!r}")
            self._update_call_record(
                record,
                values={"status": status, "response": response, "ended_at": ended_at},
                source_ids=source_ids,
                missing=missing,
            )

    def update_tool_call(
        self,
        tool_call_id: str,
        *,
        planner_id: str | None = None,
        response_tool_index: int | None = None,
        unlink_planner: bool = False,
        origin: Literal["model", "program", "unknown"] | None = None,
        status: Literal[
            "requested",
            "running",
            "completed",
            "failed",
            "cancelled",
            "not_executed",
            "unknown",
        ]
        | None = None,
        effective_instruction: str | None = None,
        model_config: Payload | None = None,
        started_at: datetime | None = None,
        ended_at: datetime | None = None,
        raw_result: Payload | None = None,
        feedback: Payload | None = None,
        before_observation_id: str | None = None,
        after_observation_id: str | None = None,
        source_ids: dict[str, str] | None = None,
        missing: dict[str, MissingInfo | None] | None = None,
    ) -> None:
        """Update a tool call while its task is running.

        A new link appends to the response unless a tool-list index is supplied.
        A corrected trace can explicitly unlink a call and its VLA predictions.
        """
        with self._records_lock:
            self._running_task()
            record = self._tool_calls[tool_call_id]
            if status is not None and status not in {
                "requested",
                "running",
                "completed",
                "failed",
                "cancelled",
                "not_executed",
                "unknown",
            }:
                raise ValueError(f"invalid tool call status: {status!r}")
            planner = None
            if unlink_planner and planner_id is not None:
                raise ValueError(
                    "cannot link and unlink a tool call in the same update"
                )
            if planner_id is not None:
                if record.planner_id is not None and record.planner_id != planner_id:
                    raise ValueError(
                        f"tool call {tool_call_id!r} already belongs to planner "
                        f"{record.planner_id!r}"
                    )
                if record.planner_id is None:
                    planner = self._planners[planner_id]
            self._update_call_record(
                record,
                values={
                    "origin": origin,
                    "status": status,
                    "effective_instruction": effective_instruction,
                    "model_config": model_config,
                    "started_at": started_at,
                    "ended_at": ended_at,
                    "raw_result": raw_result,
                    "feedback": feedback,
                    "before_observation_id": before_observation_id,
                    "after_observation_id": after_observation_id,
                },
                source_ids=source_ids,
                missing=missing,
            )
            if unlink_planner and record.planner_id is not None:
                self._planners[record.planner_id].tool_calls.remove(record)
                record.planner_id = None
            elif planner is not None:
                record.planner_id = planner.planner_id
                if response_tool_index is None:
                    planner.tool_calls.append(record)
                else:
                    planner.tool_calls.insert(response_tool_index, record)
            if planner is not None or unlink_planner:
                for prediction in self._predictions.values():
                    if prediction.tool_call_id == tool_call_id:
                        prediction.planner_id = record.planner_id
            for name in ("before_observation_id", "after_observation_id"):
                if missing and missing.get(name) is not None:
                    setattr(record, name, None)

    @staticmethod
    def _update_call_record(
        record: PlannerRecord | ToolCallRecord,
        *,
        values: dict[str, Any],
        source_ids: dict[str, str] | None,
        missing: dict[str, MissingInfo | None] | None,
    ) -> None:
        """Apply a call update in place while holding the records lock."""
        values = {name: value for name, value in values.items() if value is not None}
        for name in ("response", "model_config", "raw_result", "feedback"):
            if name in values and getattr(record, name) is not None:
                raise ValueError(f"{name} has already been captured")
        values, source_ids, missing = copy.deepcopy(
            (values, source_ids or {}, missing or {})
        )
        for name, value in values.items():
            setattr(record, name, value)
        record.source_ids.update(source_ids)
        for name, reason in missing.items():
            if reason is None:
                record.missing.pop(name, None)
            else:
                record.missing[name] = reason

    # -- task record snapshots ------------------------------------------

    def get_planner(self, planner_id: str) -> PlannerRecord:
        """Return a model call and its tool calls as a snapshot."""
        with self._records_lock:
            return copy.deepcopy(self._planners[planner_id])

    def get_tool_call(self, tool_call_id: str) -> ToolCallRecord:
        """Return a tool call snapshot by ID."""
        with self._records_lock:
            return copy.deepcopy(self._tool_calls[tool_call_id])

    def get_observation(self, observation_id: str) -> ObservationRecord:
        """Return an observation snapshot by ID."""
        with self._records_lock:
            return copy.deepcopy(self._observations[observation_id])

    def get_action(self, action_id: str) -> ActionRecord:
        """Return an executed action snapshot by ID."""
        with self._records_lock:
            return copy.deepcopy(self._actions[action_id])

    def planner_records(self) -> list[PlannerRecord]:
        """Return model call snapshots in registration order."""
        with self._records_lock:
            return copy.deepcopy(list(self._planners.values()))

    def tool_call_records(self) -> list[ToolCallRecord]:
        """Return tool call snapshots in registration order, including unlinked calls."""
        with self._records_lock:
            return copy.deepcopy(list(self._tool_calls.values()))

    def action_records(self) -> list[ActionRecord]:
        """Return executed action snapshots in registration order."""
        with self._records_lock:
            return copy.deepcopy(list(self._actions.values()))

    def prediction_records(self) -> list[PredictionRecord]:
        """Return VLA prediction snapshots in registration order."""
        with self._records_lock:
            return copy.deepcopy(list(self._predictions.values()))

    # -- trajectory storage ---------------------------------------------

    @property
    def trajectory_dir(self) -> Path:
        """Return the current task's trajectory directory."""
        if self._task is None:
            raise RuntimeError("start_task() must run before accessing trajectory_dir")
        return self._output_dir / "trajectories" / self._task.task_id

    def save_trajectory_artifact(
        self,
        value: np.ndarray | bytes,
        *,
        name: str | None = None,
        background: bool = False,
    ) -> ArtifactRef:
        """Store an attachment, optionally deferring its write until task export."""
        root = self.trajectory_dir
        if not isinstance(value, (np.ndarray, bytes)):
            raise TypeError("trajectory artifacts must be numpy arrays or bytes")
        is_bytes = isinstance(value, bytes)
        suffix = ".bin" if is_bytes else ".npy"
        name = self._validate_name(
            name if name is not None else f"capture-{uuid4().hex}{suffix}"
        )
        if Path(name).suffix != suffix:
            raise ValueError(f"trajectory artifact name must end with {suffix}")
        path = f"artifacts/{name}"
        destination = root / path
        writer = self._writer
        fmt = _Format(
            write_item=lambda dst, item: self._write_trajectory_artifact(
                dst, item.value
            )
        )
        with self._artifact_lock:
            writer.discard(destination)
            if background and not writer.closed:
                writer.submit(destination, value, _fmt=fmt)
            else:
                self._write_trajectory_artifact(destination, value)
        return ArtifactRef(
            path=path,
            kind="bytes" if is_bytes else "ndarray",
            dtype=None if is_bytes else str(value.dtype),
            shape=None if is_bytes else value.shape,
        )

    def _write_trajectory_artifact(
        self, destination: Path, value: np.ndarray | bytes
    ) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with self._write_trajectory_file(destination, binary=True) as file:
            if isinstance(value, bytes):
                file.write(value)
            else:
                np.save(file, value, allow_pickle=False)

    def save_planner_trajectory(self) -> Path:
        """Save task, planner, action, and prediction records after end_task().

        Attachment I/O failures are marked as missing in the saved payload.
        Record-file write failures propagate to the caller. Each file is
        replaced after a successful write; the directory is not atomic.

        Returns:
            The output directory's trajectories/<task_id> subdirectory.
        """
        if self._task is None or self._task.status == "running":
            raise RuntimeError("end_task() must finish before saving the trajectory")
        root = self.trajectory_dir
        (root / "artifacts").mkdir(parents=True, exist_ok=True)
        unlinked_tool_calls = [
            call for call in self._tool_calls.values() if call.planner_id is None
        ]
        reserved_paths: set[Path] = set()
        byte_artifacts: dict[str, ArtifactRef] = {}
        attachment_count = 0

        def reserve_artifacts(value: Any) -> None:
            if isinstance(value, ArtifactRef):
                reserved_paths.add((root / value.path).resolve())
            elif is_dataclass(value):
                for item in fields(value):
                    reserve_artifacts(getattr(value, item.name))
            elif isinstance(value, dict):
                for item in value.values():
                    reserve_artifacts(item)
            elif isinstance(value, (list, tuple)):
                for item in value:
                    reserve_artifacts(item)

        reserve_artifacts(self._task)
        for planner in self._planners.values():
            reserve_artifacts(planner)
        reserve_artifacts(unlinked_tool_calls)
        for observation in self._observations.values():
            reserve_artifacts(observation)
        for action in self._actions.values():
            reserve_artifacts(action)
        for prediction in self._predictions.values():
            reserve_artifacts(prediction)

        def encode(
            value: Any,
            *,
            missing: dict[str, MissingInfo] | None = None,
            pointer: str = "",
            inline_array_paths: tuple[str, ...] = (),
            base64_paths: dict[str, str] | None = None,
        ) -> Any:
            nonlocal attachment_count
            if isinstance(value, np.generic):
                value = value.item()
            if isinstance(value, str) and base64_paths and pointer in base64_paths:
                prefix = base64_paths[pointer]
                try:
                    if not value.startswith(prefix):
                        raise ValueError(
                            "Base64 prefix does not match the captured value"
                        )
                    decoded = base64.b64decode(value[len(prefix) :], validate=True)
                except ValueError as exc:
                    missing[pointer] = MissingInfo(
                        "capture_failed", f"{type(exc).__name__}: {exc}"
                    )
                    return None
                reference = encode(decoded, missing=missing, pointer=pointer)
                if reference is not None:
                    reference["base64_prefix"] = prefix
                return reference
            if isinstance(value, np.ndarray) and pointer in inline_array_paths:
                return {
                    "$type": "ndarray",
                    "dtype": str(value.dtype),
                    "shape": list(value.shape),
                    "value": encode(
                        value.tolist(),
                        missing=missing,
                        pointer=pointer,
                        base64_paths=base64_paths,
                    ),
                }
            if isinstance(value, (np.ndarray, bytes)):
                is_bytes = isinstance(value, bytes)
                digest = sha256(value).hexdigest() if is_bytes else None
                if digest is not None and digest in byte_artifacts:
                    return encode(
                        byte_artifacts[digest], missing=missing, pointer=pointer
                    )
                suffix = ".bin" if is_bytes else ".npy"
                while True:
                    attachment_count += 1
                    path = f"artifacts/payload-{attachment_count:06d}{suffix}"
                    destination = root / path
                    if not any(
                        candidate.resolve() in reserved_paths
                        for candidate in (
                            destination,
                            self._temporary_file(destination),
                        )
                    ):
                        break
                try:
                    value = self.save_trajectory_artifact(value, name=destination.name)
                except OSError as exc:
                    if missing is None:
                        raise
                    missing[pointer] = MissingInfo(
                        "capture_failed", f"{type(exc).__name__}: {exc}"
                    )
                    return None
                if digest is not None:
                    byte_artifacts[digest] = value
            if isinstance(value, ArtifactRef):
                try:
                    self._writer.wait(root / value.path)
                except OSError as exc:
                    if missing is None:
                        raise
                    missing[pointer] = MissingInfo("capture_failed", str(exc))
                    return None
            if is_dataclass(value):
                is_payload = isinstance(value, Payload)
                failures = {} if is_payload else None
                data = {
                    item.name: encode(
                        getattr(value, item.name),
                        missing=failures if item.name == "data" else None,
                        inline_array_paths=(
                            value.inline_array_paths
                            if is_payload and item.name == "data"
                            else ()
                        ),
                        base64_paths=(
                            value.base64_paths
                            if is_payload and item.name == "data"
                            else None
                        ),
                    )
                    for item in fields(value)
                    if not (
                        is_payload
                        and item.name in {"inline_array_paths", "base64_paths"}
                    )
                }
                if failures:
                    data["missing"].update(encode(failures))
                    data["completeness"] = "partial"
                if isinstance(value, (ArtifactRef, DataRef)):
                    data["$type"] = (
                        "artifact_ref" if isinstance(value, ArtifactRef) else "data_ref"
                    )
                return data
            if isinstance(value, dict):
                data = {
                    key: encode(
                        item,
                        missing=missing,
                        pointer=f"{pointer}/{key.replace('~', '~0').replace('/', '~1')}",
                        inline_array_paths=inline_array_paths,
                        base64_paths=base64_paths,
                    )
                    for key, item in value.items()
                }
                return {"$type": "dict", "value": data} if "$type" in value else data
            if isinstance(value, (list, tuple)):
                return [
                    encode(
                        item,
                        missing=missing,
                        pointer=f"{pointer}/{index}",
                        inline_array_paths=inline_array_paths,
                        base64_paths=base64_paths,
                    )
                    for index, item in enumerate(value)
                ]
            if isinstance(value, float) and not math.isfinite(value):
                return {"$type": "float", "value": str(value)}
            if isinstance(value, datetime):
                return value.isoformat()
            if isinstance(value, Path):
                return str(value)
            return value

        with self._write_trajectory_file(root / "planners.jsonl") as file:
            for planner in self._planners.values():
                json.dump(encode(planner), file, ensure_ascii=False, allow_nan=False)
                file.write("\n")
        observations: dict[str, Any] = {}
        record_files = [
            ("actions.jsonl", self._actions.values(), ("before", "after")),
            ("predictions.jsonl", self._predictions.values(), ()),
        ]
        if unlinked_tool_calls:
            record_files.append(("unlinked_tool_calls.jsonl", unlinked_tool_calls, ()))
        for filename, records, sides in record_files:
            with self._write_trajectory_file(root / filename) as file:
                for record in records:
                    data = encode(record)
                    for side in sides:
                        observation_id = getattr(record, f"{side}_observation_id")
                        if (
                            observation_id is not None
                            and observation_id not in observations
                        ):
                            observations[observation_id] = encode(
                                self._observations[observation_id]
                            )
                        data[f"{side}_observation"] = (
                            observations[observation_id]
                            if observation_id is not None
                            else None
                        )
                    json.dump(data, file, ensure_ascii=False, allow_nan=False)
                    file.write("\n")
        with self._write_trajectory_file(root / "task.json") as file:
            json.dump(
                {"schema_version": 5, "task": encode(self._task)},
                file,
                ensure_ascii=False,
                allow_nan=False,
                indent=2,
            )
        return root

    @contextmanager
    def _write_trajectory_file(
        self, destination: Path, *, binary: bool = False
    ) -> Generator[IO[Any], None, None]:
        """Replace a trajectory file only after its write succeeds."""
        temporary = self._temporary_file(destination)
        try:
            with temporary.open(
                "wb" if binary else "w", encoding=None if binary else "utf-8"
            ) as file:
                yield file
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)

    # -- legacy lifecycle and counters ----------------------------------

    def reset(self) -> None:
        """Clear legacy tool state, preserving task records and disk artifacts."""
        self._writer.flush()
        self._output_dir.mkdir(parents=True, exist_ok=True)
        self._steps: list[StepRecord] = []
        self._run_artifacts: set[str] = set()
        self._step_open = False

    @property
    def latest_step(self) -> int | None:
        if not self._steps:
            return None
        return self._steps[-1].step_idx

    def latest_record(self) -> StepRecord | None:
        """Return the most recently recorded step (live reference, no copy)."""
        return self._steps[-1] if self._steps else None

    def _resolve_read_step(self, step: int | None) -> int | None:
        if step is None:
            return None
        if step == -1:
            latest = self.latest_step
            if latest is None:
                raise LookupError("no steps available")
            return latest
        if step < 0:
            raise ValueError("step must be -1, None, or nonnegative")
        return step

    # -- generic artifact operations ------------------------------------

    @property
    def store_backend(self) -> StoreBackend:
        """Return the underlying lazy ``StoreBackend``."""
        return self._writer

    def register_format(
        self,
        suffix: str,
        *,
        encode: Callable[[Any], bytes] | None = None,
        decode: Callable[[bytes], Any] | None = None,
        write: Callable[[Path, Any], None] | None = None,
        read: Callable[[Path], Any] | None = None,
    ) -> None:
        """Register a custom file format using either ``encode`` or ``write``."""
        key = _normalize_suffix(suffix)
        fmt = build_format(encode=encode, decode=decode, write=write, read=read)
        with self._artifact_lock:
            self._formats[key] = fmt
            self._writer.register(
                key, encode=encode, decode=decode, write=write, read=read
            )

    def _builtin_format(
        self, suffix: str, value: Any, *, fps: int = 20
    ) -> _Format | None:
        if suffix == ".png":

            def enc_png(v: Any) -> bytes:
                return imageio.imwrite(
                    "<bytes>", np.asarray(v, dtype=np.uint8), format="PNG"
                )

            return _Format(
                write_item=lambda p, item: self._write_artifact(
                    p, item.encode_bytes(enc_png), pre_encoded=True
                ),
                snapshot=lambda v: np.asarray(v, dtype=np.uint8).copy(),
                read_pending_bytes=lambda item: item.encode_bytes(enc_png),
            )
        if suffix in {".jpg", ".jpeg"}:

            def enc_jpg(v: Any) -> bytes:
                return imageio.imwrite(
                    "<bytes>", np.asarray(v, dtype=np.uint8), format="JPEG"
                )

            return _Format(
                write_item=lambda p, item: self._write_artifact(
                    p, item.encode_bytes(enc_jpg), pre_encoded=True
                ),
                snapshot=lambda v: np.asarray(v, dtype=np.uint8).copy(),
                read_pending_bytes=lambda item: item.encode_bytes(enc_jpg),
            )
        if suffix == ".mp4":
            return _Format(
                write_item=lambda p, item: self._write_artifact(p, item.value, fps=fps),
                snapshot=lambda v: (
                    bytes(v)
                    if isinstance(v, (bytes, bytearray, memoryview))
                    else tuple(np.asarray(frame).copy() for frame in v)
                ),
                size=_estimate_size,
                read_pending=lambda item: (
                    item.value if isinstance(item.value, bytes) else WAIT_FOR_DISK
                ),
                read_pending_bytes=lambda item: (
                    item.value if isinstance(item.value, bytes) else None
                ),
            )
        if suffix == ".bin":
            return _Format(
                write_item=lambda p, item: self._write_artifact(p, item.value, fps=fps),
                snapshot=bytes,
                read_pending_bytes=lambda item: item.value,
            )
        if suffix in {".npy", ".npz"}:
            if np.asarray(value).dtype.hasobject:
                return None
            return _Format(
                write_item=lambda p, item: self._write_artifact(
                    p, item.materialize(), fps=fps
                ),
                snapshot=lambda v: np.asarray(v).copy(),
            )
        return None

    def _artifact_names(self, step: int | None) -> set[str]:
        return self._run_artifacts if step is None else self._record_for(step).artifacts

    def close_artifacts(self) -> None:
        """Drain queued background writes after tool admission has stopped."""
        self._writer.close()

    def artifact_write_failures(self) -> dict[str, str]:
        """Return background write errors keyed by their destination path."""
        return self._writer.failures()

    def save(
        self,
        name: str,
        value: Any,
        *,
        step: int | None = -1,
        transform: Callable[[Any], Any] | None = None,
        **options: Any,
    ) -> str | None:
        """Persist ``value`` under ``name`` and return its base name.

        Images (PNG/JPEG), numeric arrays (NPY/NPZ), videos (MP4), raw binary
        (BIN), and registered custom formats write asynchronously through
        :class:`StoreBackend` while open. Small metadata files (JSON/JSONL/text)
        and post-close saves write synchronously.
        """
        fps = int(options.get("fps", 20))
        suffix = Path(self._validate_name(name)).suffix.lower()
        with self._artifact_lock:
            custom_fmt = self._formats.get(suffix)
        if custom_fmt is None and transform is not None:
            if suffix not in {".npy", ".npz"}:
                raise ValueError("artifact transforms require an NPY or NPZ name")
            value = np.asarray(value)
            if value.dtype.hasobject:
                raise TypeError("artifact transforms require a numeric snapshot")
        fmt = custom_fmt or self._builtin_format(suffix, value, fps=fps)

        with self._artifact_lock:
            step = self._resolve_read_step(step)
            destination = self._artifact_file(name, step)
            artifacts = self._artifact_names(step)
            self._writer.discard(destination)
            if fmt is not None and not self._writer.closed:
                try:
                    self._writer.submit(
                        destination, value, transform=transform, _fmt=fmt
                    )
                except Exception as exc:
                    logger.warning("failed to save artifact %s: %s", name, exc)
                    return None
            else:
                try:
                    if custom_fmt is not None:
                        custom_fmt.write_item(
                            destination,
                            PendingItem(
                                custom_fmt.snapshot(value),
                                fmt=custom_fmt,
                                transform=transform,
                            ),
                        )
                    else:
                        output = transform(value) if transform else value
                        self._write_artifact(destination, output, fps=fps)
                except Exception as exc:
                    logger.warning("failed to save artifact %s: %s", name, exc)
                    return None
            artifacts.add(name)
            if not self._step_open:
                self._write_manifest()
        return name

    def _write_artifact(
        self,
        destination: Path,
        value: Any,
        *,
        fps: int = 20,
        pre_encoded: bool = False,
    ) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = self._temporary_file(destination)
        suffix = destination.suffix.lower()
        try:
            if pre_encoded:
                temporary.write_bytes(value)
            elif suffix in _IMAGE_SUFFIXES:
                imageio.imwrite(temporary, np.asarray(value, dtype=np.uint8))
            elif suffix == ".npy":
                np.save(temporary, np.asarray(value))
            elif suffix == ".npz":
                np.savez_compressed(temporary, array=np.asarray(value))
            elif suffix == ".json":
                with temporary.open("w") as file:
                    json.dump(value, file, indent=2, default=_json_default)
            elif suffix == ".jsonl":
                with temporary.open("w") as file:
                    if isinstance(value, str):
                        file.write(value)
                    else:
                        for item in value:
                            file.write(json.dumps(item, default=_json_default) + "\n")
            elif suffix == ".mp4" and not isinstance(
                value, (bytes, bytearray, memoryview)
            ):
                # Avoid imageio-ffmpeg preexec_fn fork() deadlock from worker threads (imageio-ffmpeg#58).
                os.environ.setdefault("IMAGEIO_FFMPEG_NO_PREVENT_SIGINT", "1")
                imageio.mimwrite(temporary, list(value), fps=int(fps), codec="libx264")
            elif suffix in _TEXT_SUFFIXES:
                temporary.write_text(str(value))
            else:
                temporary.write_bytes(bytes(value))
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)

    def load(self, name: str, *, step: int | None = -1) -> Any:
        """Load an artifact; ``step=-1`` selects the latest recorded step."""
        resolved_step = self._resolve_read_step(step)
        source = self._artifact_file(name, resolved_step)
        suffix = source.suffix.lower()
        pending = self._writer.pending(source)
        if pending is not None:
            value = pending.read()
            if value is not WAIT_FOR_DISK:
                return value
            self._writer.wait(source)
        custom_fmt = self._formats.get(suffix)
        if custom_fmt is not None and custom_fmt.read_disk is not None:
            return custom_fmt.read_disk(source)
        if suffix in _IMAGE_SUFFIXES:
            return imageio.imread(source)
        if suffix == ".npy":
            return np.load(source)
        if suffix == ".npz":
            with np.load(source) as archive:
                return archive["array"]
        if suffix == ".json":
            with source.open() as file:
                return json.load(file)
        if suffix == ".jsonl":
            with source.open() as file:
                return [json.loads(line) for line in file if line.strip()]
        if suffix in _TEXT_SUFFIXES:
            return source.read_text()
        return source.read_bytes()

    def load_bytes(self, name: str, *, step: int | None = -1) -> bytes:
        source = self.artifact_path(name, step=step)
        pending = self._writer.pending(source)
        if pending is not None:
            try:
                data = pending.read_bytes()
            except Exception as exc:
                raise FileNotFoundError(f"could not encode {source}: {exc}") from exc
            if data is not None:
                return data
            self._writer.wait(source)
        return source.read_bytes()

    def wait_artifact(self, name: str, *, step: int | None = -1) -> Path:
        """Wait for a file-based consumer to be able to open an artifact."""
        source = self.artifact_path(name, step=step)
        self._writer.wait(source)
        if not source.is_file():
            raise FileNotFoundError(source)
        return source

    def iter_recorded_images(
        self, record: StepRecord, cameras: Iterable[tuple[str, str]]
    ) -> Iterator[tuple[str, str, bytes]]:
        """Yield (camera, artifact, bytes) in caller order, skipping absent or pruned images."""
        for camera, artifact in cameras:
            if artifact not in record.artifacts:
                continue
            try:
                image = self.load_bytes(artifact, step=record.step_idx)
            except FileNotFoundError:
                continue
            yield camera, artifact, image

    def artifact_path(self, name: str, *, step: int | None = -1) -> Path:
        """Return the canonical filesystem path for an artifact."""
        resolved_step = self._resolve_read_step(step)
        return self._artifact_file(name, resolved_step)

    def exists(self, name: str, *, step: int | None = -1) -> bool:
        try:
            resolved_step = self._resolve_read_step(step)
            path = self._artifact_file(name, resolved_step)
            if self._writer.pending(path) is not None:
                return True
        except (LookupError, FileNotFoundError):
            return False
        return path.exists()

    def prune_artifacts(
        self, names: tuple[str, ...], *, step: int, keep_last: int
    ) -> None:
        """Remove named files for the step leaving the retention window.

        Call for each new step. Step records retain the names of the artifacts
        originally captured, including files that have since been pruned.
        """
        old = step - keep_last
        if old < 0:
            return
        for name in names:
            path = self._artifact_file(name, old)
            try:
                self._remove_artifact(path)
            except OSError as exc:
                logger.warning(
                    "failed to prune artifact %s at step %d: %s", name, old, exc
                )

    def _remove_artifact(self, path: Path) -> None:
        self._writer.discard(path)
        path.unlink(missing_ok=True)

    # -- step records ----------------------------------------------------

    @contextmanager
    def record_step(
        self,
        *,
        state: dict[str, Any],
        terminated: bool = False,
        truncated: bool = False,
        command: dict | None = None,
        result: dict | None = None,
        elapsed_s: float | None = None,
        extras: dict[str, Any] | None = None,
    ) -> Generator[int, None, None]:
        """Append a new step record and yield its index.

        The step is committed to the trace immediately, so any subsequent
        :meth:`save` without an explicit ``step`` attaches to it. If the block
        raises, the step and any artifacts written to it are rolled back.
        """
        if self._step_open:
            raise RuntimeError("a step record is already open")
        record = StepRecord(
            step_idx=len(self._steps),
            state=copy.deepcopy(state),
            terminated=terminated,
            truncated=truncated,
            command=copy.deepcopy(command),
            result=copy.deepcopy(result),
            elapsed_s=elapsed_s,
            extras=copy.deepcopy(extras or {}),
        )
        self._steps.append(record)
        self._step_open = True
        try:
            yield record.step_idx
        except BaseException as e:
            for name in record.artifacts:
                try:
                    self._remove_artifact(self._artifact_file(name, record.step_idx))
                except OSError as cleanup_error:
                    logger.warning(
                        "failed to remove artifact %s from discarded step %d: %s",
                        name,
                        record.step_idx,
                        cleanup_error,
                    )
            if self._steps and self._steps[-1] is record:
                self._steps.pop()
            logger.warning(
                "step %d is discarded due to exception during record: %s",
                record.step_idx,
                e,
            )
            if not isinstance(e, Exception):
                raise
            raise RuntimeError(f"failed to record step {record.step_idx}: {e}") from e
        finally:
            self._step_open = False
            self._write_manifest()

    def get(self, step: int = -1) -> StepRecord:
        resolved_step = self._resolve_read_step(step)
        if resolved_step is None:
            raise ValueError(f"step {step} must be -1 or nonnegative")
        with self._artifact_lock:
            return copy.deepcopy(self._record_for(resolved_step))

    def records(self) -> list[StepRecord]:
        return copy.deepcopy(self._steps)
