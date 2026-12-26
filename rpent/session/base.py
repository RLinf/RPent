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
import shutil
import threading
from collections.abc import Callable, Generator, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, fields, is_dataclass
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from typing import IO, Any, Literal
from uuid import uuid4

import numpy as np

from rpent.session.artifacts import ArtifactStore, _ArtifactWriteError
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
from rpent.utils.logging import get_logger

logger = get_logger("env_state")

_MANIFEST_NAME = "states.json"


def _json_default(value: Any) -> Any:
    """Encode legacy step metadata for the mutable manifest only."""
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
        self._output_dir.mkdir(parents=True, exist_ok=True)
        self._artifact_lock = threading.RLock()
        self._artifacts = ArtifactStore(128 * 1024**2)
        self._records_lock = threading.Lock()
        self._task: TaskRecord | None = None
        self._planners: dict[str, PlannerRecord] = {}
        self._tool_calls: dict[str, ToolCallRecord] = {}
        self._observations: dict[str, ObservationRecord] = {}
        self._actions: dict[str, ActionRecord] = {}
        self._predictions: dict[str, PredictionRecord] = {}
        self._id_counters = dict.fromkeys(("P", "T", "O", "A", "V"), 0)
        self._steps: list[StepRecord] = []
        self._run_artifacts: set[str] = set()
        self._step_open = False
        self._open_step_failed_artifacts: set[str] = set()
        self._exported_byte_artifacts: dict[str, ArtifactRef] = {}
        self._pruned_artifacts: list[dict[str, Any]] = []
        self._trajectory_export_seq = 0

    # -- private file resolution -----------------------------------------

    def _validate_name(self, name: str) -> str:
        if not isinstance(name, str) or not name:
            raise ValueError("artifact name must be a non-empty string")
        path = Path(name)
        if path.name != name or path.is_absolute() or name in {".", ".."}:
            raise ValueError(f"artifact name must be a base filename: {name!r}")
        if name.lower() in {_MANIFEST_NAME, "_history"}:
            raise ValueError(f"{name!r} is reserved")
        suffix = path.suffix.lower()
        if not self._artifacts.is_supported_suffix(suffix):
            raise ValueError(f"unsupported artifact suffix: {path.suffix or '<none>'}")
        return name

    def _artifact_file(self, name: str, step: int | None) -> Path:
        if step is None:
            return self._output_dir / name
        if step < 0:
            raise ValueError("artifact writes require a nonnegative step")
        artifact = Path(name)
        return self._output_dir / name / f"{step:02d}{artifact.suffix}"

    def _archive_dir(self, name: str, step: int | None) -> Path:
        history = self._output_dir / "_history" / "revisions"
        if step is None:
            return history / "run"
        return history / "steps" / f"{step:02d}" / name

    def _allocate_history_dir(self, kind: str, prefix: str, suffix: str = "") -> Path:
        parent = self._output_dir / "_history" / kind
        parent.mkdir(parents=True, exist_ok=True)
        seq = 1
        while True:
            candidate = parent / f"{prefix}{seq:04d}{suffix}"
            try:
                candidate.mkdir(exist_ok=False)
                return candidate
            except FileExistsError:
                if not parent.is_dir():
                    raise
                seq += 1

    def _move_to_archive(self, source: Path, destination: Path) -> None:
        """Best-effort atomic-ish move into history without masking errors."""
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            if source.is_dir():
                shutil.move(str(source), str(destination))
                return
            try:
                os.link(source, destination)
            except OSError:
                shutil.copy2(source, destination)
            source.unlink()
        except OSError as exc:
            logger.warning("failed to move %s to %s: %s", source, destination, exc)

    def _manifest_file(self) -> Path:
        return self._output_dir / _MANIFEST_NAME

    def _temporary_file(self, destination: Path) -> Path:
        return destination.with_name(
            f".{destination.name}.{os.getpid()}.{uuid4().hex}.tmp"
        )

    def _record_for(self, step: int) -> StepRecord:
        """Return the live step record at ``step`` for in-place updates."""
        if 0 <= step < len(self._steps):
            return self._steps[step]
        raise KeyError(f"step {step} not present in state trace")

    # -- manifest --------------------------------------------------------

    def _write_manifest(self) -> None:
        manifest = {
            "run_artifacts": sorted(self._run_artifacts),
            "steps": [record.to_blob() for record in self._steps],
        }
        if self._pruned_artifacts:
            manifest["pruned_artifacts"] = list(self._pruned_artifacts)
        with self._write_trajectory_file(self._manifest_file()) as file:
            json.dump(manifest, file, indent=2, default=_json_default)

    # -- task lifecycle -------------------------------------------------

    def start_task(self, *, instruction: str, config: Payload) -> str:
        """Start this store's single task and return its ID.

        A new task needs a new EnvState; task records are never cleared.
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
        """Store a write-once attachment shared with the artifact store.

        Suffix matching is case-insensitive.
        """
        root = self.trajectory_dir
        if not isinstance(value, (np.ndarray, bytes)):
            raise TypeError("trajectory artifacts must be numpy arrays or bytes")
        is_bytes = isinstance(value, bytes)
        suffix = ".bin" if is_bytes else ".npy"
        name = self._validate_name(
            name if name is not None else f"capture-{uuid4().hex}{suffix}"
        )
        if Path(name).suffix.lower() != suffix:
            raise ValueError(f"trajectory artifact name must end with {suffix}")
        path = f"artifacts/{name}"
        destination = root / path
        kind = "bytes" if is_bytes else "ndarray"
        dtype = None if is_bytes else str(value.dtype)
        shape = None if is_bytes else value.shape
        try:
            self._artifacts.write(
                destination,
                value,
                on_conflict="error",
                background=background,
            )
        except _ArtifactWriteError as err:
            raise err.cause from None
        return ArtifactRef(path=path, kind=kind, dtype=dtype, shape=shape)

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
        byte_artifacts = self._exported_byte_artifacts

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
                    existing = byte_artifacts[digest]
                    if self._artifacts.exists(root / existing.path):
                        return encode(existing, missing=missing, pointer=pointer)
                    byte_artifacts.pop(digest, None)
                suffix = ".bin" if is_bytes else ".npy"
                try:
                    while True:
                        with self._artifact_lock:
                            self._trajectory_export_seq += 1
                            export_seq = self._trajectory_export_seq
                        path = f"artifacts/payload-{export_seq:06d}{suffix}"
                        destination = root / path
                        if destination.resolve() in reserved_paths:
                            continue
                        try:
                            value = self.save_trajectory_artifact(
                                value, name=destination.name
                            )
                        except FileExistsError:
                            if not destination.parent.is_dir():
                                raise
                            continue
                        break
                except (OSError, ValueError) as exc:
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
                    self._artifacts.wait(root / value.path)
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
        self, destination: Path
    ) -> Generator[IO[str], None, None]:
        """Replace a mutable trajectory index file only after a successful write."""
        temporary = self._temporary_file(destination)
        try:
            descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
            try:
                file = os.fdopen(descriptor, "w", encoding="utf-8", newline="")
            except BaseException:
                os.close(descriptor)
                raise
            with file:
                yield file
                file.flush()
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)

    # -- history and session lifecycle ----------------------------------

    def _archive_epoch(self, epoch_dir: Path) -> None:
        """Move all live state into the epoch archive (best-effort, no deletion)."""
        manifest = self._manifest_file()
        if manifest.is_file():
            self._move_to_archive(manifest, epoch_dir / _MANIFEST_NAME)
        for name in sorted(self._run_artifacts):
            source = self._output_dir / name
            if source.exists():
                self._move_to_archive(source, epoch_dir / name)
        step_names = sorted(
            {name for record in self._steps for name in record.artifacts}
        )
        for name in step_names:
            source = self._output_dir / name
            if source.is_dir():
                self._move_to_archive(source, epoch_dir / name)

    def reset(self) -> None:
        """Archive the current epoch and reset all per-episode state.

        Flushes pending writes, then moves the live manifest, run-level
        artifacts, and every step artifact directory into a fresh
        ``_history/epochs/epoch_XXXX`` directory so the epoch archive is a
        self-contained snapshot. Episode state (steps, run artifacts, prune
        records, open-step failures) and the artifact store's active state
        (clean cache and active write failures) are cleared afterwards.
        Existing files are archived, never deleted.
        """
        self._artifacts.flush()
        with self._artifact_lock:
            if self._steps or self._run_artifacts:
                epoch_dir = self._allocate_history_dir("epochs", "epoch_")
                self._archive_epoch(epoch_dir)
                self._steps.clear()
                self._run_artifacts.clear()
                self._write_manifest()
            self._pruned_artifacts.clear()
            self._step_open = False
            self._open_step_failed_artifacts.clear()
        self._artifacts.reset_active_state()

    def register_format(
        self,
        suffix: str,
        *,
        codec: Any = None,
        encode: Callable[[Any], bytes] | None = None,
        decode: Callable[[bytes], Any] | None = None,
        write: Callable[[Path, Any], None] | None = None,
        read: Callable[[Path], Any] | None = None,
        cacheable: bool = True,
    ) -> None:
        """Register a lossless artifact codec or paired callbacks."""
        self._artifacts.register_codec(
            suffix,
            codec=codec,
            encode=encode,
            decode=decode,
            write=write,
            read=read,
            cacheable=cacheable,
        )

    # -- legacy lifecycle and counters ----------------------------------

    @property
    def latest_step(self) -> int | None:
        with self._artifact_lock:
            if not self._steps:
                return None
            return self._steps[-1].step_idx

    def latest_record(self) -> StepRecord | None:
        """Return the most recently recorded step (live reference, no copy)."""
        with self._artifact_lock:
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

    def _artifact_names(self, step: int | None) -> set[str]:
        with self._artifact_lock:
            return (
                self._run_artifacts
                if step is None
                else self._record_for(step).artifacts
            )

    def close_artifacts(self) -> None:
        """Drain queued background writes after tool admission has stopped."""
        self._artifacts.close()

    def artifact_write_failures(self) -> dict[str, str]:
        """Return artifact write errors keyed by their destination path."""
        return self._artifacts.failures()

    def save(self, name: str, value: Any, *, step: int | None = -1) -> str | None:
        """Persist ``value`` under ``name`` and return its base name.

        PNG, NPY/NPZ, and BIN writes run asynchronously while the store is open;
        strict JSON/JSONL/text writes and post-close writes run synchronously.
        Write failures return ``None`` after logging and recording the failure.
        Rewriting an existing artifact archives the previous file first.
        """
        name = self._validate_name(name)
        with self._artifact_lock:
            resolved_step = self._resolve_read_step(step)
            destination = self._artifact_file(name, resolved_step)
            archive_dir = self._archive_dir(name, resolved_step)
            artifacts = self._artifact_names(resolved_step)
        try:
            self._artifacts.write(
                destination,
                value,
                on_conflict="archive",
                archive_dir=archive_dir,
            )
        except _ArtifactWriteError:
            with self._artifact_lock:
                if (
                    self._step_open
                    and self._steps
                    and resolved_step == self._steps[-1].step_idx
                ):
                    self._open_step_failed_artifacts.add(name)
            return None
        with self._artifact_lock:
            artifacts.add(name)
            if (
                self._step_open
                and self._steps
                and resolved_step == self._steps[-1].step_idx
            ):
                self._open_step_failed_artifacts.discard(name)
            if not self._step_open:
                self._write_manifest()
        return name

    def record_artifact_failure(
        self, name: str, error: BaseException, *, step: int = -1
    ) -> None:
        """Record a failure that happened before an artifact could be saved."""
        name = self._validate_name(name)
        with self._artifact_lock:
            resolved_step = self._resolve_read_step(step)
            path = self._artifact_file(name, resolved_step)
            if (
                self._step_open
                and self._steps
                and resolved_step == self._steps[-1].step_idx
            ):
                self._open_step_failed_artifacts.add(name)
        self._artifacts.record_failure(path, error)

    def prune_artifacts(
        self, names: Iterable[str], *, step: int, keep_last: int
    ) -> None:
        """Remove artifacts older than the last ``keep_last`` steps in ``step``."""
        if keep_last <= 0:
            return
        old = step - keep_last
        if old < 0:
            return
        pruned = False
        for raw_name in names:
            name = self._validate_name(raw_name)
            with self._artifact_lock:
                path = self._artifact_file(name, old)
            try:
                discarded = self._artifacts.discard(path)
            except Exception as exc:
                logger.warning("failed to discard artifact %s: %s", path, exc)
                continue
            if not (discarded or path.is_file()):
                continue
            try:
                path.unlink(missing_ok=True)
            except OSError as exc:
                logger.warning("failed to prune artifact %s: %s", path, exc)
                continue
            with self._artifact_lock:
                self._pruned_artifacts.append({"step": old, "name": name})
            pruned = True
        if pruned:
            with self._artifact_lock:
                if not self._step_open:
                    self._write_manifest()

    def load(self, name: str, *, step: int | None = -1) -> Any:
        """Load an artifact; ``step=-1`` selects the latest recorded step."""
        name = self._validate_name(name)
        with self._artifact_lock:
            resolved_step = self._resolve_read_step(step)
            source = self._artifact_file(name, resolved_step)
        return self._artifacts.read(source)

    def load_bytes(self, name: str, *, step: int | None = -1) -> bytes:
        name = self._validate_name(name)
        with self._artifact_lock:
            resolved_step = self._resolve_read_step(step)
            source = self._artifact_file(name, resolved_step)
        return self._artifacts.read_bytes(source)

    def wait_artifact(self, name: str, *, step: int | None = -1) -> Path:
        """Wait for a file-based consumer to be able to open an artifact."""
        name = self._validate_name(name)
        with self._artifact_lock:
            resolved_step = self._resolve_read_step(step)
            source = self._artifact_file(name, resolved_step)
        return self._artifacts.wait(source)

    def iter_recorded_images(
        self, record: StepRecord, cameras: Iterable[tuple[str, str]]
    ) -> Iterator[tuple[str, str, bytes]]:
        """Yield (camera, artifact, bytes) in caller order, skipping absent or failed images."""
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
        name = self._validate_name(name)
        with self._artifact_lock:
            resolved_step = self._resolve_read_step(step)
            return self._artifact_file(name, resolved_step)

    def exists(self, name: str, *, step: int | None = -1) -> bool:
        name = self._validate_name(name)
        try:
            with self._artifact_lock:
                resolved_step = self._resolve_read_step(step)
                path = self._artifact_file(name, resolved_step)
        except LookupError:
            return False
        return self._artifacts.exists(path)

    # -- step records ----------------------------------------------------

    @staticmethod
    def _remove_orphan(path: Path) -> None:
        """Remove an aborted-step file that could not be archived.

        Leaving residue on the canonical step path would let the next step
        reuse the index and read stale data, so removal is mandatory.
        """
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("failed to remove orphaned artifact %s: %s", path, exc)
        else:
            logger.warning("removed orphaned aborted artifact %s", path)

    def _rollback_aborted_step(
        self, names: list[str], failed_names: list[str], idx: int
    ) -> None:
        """Roll back a failed step's artifacts without blocking or masking.

        Queued items are cancelled via ``discard`` (never forced to disk),
        already-committed files move to ``_history/aborted_steps`` for audit,
        and any file that cannot be archived is unlinked from the canonical
        path. Cleanup errors are logged but never replace the original
        business exception.
        """
        aborted_dir: Path | None = None

        def ensure_aborted_dir() -> Path:
            nonlocal aborted_dir
            if aborted_dir is None:
                aborted_dir = self._allocate_history_dir(
                    "aborted_steps",
                    "aborted_",
                    f"_step_{idx:02d}",
                )
            return aborted_dir

        for name in names:
            path = self._artifact_file(name, idx)
            try:
                self._artifacts.discard(path)
                if not path.is_file():
                    continue
                try:
                    aborted_path = ensure_aborted_dir() / name
                except OSError as exc:
                    logger.warning(
                        "failed to create aborted step dir for %s: %s", name, exc
                    )
                    self._remove_orphan(path)
                else:
                    self._move_to_archive(path, aborted_path)
                    if path.exists():
                        self._remove_orphan(path)
            except Exception as exc:
                logger.warning("failed to roll back aborted artifact %s: %s", path, exc)
        for name in set(failed_names) - set(names):
            path = self._artifact_file(name, idx)
            try:
                self._artifacts.discard(path)
            except Exception as exc:
                logger.warning("failed to discard failed artifact %s: %s", path, exc)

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
        raises, the logical step is rolled back (the next successful step reuses
        the same logical index) and its artifacts move to
        ``_history/aborted_steps`` for audit.
        """
        with self._artifact_lock:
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
            logger.warning(
                "step %d is discarded due to exception during record: %s",
                record.step_idx,
                e,
            )
            with self._artifact_lock:
                names = list(record.artifacts)
                failed_names = list(self._open_step_failed_artifacts)
                idx = record.step_idx
                if self._steps and self._steps[-1] is record:
                    self._steps.pop()
            self._rollback_aborted_step(names, failed_names, idx)
            if not isinstance(e, Exception):
                raise
            raise RuntimeError(f"failed to record step {idx}: {e}") from e
        finally:
            with self._artifact_lock:
                self._step_open = False
                self._open_step_failed_artifacts.clear()
                try:
                    self._write_manifest()
                except OSError as exc:
                    logger.warning(
                        "failed to write manifest after record_step: %s", exc
                    )

    def get(self, step: int = -1) -> StepRecord:
        with self._artifact_lock:
            resolved_step = self._resolve_read_step(step)
            if resolved_step is None:
                raise ValueError(f"step {step} must be -1 or nonnegative")
            return copy.deepcopy(self._record_for(resolved_step))

    def records(self) -> list[StepRecord]:
        with self._artifact_lock:
            return copy.deepcopy(self._steps)
