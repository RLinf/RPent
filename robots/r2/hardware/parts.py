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

"""Lightweight connection and robot-part contracts for the self-contained R2 driver."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, is_dataclass
from enum import Enum
from importlib import import_module
from typing import Any, ClassVar, cast

import numpy as np

from robots.r2.hardware.motion import MotionProfile
from rpent.utils.logging import get_logger

Features = dict[str, dict[str, Any]]
Observation = dict[str, Any]
Action = dict[str, Any]


class FaultLevel(str, Enum):
    """Severity and recoverability of a hardware condition."""

    OK = "ok"
    MODE_DROP = "mode_drop"
    RECOVERABLE_FAULT = "recoverable_fault"
    UNRECOVERABLE_FAULT = "unrecoverable_fault"


@dataclass
class CommandBatch:
    """Outcome of one ``batch_commands()`` scope, set when the scope exits."""

    ok: bool = True


@dataclass(frozen=True)
class HealthStatus:
    """Structured hardware health and fault diagnosis for an R2 connection."""

    healthy: bool = True
    level: FaultLevel = FaultLevel.OK
    error_code: int = 0
    error_message: str = ""
    fault_parts: tuple[str, ...] = ()
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def recoverable(self) -> bool:
        """Whether ``clear_errors`` can clear this condition."""
        return self.level in (
            FaultLevel.OK,
            FaultLevel.MODE_DROP,
            FaultLevel.RECOVERABLE_FAULT,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dictionary representation of this health status."""
        return {
            "healthy": self.healthy,
            "level": self.level.value,
            "recoverable": self.recoverable,
            "error_code": self.error_code,
            "error_message": self.error_message,
            "fault_parts": list(self.fault_parts),
            "details": dict(self.details),
        }


class Connection(ABC):
    """Local hardware connection managing lifecycle, batching, and fault recovery."""

    _device: Any = None
    _state_snapshot: list[Any] | None = None
    _owner: Connection | None = None
    _beneath: dict[str, RobotPart] | None = None

    enable_fault_recovery: bool = True
    max_recovery_attempts: int = 3
    recovery_cooldown_window: float = 10.0

    _cached_health: HealthStatus | None = None
    _pre_command_checked: bool = False
    _holding_after_recovery: bool = False
    _recovery_timestamps: list[float] | None = None
    _last_recovery_event: dict[str, Any] | None = None
    _motion_profile: MotionProfile | None = None
    _command_batch_depth: int = 0

    SDK: ClassVar[str | None] = None

    def _open(self) -> Any:
        """Open the hardware and return its vendor handle."""
        raise NotImplementedError(
            f"{type(self).__name__} must implement _open() to connect hardware."
        )

    def _release(self, device: Any) -> None:
        """Release the handle returned by ``_open``."""

    def _opened(self) -> None:
        """Run category-level setup after the device opens."""

    def _closing(self) -> None:
        """Undo ``_opened``, while the device is still open."""

    @property
    def is_connected(self) -> bool:
        """Whether this part or its owning connection is open."""
        if self._owner is not None:
            return self._owner.is_connected
        return self._device is not None

    @property
    def owner(self) -> Connection:
        """Return the connection responsible for this part's lifecycle."""
        return self._owner.owner if self._owner is not None else self

    def connect(self) -> None:
        """Open this local hardware connection. Repeated calls are ignored."""
        if self._owner is not None:
            self._owner.connect()
            return
        if self._device is not None:
            return
        device = self._open()
        self._device = self if device is None else device
        try:
            self._opened()
        except BaseException:
            try:
                self._release(self._device)
            finally:
                self._device = None
            raise

    def disconnect(self) -> None:
        """Close this connection cleanly. Repeated calls are ignored."""
        if self._owner is not None:
            return
        device = self._device
        if device is None:
            return
        try:
            try:
                self._closing()
            finally:
                self._release(device)
        finally:
            self._device = None

    def reset(self) -> None:
        """Reset this connection when it has resettable state."""

    def report_health(self, status: HealthStatus | None) -> None:
        """Record the latest hardware health snapshot in memory."""
        if self._owner is not None:
            self._owner.report_health(status)
            return
        self._cached_health = status

    def _inspect_state_health(self, state: Any) -> HealthStatus | None:
        """Extract health status from a hardware state reading when piggybacked."""
        del state
        return None

    def _has_active_fault(self) -> bool:
        if self._owner is not None:
            return self._owner._has_active_fault()
        return self._cached_health is not None and not self._cached_health.healthy

    def _check_and_recover(self, trigger: str = "pre_command") -> HealthStatus | None:
        if self._owner is not None:
            return self._owner._check_and_recover(trigger)
        if self._pre_command_checked:
            return None
        if self.enable_fault_recovery and self._has_active_fault():
            return self.recover(trigger=trigger)
        return None

    def diagnose(self) -> HealthStatus:
        """Return a structured health and fault diagnosis for this connection."""
        if self._owner is not None:
            return self._owner.diagnose()
        if not self.is_connected:
            return HealthStatus(
                healthy=False,
                level=FaultLevel.UNRECOVERABLE_FAULT,
                error_message=f"{type(self).__name__} is not connected.",
            )
        if self._cached_health is not None:
            return self._cached_health
        return HealthStatus()

    def clear_errors(self) -> Any:
        """Clear a latched fault so this connection accepts commands again."""
        if self._owner is not None:
            return self._owner.clear_errors()
        return True

    def _recover_mode(self) -> Any:
        if self._owner is not None:
            return self._owner._recover_mode()
        self.clear_errors()
        return "clear_errors"

    def configure_fault_recovery(
        self,
        *,
        enable_fault_recovery: bool | None = None,
        max_recovery_attempts: int | None = None,
        recovery_cooldown_window: float | None = None,
    ) -> None:
        """Configure automatic fault-recovery switches and circuit-breaker limits."""
        if self._owner is not None:
            self._owner.configure_fault_recovery(
                enable_fault_recovery=enable_fault_recovery,
                max_recovery_attempts=max_recovery_attempts,
                recovery_cooldown_window=recovery_cooldown_window,
            )
            return
        if enable_fault_recovery is not None:
            self.enable_fault_recovery = bool(enable_fault_recovery)
        if max_recovery_attempts is not None:
            attempts = int(max_recovery_attempts)
            if attempts < 1:
                raise ValueError(
                    f"max_recovery_attempts must be >= 1, got {attempts!r}."
                )
            self.max_recovery_attempts = attempts
        if recovery_cooldown_window is not None:
            window = float(recovery_cooldown_window)
            if window <= 0.0:
                raise ValueError(
                    f"recovery_cooldown_window must be > 0, got {window!r}."
                )
            self.recovery_cooldown_window = window

    def recover(self, trigger: str = "manual") -> HealthStatus:
        """Diagnose and execute tiered recovery under the cooldown circuit breaker."""
        if self._owner is not None:
            return self._owner.recover(trigger=trigger)
        status = self.diagnose()
        if status.healthy:
            return status

        logger = get_logger("r2")
        cls_name = type(self).__name__
        if status.level == FaultLevel.UNRECOVERABLE_FAULT:
            msg = f"Unrecoverable {cls_name} hardware fault ({trigger}): {status.error_message}"
            logger.error(msg)
            raise RuntimeError(msg)

        now = time.monotonic()
        if self._recovery_timestamps is None:
            self._recovery_timestamps = []
        self._recovery_timestamps = [
            t
            for t in self._recovery_timestamps
            if (now - t) <= self.recovery_cooldown_window
        ]
        if len(self._recovery_timestamps) >= self.max_recovery_attempts:
            msg = (
                f"{cls_name} fault recovery exceeded max_recovery_attempts="
                f"{self.max_recovery_attempts} within {self.recovery_cooldown_window}s "
                f"({trigger}): {status.error_message}"
            )
            logger.error(msg)
            raise RuntimeError(msg)

        self._recovery_timestamps.append(now)
        attempt = len(self._recovery_timestamps)
        if status.level == FaultLevel.MODE_DROP:
            logger.warning(
                "%s mode drop detected (%s, attempt %d/%d): %s.",
                cls_name,
                trigger,
                attempt,
                self.max_recovery_attempts,
                status.error_message,
            )
            res = self._recover_mode()
            action = res if isinstance(res, str) else "recover_mode"
        else:
            logger.warning(
                "%s recoverable hardware fault detected (%s, attempt %d/%d): %s.",
                cls_name,
                trigger,
                attempt,
                self.max_recovery_attempts,
                status.error_message,
            )
            res = self.clear_errors()
            action = res if isinstance(res, str) else "clear_errors"

        self._cached_health = None
        self._last_recovery_event = {
            "trigger": trigger,
            "action": action,
            "attempt": attempt,
            "timestamp": now,
            **status.to_dict(),
        }
        return self.diagnose()

    def consume_recovery_event(self) -> dict[str, Any] | None:
        """Return and clear the most recent fault-recovery event, if any."""
        if self._owner is not None:
            return self._owner.consume_recovery_event()
        event = self._last_recovery_event
        self._last_recovery_event = None
        return event

    @property
    def motion_profile(self) -> MotionProfile:
        """Return the active :class:`MotionProfile` for this connection."""
        if self._owner is not None:
            return self._owner.motion_profile
        if self._motion_profile is None:
            self._motion_profile = MotionProfile()
        return self._motion_profile

    def configure_motion_profile(
        self,
        profile: MotionProfile | Mapping[str, Any] | None = None,
        **overrides: Any,
    ) -> MotionProfile:
        """Update and return the :class:`MotionProfile` for this connection."""
        if self._owner is not None:
            return self._owner.configure_motion_profile(profile, **overrides)
        self._motion_profile = MotionProfile.from_config(
            profile, defaults=self._motion_profile, **overrides
        )
        return self._motion_profile

    @property
    def in_command_batch(self) -> bool:
        """Whether a ``batch_commands`` scope is open on this connection."""
        if self._owner is not None:
            return self._owner.in_command_batch
        return self._command_batch_depth > 0

    @classmethod
    def _batches_commands(cls) -> bool:
        return cls._flush_command_batch is not Connection._flush_command_batch

    def _on_command_batch_begin(self) -> None:
        """Prepare internal staging buffers when an outer command batch opens."""

    def _on_command_batch_cancel(self) -> None:
        """Discard staged commands when a command batch aborts with an exception."""

    def _flush_command_batch(self) -> bool:
        return True

    def begin_command_batch(self) -> None:
        """Enter a command-batching scope on this connection."""
        if self._owner is not None:
            self._owner.begin_command_batch()
            return
        if self._command_batch_depth <= 0:
            self._command_batch_depth = 1
            self._on_command_batch_begin()
        else:
            self._command_batch_depth += 1

    def end_command_batch(self) -> bool:
        """Exit a command-batching scope and flush when the outermost scope closes."""
        if self._owner is not None:
            return self._owner.end_command_batch()
        if self._command_batch_depth <= 0:
            self._end_command_scope()
            return True
        self._command_batch_depth -= 1
        if self._command_batch_depth > 0:
            return True
        try:
            if self._holding_after_recovery:
                self._on_command_batch_cancel()
                return False
            return bool(self._flush_command_batch())
        finally:
            self._end_command_scope()

    def cancel_command_batch(self) -> None:
        """Abort any active command-batching scope without flushing staged commands."""
        if self._owner is not None:
            self._owner.cancel_command_batch()
            return
        self._command_batch_depth = 0
        self._end_command_scope()
        self._on_command_batch_cancel()

    def _end_command_scope(self) -> None:
        self._pre_command_checked = False
        self._holding_after_recovery = False

    @contextmanager
    def batch_commands(self) -> Iterator[CommandBatch]:
        """Stage commands issued inside this block and flush them atomically on exit."""
        batch = CommandBatch()
        target = self.owner
        if not target.is_connected or not target._batches_commands():
            yield batch
            return
        target.begin_command_batch()
        try:
            yield batch
        except BaseException:
            target.cancel_command_batch()
            raise
        batch.ok = target.end_command_batch()

    def get_state(self) -> Any:
        """Read fresh hardware state from the driver."""
        raise NotImplementedError

    def _fetch_state_and_health(self) -> Any:
        state = self.get_state()
        if type(self)._inspect_state_health is not Connection._inspect_state_health:
            status = self._inspect_state_health(state)
            if status is not None:
                self.report_health(status)
        return state

    def read_state(self) -> Any:
        """Return this connection's state, sharing a snapshot when active."""
        if self._state_snapshot is None:
            return self._fetch_state_and_health()
        if not self._state_snapshot:
            self._state_snapshot.append(self._fetch_state_and_health())
        return self._state_snapshot[0]

    @classmethod
    def require_sdk(cls, where: str = "this machine") -> None:
        """Raise unless the vendor library this driver needs is installed."""
        if cls.SDK is None:
            return
        try:
            import_module(cls.SDK)
        except ModuleNotFoundError as missing:
            raise ModuleNotFoundError(
                f"{cls.__name__} needs the {cls.SDK!r} module, which is not "
                f"installed on {where}."
            ) from missing

    @property
    def parts(self) -> dict[str, RobotPart]:
        """Return logical parts backed by this hardware connection."""
        return {}

    def part(self, name: str) -> RobotPart:
        """Return a named part backed by this connection."""
        available = self.parts
        if name not in available:
            raise KeyError(
                f"{type(self).__name__} backs no part {name!r}. "
                f"Available: {sorted(available)}."
            )
        return self._adopt(available[name])

    def _adopt(self, part: RobotPart) -> RobotPart:
        if part is not self and part._owner is None and not part._opens_itself():
            part._owner = self
        return part

    @classmethod
    def _opens_itself(cls) -> bool:
        return cls._open is not Connection._open


class RobotPart(Connection):
    """An observable hardware connection or logical part."""

    @property
    @abstractmethod
    def observation_features(self) -> Features:
        """Describe the values returned by ``get_observation``."""

    @abstractmethod
    def get_observation(self) -> Observation:
        """Read this part's current observation."""


class ControllablePart(RobotPart):
    """An observable part that also accepts actions."""

    @property
    @abstractmethod
    def action_features(self) -> Features:
        """Describe the action fields accepted by ``send_action``."""

    @abstractmethod
    def send_action(self, action: Action) -> Observation:
        """Dispatch an action dictionary to this part."""


class MobileBase(ControllablePart):
    """Base class for wheeled or tracked mobile platforms."""


class EndEffector(ControllablePart, ABC):
    """Common observation and action interface for end effectors."""

    is_gripper: bool = False
    is_hand: bool = False

    @property
    @abstractmethod
    def action_dim(self) -> int:
        """Width of the command vector."""

    @property
    @abstractmethod
    def state_dim(self) -> int:
        """Width of the state vector."""

    @property
    @abstractmethod
    def control_mode(self) -> str:
        """Control mode: ``binary`` or ``continuous``."""

    @abstractmethod
    def get_state(self) -> np.ndarray:
        """Return the current end-effector state as a 1-D array."""

    @abstractmethod
    def command(self, action: np.ndarray) -> bool:
        """Send a command vector to the end effector."""

    @property
    def is_open(self) -> bool:
        """Whether the end effector is open."""
        return True

    @property
    def observation_features(self) -> Features:
        """Describe the canonical end-effector state."""
        return {"state": {"shape": (self.state_dim,), "dtype": "float32"}}

    @property
    def action_features(self) -> Features:
        """Describe the canonical end-effector command."""
        return {"target": {"shape": (self.action_dim,), "dtype": "float32"}}

    def get_observation(self) -> Observation:
        """Return the end-effector state under its canonical key."""
        return {"state": self.get_state()}

    def send_action(self, action: Action) -> Observation:
        """Apply the canonical target command."""
        if set(action) != {"target"}:
            raise KeyError("End-effector action must contain only 'target'.")
        self.command(action["target"])
        return {"target": action["target"]}

    def get_detailed_state(self) -> dict[str, Any]:
        """Return diagnostic positions."""
        return {"positions": self.get_state().tolist()}


class BaseHand(EndEffector, ABC):
    """End effector that controls articulated finger poses."""

    is_hand = True

    @property
    def finger_names(self) -> list[str]:
        """Return labels for the hand's state coordinates."""
        return [f"dof_{i}" for i in range(self.state_dim)]

    def get_detailed_state(self) -> dict[str, Any]:
        """Return diagnostic positions with finger labels."""
        return {**super().get_detailed_state(), "finger_names": self.finger_names}


def state_to_dict(state: Any) -> dict[str, Any]:
    """Normalize a host part's state object into a plain dictionary."""
    if isinstance(state, dict):
        return state
    if hasattr(state, "to_dict") and callable(state.to_dict):
        return cast(dict[str, Any], state.to_dict())
    if is_dataclass(state) and not isinstance(state, type):
        return cast(dict[str, Any], asdict(state))
    raise TypeError(f"Host state {type(state).__name__} is not dictionary-like.")


def host_state(host: Any) -> dict[str, Any]:
    """Read a host's state, sharing the snapshot when it keeps one."""
    if isinstance(host, Connection):
        return state_to_dict(host.read_state())
    return state_to_dict(host.get_state())


class MethodArm(ControllablePart):
    """Expose one arm through methods on a shared host connection."""

    def __init__(
        self,
        host: Connection,
        commands: dict[str, str],
        state_fields: tuple[str, ...] | dict[str, str] | None = None,
    ) -> None:
        self._host = self._owner = host
        self.commands = dict(commands)
        self.state_fields = (
            dict(state_fields)
            if isinstance(state_fields, dict)
            else {name: name for name in state_fields or ()}
        )

    @property
    def observation_features(self) -> Features:
        """Describe the state fields this view exposes."""
        return {name: {} for name in self.state_fields}

    @property
    def action_features(self) -> Features:
        """Describe the canonical command names this view accepts."""
        return {name: {} for name in self.commands}

    def reset(self) -> None:
        """Leave task-specific reset motion to the task environment."""

    def get_observation(self) -> Observation:
        """Select this view's fields out of the shared host state."""
        state = host_state(self._host)
        if not self.state_fields:
            return state
        return {name: state[source] for name, source in self.state_fields.items()}

    def send_action(self, action: Action) -> Observation:
        """Dispatch canonical command fields to the host's methods."""
        unknown = set(action) - set(self.commands)
        if unknown:
            raise KeyError(f"Unknown arm actions: {sorted(unknown)}")
        applied: dict[str, Any] = {}
        for name, value in action.items():
            getattr(self._host, self.commands[name])(value)
            applied[name] = value
        return applied


class MethodEndEffector(EndEffector):
    """Expose an end effector through methods on a shared host connection."""

    def __init__(
        self,
        host: Connection,
        state_field: str,
        dims: int = 1,
        command: str | None = None,
        open_method: str = "open_gripper",
        close_method: str = "close_gripper",
        state_index: int | slice | None = None,
        *,
        is_gripper: bool = False,
    ) -> None:
        self._host = self._owner = host
        self.state_field = state_field
        self.dims = dims
        self.method = command
        self.open_method = open_method
        self.close_method = close_method
        self.state_index = state_index
        self.is_gripper = is_gripper

    @property
    def action_dim(self) -> int:
        """Return the target vector width."""
        return self.dims

    @property
    def state_dim(self) -> int:
        """Return the state vector width."""
        return self.dims

    @property
    def control_mode(self) -> str:
        """Return continuous or binary control according to the host API."""
        return "continuous" if self.method is not None else "binary"

    def get_state(self) -> np.ndarray:
        """Read the end-effector field out of the shared host state."""
        state = host_state(self._host)
        value = np.asarray(state[self.state_field])
        if self.state_index is not None:
            value = value[self.state_index]
        return np.asarray(value).reshape(-1)

    def command(self, action: np.ndarray) -> bool:
        """Apply a continuous target, or open and close on its sign."""
        target = np.asarray(action).reshape(-1)
        if target.shape != (self.dims,):
            raise ValueError(
                f"Expected end-effector target shape {(self.dims,)}, "
                f"got {target.shape}."
            )
        if self.method is not None:
            getattr(self._host, self.method)(target)
            return True
        opening = bool(target[0] >= 0)
        getattr(self._host, self.open_method if opening else self.close_method)()
        return True


class MethodCamera(RobotPart):
    """Expose camera frames returned by a method on a shared host."""

    def __init__(
        self,
        host: Connection,
        method: str,
        *method_args: Any,
        check_method: str | None = None,
    ) -> None:
        self._host = self._owner = host
        self.method = method
        self.method_args = method_args
        self.check_method = check_method

    @property
    def observation_features(self) -> Features:
        """Describe the raw frame returned by the host."""
        return {"frame": {}}

    def reset(self) -> None:
        """Camera views have no resettable state."""

    def is_ready(self, timeout: float = 0.5) -> bool:
        """Ask the host whether this camera is delivering frames."""
        if self.check_method is not None:
            checks = getattr(self._host, self.check_method)(timeout)
            return bool(
                checks[self.method_args[0]] if self.method_args else all(checks)
            )
        try:
            self.get_observation()
        except Exception:
            return False
        return True

    def get_observation(self) -> Observation:
        """Fetch one frame through the configured host method."""
        return {"frame": getattr(self._host, self.method)(*self.method_args)}
