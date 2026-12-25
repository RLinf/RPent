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

"""RoboPaint Unity episode ownership, native export validation, and brush tools."""

import hashlib
import io
import json
import math
import os
import re
import select
import shutil
import signal
import socket
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from robots.rl.geometry import Coordinates, display_shape, grasp_axes
from robots.rl.perception import RecordedPerception
from robots.rl.sim2real import Sim2RealPerturbationConfig
from robots.rl.units import CENTIMETERS
from rpent.tools import ToolResult

CANVAS_SIZE = (1024, 725)
PAPER_RGB = (251, 250, 243)
MAX_STEPS_PER_ATTEMPT = 96
SUCCESS_THRESHOLD = 0.5

BASE_ROTATION = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
TOOL_ROTATION = grasp_axes(np.array([1.0, -1.0, 0.0]), np.array([-1.0, -1.0, 0.0]))
# Reference wrist-flange height for a medium stroke on the fixed paper.
TABLE_HEIGHT_ABOVE_BASE_M = 0.078
_FLANGE_POSE = re.compile(
    r"Actual flange position_m=(\[[^\]]+\]), orientation_xyzw=(\[[^\]]+\])\.?"
)
_ACTION_STATUS = re.compile(r"Action status=([a-zA-Z_]+)\.")
_SIMULATED_TIME = re.compile(r"Simulated time=([\d.]+) s")
_SHA256 = re.compile(r"[0-9a-fA-F]{64}")
_EPISODE_GUID = re.compile(r"[0-9a-fA-F]{32}")
_EXPORT_TIMEOUT_S = 3.0
_EXPORT_SETTLE_S = 0.1
_MAX_STALLED_RETREATS = 6
_BLOCKED_CONTACT_HINT = (
    "Six consecutive vertical retreats made no measurable upward progress. Call "
    "submit_painting to save the current marks and score this canvas."
)
_CONTACT_TOLERANCE_M = 0.001
_COMPLETED_MOTION = {"completed", "motion_complete"}


class RoboPaintError(RuntimeError):
    """A failed painting episode with explicit episode retry eligibility."""

    def __init__(self, kind: str, message: str, *, retryable: bool):
        super().__init__(message)
        self.kind = kind
        self.retryable = retryable

    def as_dict(self) -> dict[str, Any]:
        """Return the structured error transported by the simulation worker."""
        return {
            "kind": self.kind,
            "message": str(self),
            "retryable": self.retryable,
        }


class _ExportReason(Enum):
    EXPLICIT_SUBMIT = "explicit_submit"
    STEP_LIMIT = "step_limit"

    @property
    def public_reason(self) -> str:
        if self is _ExportReason.EXPLICIT_SUBMIT:
            return "submit_painting"
        return "environment_step_limit"


def brush_coordinates() -> Coordinates:
    """Return the calibrated base frame at the native wrist flange."""
    return Coordinates(
        np.zeros(3),
        BASE_ROTATION.copy(),
        table_height_m=TABLE_HEIGHT_ABOVE_BASE_M,
        tcp="native_flange",
    )


def brush_orientation(flange_xyzw: Any) -> np.ndarray:
    """Convert the measured Unity flange quaternion to RPent brush RPY."""
    native = Rotation.from_quat(flange_xyzw).as_matrix()
    return Rotation.from_matrix(BASE_ROTATION.T @ native @ TOOL_ROTATION).as_euler(
        "xyz"
    )


def flange_orientation(brush_rpy: Any) -> np.ndarray:
    """Convert RPent brush RPY to the native Unity flange quaternion."""
    brush = Rotation.from_euler("xyz", brush_rpy).as_matrix()
    return Rotation.from_matrix(BASE_ROTATION @ brush @ TOOL_ROTATION.T).as_quat()


_CM_ROUND_FIELDS = frozenset({"xyz", "world_xyz", "tcp_xyz", "base_xyz"})


def _round_float(value: float, digits: int) -> float:
    rounded = round(float(value), digits)
    return 0.0 if rounded == 0.0 else rounded


def _round_nested(value: Any, digits: int) -> Any:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return _round_float(value, digits)
    if isinstance(value, (list, tuple)):
        return [_round_nested(item, digits) for item in value]
    return value


def clean_painting_cm_payload(value: Any) -> Any:
    """Round centimetre coordinates and radians to remove IEEE-754 long tails."""
    if isinstance(value, list):
        return [clean_painting_cm_payload(item) for item in value]
    if not isinstance(value, dict):
        return value
    cleaned = {}
    for key, item in value.items():
        if key in _CM_ROUND_FIELDS or key.endswith("_cm"):
            cleaned[key] = _round_nested(item, 2)
        elif key == "orientation_rpy":
            cleaned[key] = _round_nested(item, 4)
        elif key == "simulated_time_s" and isinstance(item, (int, float)):
            cleaned[key] = _round_float(item, 4)
        else:
            cleaned[key] = clean_painting_cm_payload(item)
    return cleaned


@dataclass(frozen=True)
class _ProcessIdentity:
    pid: int
    sid: int
    start_time_ticks: int


def _process_identity(pid: int) -> _ProcessIdentity | None:
    try:
        stat = (Path("/proc") / str(pid) / "stat").read_text()
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return None
    fields = stat.rpartition(")")[2].split()
    if fields[0] in {"Z", "X"}:
        return None
    return _ProcessIdentity(pid, int(fields[3]), int(fields[19]))


def _process_ids() -> list[int]:
    return [
        int(entry.name) for entry in Path("/proc").iterdir() if entry.name.isdecimal()
    ]


def _player_sessions(directory: Path) -> set[_ProcessIdentity]:
    marker = directory / "active_unity.json"
    log_file = directory / "player.log"
    leaders = set()
    if marker.is_file():
        ownership = json.loads(marker.read_text(encoding="utf-8"))
        registered = _ProcessIdentity(
            ownership["pid"], ownership["sid"], ownership["start_time_ticks"]
        )
        if (
            registered.sid != registered.pid
            or ownership["episode_dir"] != str(directory)
            or ownership["log_file"] != str(log_file)
        ):
            raise RuntimeError(f"Invalid Unity ownership record at {marker}")
        current = _process_identity(registered.pid)
        if current in (None, registered):
            leaders.add(registered)
    for pid in _process_ids():
        try:
            argv = (Path("/proc") / str(pid) / "cmdline").read_bytes().split(b"\x00")
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        if (b"-logFile", os.fsencode(log_file)) in zip(argv, argv[1:]):
            current = _process_identity(pid)
            if current is not None and current.sid == pid:
                leaders.add(current)
    return leaders


def _reap_direct_children() -> None:
    """Reap any exited direct child processes (e.g. killed Unity players) to avoid zombies."""
    while True:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return
        if pid <= 0:
            return


def _player_process_handles(sessions: set[_ProcessIdentity]) -> list[tuple[int, int]]:
    _reap_direct_children()
    handles: list[tuple[int, int]] = []
    try:
        for pid in _process_ids() if sessions else ():
            current = _process_identity(pid)
            if current is None or not any(
                current.sid == leader.sid
                and current.start_time_ticks >= leader.start_time_ticks
                for leader in sessions
            ):
                continue
            try:
                fd = os.pidfd_open(pid)
            except ProcessLookupError:
                continue
            if _process_identity(pid) == current:
                handles.append((pid, fd))
            else:
                os.close(fd)
        return handles
    except BaseException:
        for _, fd in handles:
            os.close(fd)
        raise


def _reap_player_processes(handles: list[tuple[int, int]] | list[int]) -> None:
    """Signal pinned players, reap direct child zombies, and wait until exit."""
    if not handles:
        _reap_direct_children()
        return
    pairs: list[tuple[int | None, int]] = [
        item if isinstance(item, tuple) else (None, item) for item in handles
    ]
    fd_to_pid = {fd: pid for pid, fd in pairs}
    pending = set(fd_to_pid)
    poller = select.poll()
    try:
        for fd in pending:
            poller.register(fd, select.POLLIN)
        for sig in (signal.SIGTERM, signal.SIGKILL):
            deadline = time.monotonic() + (10.0 if sig == signal.SIGKILL else 1.0)
            _reap_direct_children()
            for fd, _ in poller.poll(0):
                pending.discard(fd)
                poller.unregister(fd)
            for fd in list(pending):
                pid = fd_to_pid[fd]
                if pid is not None and _process_identity(pid) is None:
                    pending.discard(fd)
                    poller.unregister(fd)
                    continue
                try:
                    signal.pidfd_send_signal(fd, sig)
                except ProcessLookupError:
                    pending.discard(fd)
                    poller.unregister(fd)
            while pending and (remaining := deadline - time.monotonic()) > 0:
                _reap_direct_children()
                for fd, _ in poller.poll(min(100, max(1, round(remaining * 1000)))):
                    pending.discard(fd)
                    poller.unregister(fd)
                for fd in list(pending):
                    pid = fd_to_pid[fd]
                    if pid is not None and _process_identity(pid) is None:
                        pending.discard(fd)
                        poller.unregister(fd)
        _reap_direct_children()
        for fd in list(pending):
            pid = fd_to_pid[fd]
            if pid is not None and _process_identity(pid) is None:
                pending.discard(fd)
        if pending:
            raise RuntimeError(f"{len(pending)} Unity processes did not exit")
    finally:
        for _, fd in pairs:
            os.close(fd)


def _slot_ports(port_base: int, port_slot: int, port_stride: int) -> range:
    start = port_base + port_slot * port_stride
    stop = start + port_stride
    if port_base < 1 or port_slot < 0 or port_stride < 1 or stop > 65536:
        raise ValueError(f"Invalid Unity port slot range [{start}, {stop})")
    return range(start, stop)


def cleanup_killed_worker(
    scratch_dir: Path, *, port_base: int, port_slot: int, port_stride: int
) -> None:
    """Reap verified private player sessions, check the slot, then remove scratch."""
    scratch_dir = scratch_dir.resolve()
    directories = [
        directory
        for directory in scratch_dir.glob("episode-*")
        if directory.is_dir() and not directory.is_symlink()
    ]
    for directory in directories:
        sessions = _player_sessions(directory)
        _reap_player_processes(_player_process_handles(sessions))
        surviving = _player_process_handles(sessions | _player_sessions(directory))
        if surviving:
            _reap_player_processes(surviving)
    for port in _slot_ports(port_base, port_slot, port_stride):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind(("0.0.0.0", port))
            except OSError as exc:
                raise RuntimeError(f"Unity slot port {port} is still occupied") from exc
    if scratch_dir.exists():
        shutil.rmtree(scratch_dir)


def _validate_png(data: bytes, label: str) -> None:
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format != "PNG" or image.size != CANVAS_SIZE:
                raise ValueError(
                    f"expected {CANVAS_SIZE} PNG, found {image.size} {image.format}"
                )
            image.load()
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise RoboPaintError("invalid_png", f"{label}: {exc}", retryable=False) from exc


def _read_dataset_image(root: Path, task: dict[str, Any], key: str) -> bytes:
    relative = task.get(key)
    expected = task.get(f"{'reference' if key == 'reference_image' else key}_sha256")
    if (
        not isinstance(relative, str)
        or not relative
        or "\\" in relative
        or ":" in relative
        or "\0" in relative
        or PurePosixPath(relative).is_absolute()
        or any(part in {"", ".", ".."} for part in relative.split("/"))
    ):
        raise RoboPaintError(
            "dataset_path", f"Invalid relative {key}: {relative!r}", retryable=False
        )
    if not isinstance(expected, str) or _SHA256.fullmatch(expected) is None:
        raise RoboPaintError(
            "dataset_sha256", f"Missing or invalid SHA-256 for {key}", retryable=False
        )
    try:
        path = (root / relative).resolve(strict=True)
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"path must resolve to a file inside {root}")
        data = path.read_bytes()
    except (OSError, ValueError, RuntimeError) as exc:
        raise RoboPaintError(
            "dataset_path", f"{key} {relative!r}: {exc}", retryable=False
        ) from exc
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected.lower():
        raise RoboPaintError(
            "dataset_sha256",
            f"{key} {relative!r}: expected SHA-256 {expected}, found {actual}",
            retryable=False,
        )
    _validate_png(data, key)
    return data


def _unity_config(
    player: Path, directory: Path, max_steps: int, ports: range
) -> dict[str, Any]:
    mods = player.parent / "AgentArk_Data/Resources/Mods"
    # The pinned ArkEnv retry loop starts at base_port when auto-scan is off.
    # Its built-in pre-scan can shift the starting port and overrun the slot.
    return {
        "env_path": str(player),
        "mod_path": str(mods),
        "task_type": "RLTask",
        "no_graphics": False,
        "unity_start_timeout_s": 120,
        "unity_start_max_attempts": 1,
        "additional_args": [
            "-screen-fullscreen",
            "0",
            "-screen-width",
            "1280",
            "-screen-height",
            "720",
            "-force-glcore33",
            "-logFile",
            str(directory / "player.log"),
        ],
        "base_port": ports.start,
        "base_port_stride": 1,
        "base_port_max_tries": len(ports),
        "auto_port_scan": False,
        "runtime_sandbox": {
            "enabled": True,
            "auto_prepare": True,
            "pool_size": 1,
            "runtime_platform": "linux",
            "shared_task_store_path": str(mods / "all_tasks"),
            "pool_root": str(directory / "runtime"),
            "link_mode": "auto",
        },
        "env_config_overrides": {
            "override_by_task": True,
            "num_parallel_envs": 1,
            "obs_mode": "decision",
            "width": 960,
            "height": 720,
            "engine_para": {"time_scale": 1},
            "max_attempts": 1,
            "max_steps_per_attempt": max_steps,
            "reroll_group_seed_on_same_task": False,
            "virtual_display": False,
            "virtual_display_force": False,
            "task_params": {
                "reference_mode": "image",
                "brush_mode": "fixed",
                "pigment_mode": "infinite",
                "physics_frequency_hz": 480,
                "grip_force_limit_newtons": 35,
                "board_mode": "fixed",
                "save_canvas_enabled": True,
                "canvas_output_directory": str(directory / "paintings"),
                "reference_directory": str(directory / "inputs"),
                "reference_filenames": ["reference.png"],
                "painting_goal_filename": "painting_goal.txt",
            },
            "env_wrapper_cfg": {
                "attempt_initial_images": [str(directory / "inputs/reference.png")],
                "context_manager": {
                    "messages": {
                        "include_images": True,
                        "append_only": True,
                        "return_mode": "delta",
                        "enabled": False,
                        "only_return_messages": False,
                    },
                    "history": {"max_history_attempts": 0},
                },
            },
        },
    }


def _export_candidates(
    artworks: Path, reason: _ExportReason, action_count: int, earliest: datetime
) -> list[tuple[Path, dict[str, Any], bytes, tuple[int, int]]]:
    candidates = []
    explicit = reason is _ExportReason.EXPLICIT_SUBMIT
    root = artworks.resolve()
    for metadata in sorted(artworks.rglob("metadata.json")):
        if not metadata.resolve().is_relative_to(root):
            raise RoboPaintError(
                "canvas_path", f"Artwork metadata escaped {artworks}", retryable=False
            )
        try:
            raw = metadata.read_bytes()
            meta = json.loads(raw)
            saved = meta["saved_utc"]
            timestamp = re.sub(r"(\.\d{6})\d+(?=Z|[+-])", r"\1", saved)
            saved_utc = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
            guid = meta["episode_guid"]
        except (FileNotFoundError, KeyError, TypeError, ValueError):
            continue  # Unity can still be writing the metadata.
        if (
            not isinstance(guid, str)
            or not _EPISODE_GUID.fullmatch(guid)
            or saved_utc.tzinfo is None
            or saved_utc < earliest
        ):
            continue
        status = meta.get("terminal_status")
        count = meta.get("action_count")
        if type(count) is not int or (
            count != action_count
            and not (
                not explicit and status == "quit_boundary" and count == action_count + 1
            )
        ):
            continue
        if (
            meta.get("explicit_submission") is not explicit
            or meta.get("submission_integrity") is not explicit
            or status
            not in ({"submitted"} if explicit else {"quit_boundary", "reset_boundary"})
        ):
            continue
        png = metadata.with_name("canvas.png")
        if not png.resolve().is_relative_to(root):
            raise RoboPaintError(
                "canvas_path", f"Artwork PNG escaped {artworks}", retryable=False
            )
        try:
            attributes = png.stat()
        except FileNotFoundError:
            continue
        if png.is_file():
            candidates.append(
                (png, meta, raw, (attributes.st_size, attributes.st_mtime_ns))
            )
    return candidates


def _read_export(
    artworks: Path, reason: _ExportReason, action_count: int, earliest: datetime
) -> tuple[bytes, str, bytes]:
    deadline = time.monotonic() + _EXPORT_TIMEOUT_S
    previous = None
    stable_since = time.monotonic()
    candidates = []
    stable = False
    while time.monotonic() < deadline:
        candidates = _export_candidates(artworks, reason, action_count, earliest)
        signature = tuple((path, raw, attrs) for path, _, raw, attrs in candidates)
        now = time.monotonic()
        if signature != previous:
            previous, stable_since = signature, now
        elif signature and now - stable_since >= _EXPORT_SETTLE_S:
            stable = True
            break
        time.sleep(0.025)
    if len(candidates) != 1:
        raise RoboPaintError(
            "canvas_uniqueness",
            f"Expected one {reason.value} canvas for {action_count} native actions, found {len(candidates)}",
            retryable=False,
        )
    if not stable:
        raise RoboPaintError(
            "canvas_unstable",
            "Unity canvas did not stabilize before the export deadline",
            retryable=False,
        )
    png, meta, metadata, _ = candidates[0]
    try:
        data = png.read_bytes()
    except OSError as exc:
        raise RoboPaintError(
            "canvas_missing", f"Cannot read exported canvas: {exc}", retryable=False
        ) from exc
    _validate_png(data, "exported canvas")
    digest = hashlib.sha256(data).hexdigest()
    expected = meta.get("physical_sha256")
    if not isinstance(expected, str) or expected.lower() != digest:
        raise RoboPaintError(
            "canvas_sha256",
            f"Canvas SHA-256 expected {expected}, found {digest}",
            retryable=False,
        )
    return data, digest, metadata


class LocalRoboPaintEnv:
    """Own one single-attempt ArkEnv and its private runtime directory."""

    def __init__(
        self,
        task: dict[str, Any],
        output_root: str | Path,
        *,
        reward_endpoint: str,
        max_episode_steps: int = MAX_STEPS_PER_ATTEMPT,
        record_artifacts: bool = False,
        output_dir: str | Path | None = None,
        port_base: int = 29000,
        port_slot: int = 0,
        port_stride: int = 16,
        reward_timeout_s: float = 20.0,
    ) -> None:
        limit = task.get("max_steps_per_attempt", MAX_STEPS_PER_ATTEMPT)
        attempts = task.get("max_attempts", 1)
        if (
            type(limit) is not int
            or not 1 <= limit <= MAX_STEPS_PER_ATTEMPT
            or type(attempts) is not int
            or attempts != 1
            or type(max_episode_steps) is not int
            or max_episode_steps < 1
        ):
            raise RoboPaintError(
                "episode_budget",
                f"Expected one attempt and 1–{MAX_STEPS_PER_ATTEMPT} native steps, found {limit!r}",
                retryable=False,
            )
        self.max_steps_per_attempt = min(limit, max_episode_steps)
        self.goal = task.get(
            "goal", "Reproduce the provided reference image as closely as possible."
        )
        if not isinstance(self.goal, str) or not self.goal.strip():
            raise RoboPaintError(
                "dataset_goal", "Expected a nonempty painting goal", retryable=False
            )
        version = task.get("dataset_version")
        if not isinstance(version, str) or not version.strip():
            raise RoboPaintError(
                "dataset_version",
                "Expected a nonempty dataset_version",
                retryable=False,
            )
        try:
            root = Path(os.environ["ROBOPAINT_DATASET_ROOT"]).resolve(strict=True)
            if not root.is_dir():
                raise ValueError("dataset root must be a directory")
        except (KeyError, OSError, ValueError, RuntimeError) as exc:
            raise RoboPaintError(
                "dataset_root",
                f"Invalid ROBOPAINT_DATASET_ROOT: {exc}",
                retryable=False,
            ) from exc
        self.reference = _read_dataset_image(root, task, "reference_image")
        first_directory, separator, _ = task["reference_image"].partition("/")
        inferred_stage = (
            {"stage1": 1, "stage2": 2, "stage3": 3}.get(first_directory)
            if separator
            else None
        )
        self.stage = task.get("stage", inferred_stage)
        if self.stage is not None and (
            type(self.stage) is not int or self.stage not in (1, 2, 3)
        ):
            raise RoboPaintError(
                "invalid_stage", "Expected RoboPaint stage 1, 2, or 3", retryable=False
            )
        if inferred_stage is not None and self.stage != inferred_stage:
            raise RoboPaintError(
                "invalid_stage",
                "RoboPaint stage does not match the reference directory",
                retryable=False,
            )
        self.subject_mask = None
        if (
            task.get("subject_mask") is not None
            or task.get("subject_mask_sha256") is not None
        ):
            self.subject_mask = _read_dataset_image(root, task, "subject_mask")
        if self.stage == 2 and self.subject_mask is None:
            raise RoboPaintError(
                "subject_mask_required",
                "Stage 2 requires a subject mask",
                retryable=False,
            )
        if self.stage in {1, 3} and self.subject_mask is not None:
            raise RoboPaintError(
                "invalid_subject_mask",
                f"Stage {self.stage} does not accept a subject mask",
                retryable=False,
            )
        if not isinstance(reward_endpoint, str) or not reward_endpoint.strip():
            raise RoboPaintError(
                "reward_endpoint",
                "RoboPaint requires a reward endpoint",
                retryable=False,
            )

        try:
            player = Path(os.environ["AGENTARK_ENV_PATH"]).resolve(strict=True)
            if not player.is_file():
                raise ValueError("player must be a file")
        except (KeyError, OSError, RuntimeError, ValueError) as exc:
            raise RoboPaintError(
                "unity_config", f"Invalid AGENTARK_ENV_PATH: {exc}", retryable=False
            ) from exc
        ports = _slot_ports(port_base, port_slot, port_stride)
        from agent_ark.ark_env.ark_env import ArkEnv

        self.directory = Path(
            tempfile.mkdtemp(prefix="episode-", dir=output_root)
        ).resolve()
        self.artifacts = (
            Path(output_dir) / "native" if record_artifacts and output_dir else None
        )
        self.reward_endpoint = reward_endpoint
        self.reward_timeout_s = reward_timeout_s
        self.canvas_bytes: bytes | None = None
        self.terminal_result: dict[str, Any] | None = None
        self.episode_ended = False
        self._action_failed = False
        self.attempt_actions = 0
        self.ark = None
        _reap_direct_children()
        try:
            inputs = self.directory / "inputs"
            inputs.mkdir()
            (inputs / "painting_goal.txt").write_text(self.goal, encoding="utf-8")
            (inputs / "reference.png").write_bytes(self.reference)
            if self.artifacts is None:
                (self.directory / "player.log").symlink_to(os.devnull)
            else:
                self.artifacts.mkdir(parents=True, exist_ok=True)
            self.ark = ArkEnv(
                _unity_config(player, self.directory, self.max_steps_per_attempt, ports)
            )
            obs, info = self.ark.reset(
                task_name="RobotPainting",
                group_seed=int(task.get("seed", 107)),
                env_id=0,
                max_attempts=1,
            )
            self._register_player()
            if (
                info["attempt"]["done"]
                or info["rollout"]["success"]
                or info["rollout"]["truncated"]
            ):
                raise RoboPaintError(
                    "opening_done",
                    "Unity completed during session opening",
                    retryable=False,
                )
            self._consume(obs, "reset")
        except BaseException as exc:
            self.close()
            if isinstance(exc, (KeyboardInterrupt, SystemExit, RoboPaintError)):
                raise
            raise RoboPaintError(
                "unity_start", f"Unity session startup failed: {exc}", retryable=True
            ) from exc

    def _register_player(self) -> None:
        pid = self.ark.sub_env.env._process.pid
        identity = _process_identity(pid)
        if identity is None or identity.sid != pid:
            raise RuntimeError(
                "ML-Agents player does not own a live private process session"
            )
        ownership = {
            "pid": pid,
            "sid": identity.sid,
            "start_time_ticks": identity.start_time_ticks,
            "episode_dir": str(self.directory),
            "log_file": str(self.directory / "player.log"),
        }
        marker = self.directory / "active_unity.json"
        pending = marker.with_suffix(".tmp")
        pending.write_text(json.dumps(ownership), encoding="utf-8")
        pending.replace(marker)

    def _consume(self, obs: dict, event: str) -> None:
        if len(obs) != 1:
            raise RoboPaintError(
                "unity_observation",
                f"Expected one Unity agent, found {len(obs)}",
                retryable=False,
            )
        self.uid, observation = next(iter(obs.items()))
        fields = {
            key: observation[key]
            for key in (
                "step_msg",
                "step_context",
                "reset_context",
                "observation_context",
            )
            if key in observation
        }
        parts = []
        for value in fields.values():
            if isinstance(value, str):
                parts.append(value)
            elif isinstance(value, list):
                parts.extend(item for item in value if isinstance(item, str))
        self.message = "\n".join(parts)
        self.action_message = fields.get("step_msg", "")
        if isinstance(self.action_message, list):
            self.action_message = "\n".join(map(str, self.action_message))
        pose = _FLANGE_POSE.search(self.message)
        if pose is None:
            raise RoboPaintError(
                "unity_observation",
                f"Missing measured flange pose in Unity observation: {self.message[:800]}",
                retryable=False,
            )
        try:
            position, quaternion = map(json.loads, pose.groups())
            if (
                len(position) != 3
                or len(quaternion) != 4
                or not np.all(np.isfinite([*position, *quaternion]))
                or np.linalg.norm(quaternion) == 0
            ):
                raise ValueError("expected finite position and a nonzero quaternion")
        except (TypeError, ValueError) as exc:
            raise RoboPaintError(
                "unity_observation",
                f"Invalid measured flange pose: {exc}",
                retryable=False,
            ) from exc
        self.position, self.quaternion = position, quaternion
        self.views = [
            np.asarray(
                value[-1] if isinstance(value, (list, tuple)) else value, dtype=np.uint8
            )
            for value in observation.get("vis", [])
        ]
        if len(self.views) != 2 or any(v.shape != (720, 960, 3) for v in self.views):
            raise RoboPaintError(
                "unity_observation",
                "Expected two native 960x720 RGB views",
                retryable=False,
            )
        if self.artifacts is not None:
            with (self.artifacts / "native-observations.jsonl").open(
                "a", encoding="utf-8"
            ) as log:
                log.write(
                    json.dumps({"event": event, **fields}, ensure_ascii=False) + "\n"
                )

    def step(self, name: str, arguments: dict[str, Any]) -> None:
        """Run a physical tool once and settle the two permitted Unity terminal paths."""
        if self._action_failed:
            raise RoboPaintError(
                "episode_unusable",
                "Previous Unity action failed; open a new session",
                retryable=False,
            )
        if self.episode_ended or self.ark is None:
            raise RoboPaintError(
                "episode_ended", "Painting session already ended", retryable=False
            )
        started = datetime.now(timezone.utc)
        action = (
            "<tool_call>"
            + json.dumps({"name": name, "arguments": arguments})
            + "</tool_call>"
        )
        self._action_failed = True
        try:
            obs, _, _, info = self.ark.step({self.uid: action})
        except Exception as exc:
            raise RoboPaintError(
                "unity_action",
                f"Unity action {name} ended with uncertain execution: {exc}",
                retryable=True,
            ) from exc
        self.attempt_actions += 1
        self._consume(obs, "step")
        attempt = info["attempt"]
        if name == "SubmitPainting" and attempt["done"] and attempt["success"]:
            self._settle(_ExportReason.EXPLICIT_SUBMIT, started)
        elif self.attempt_actions == self.max_steps_per_attempt and attempt["done"]:
            self._settle(_ExportReason.STEP_LIMIT, started)
        elif attempt["done"] or self.attempt_actions >= self.max_steps_per_attempt:
            raise RoboPaintError(
                "unity_terminal",
                f"Unexpected native terminal state at action {self.attempt_actions} of {self.max_steps_per_attempt}",
                retryable=False,
            )
        self._action_failed = False

    def _settle(self, reason: _ExportReason, started: datetime) -> None:
        self.episode_ended = True
        # At the native step limit Unity writes the terminal canvas at its quit boundary.
        try:
            self._close_player()
        except RoboPaintError:
            raise
        except Exception as exc:
            raise RoboPaintError(
                "unity_close",
                f"Unity player did not shut down cleanly during settlement: {exc}",
                retryable=True,
            ) from exc
        canvas, digest, metadata = _read_export(
            self.directory / "paintings", reason, self.attempt_actions, started
        )
        self.canvas_bytes = canvas
        if self.artifacts is not None:
            (self.artifacts / "canvas.png").write_bytes(canvas)
            (self.artifacts / "artwork-metadata.json").write_bytes(metadata)
        from robots.rl.reward.client import score_canvas

        result = score_canvas(
            self.reward_endpoint,
            canvas=canvas,
            reference=self.reference,
            subject_mask=self.subject_mask,
            stage=self.stage,
            timeout_s=self.reward_timeout_s,
        )
        reward = result.get("reward")
        if (
            not isinstance(reward, (int, float))
            or isinstance(reward, bool)
            or not 0.0 <= reward <= 1.0
            or not math.isfinite(reward)
        ):
            raise RoboPaintError(
                "invalid_reward",
                f"Expected finite reward in [0, 1], found {reward!r}",
                retryable=False,
            )
        components = result.get("reward_components")
        if not isinstance(components, dict):
            raise RoboPaintError(
                "invalid_reward",
                "Missing reward_components object",
                retryable=False,
            )
        self.terminal_result = {
            "termination_reason": reason.public_reason,
            "canvas_sha256": digest,
            "reward": float(reward),
            "reward_components": components,
        }

    def get_task_language(self) -> str:
        """Return the goal supplied by the training task."""
        return self.goal

    def _close_player(self) -> None:
        ark, self.ark = self.ark, None
        sessions = _player_sessions(self.directory)
        handles = _player_process_handles(sessions)
        try:
            if ark is not None:
                ark.close()
        finally:
            _reap_player_processes(handles)
        surviving = _player_process_handles(sessions | _player_sessions(self.directory))
        if surviving:
            _reap_player_processes(surviving)
        (self.directory / "active_unity.json").unlink(missing_ok=True)

    def close(self) -> None:
        """Release Unity and its private directory without validating or scoring a canvas."""
        if not self.directory.exists():
            return
        self._close_player()
        player_log = self.directory / "player.log"
        if self.artifacts is not None and player_log.is_file():
            shutil.copyfile(player_log, self.artifacts / "player.log")
        shutil.rmtree(self.directory)


class RoboPaintRLPrimitives(RecordedPerception):
    """Expose the single-attempt Unity painting tools in the calibrated base frame."""

    cameras = ("overhead", "side")
    has_depth = False
    retain_latest_view_only = True
    defer_unrecorded_capture = True

    def __init__(self, **kwargs: Any):
        kwargs.pop("sim2real", None)
        self._init_perception(
            sim2real=Sim2RealPerturbationConfig(enabled=False), **kwargs
        )
        self._perturber = None
        self.coordinates = brush_coordinates()
        self.contact_blocked = False
        self.stalled_retreat_count = 0
        self.last_contact_xyz: np.ndarray | None = None

    @property
    def episode_ended(self) -> bool:
        """Report the native terminal boundary independently of reward."""
        return self.env.episode_ended

    @property
    def ended(self) -> bool:
        return self.episode_ended

    @property
    def terminal_result(self) -> dict[str, Any] | None:
        """Return the envelope fields after completed export and scoring."""
        return self.env.terminal_result

    def native_success(self) -> bool:
        """Apply the success threshold to the raw continuous score."""
        terminal = self.terminal_result
        return terminal is not None and terminal["reward"] >= SUCCESS_THRESHOLD

    def terminal_flags(self, state: dict[str, Any]) -> dict[str, bool]:
        """Record the native end reason separately from score-derived success."""
        terminal = self.terminal_result or {}
        reason = terminal.get("termination_reason")
        return {
            "terminated": reason == "submit_painting",
            "truncated": reason == "environment_step_limit",
        }

    def capture(self, camera: str) -> tuple[np.ndarray, None, dict[str, Any]]:
        return self.env.views[self.cameras.index(camera)], None, {}

    def configure_sim2real(
        self,
        config: Any = None,
        *,
        episode_seed: Any = None,
    ) -> None:
        """Disable RGB-D/camera Sim2Real perturbations for RoboPaint.

        RoboPaint is a 2D reference-reproduction task scored against exact
        color/LAB pigment targets with no depth channel; applying camera color
        jitter or depth perturbation would corrupt pigment perception.
        """
        del config, episode_seed
        self.sim2real = None
        self._sim2real_cfg = Sim2RealPerturbationConfig(enabled=False)
        self._perturber = None

    def _display_shape(self, native_shape: tuple[int, int]) -> tuple[int, int]:
        return display_shape(native_shape, self.display_size)

    def robot_state(self) -> dict[str, Any]:
        return {
            "xyz": self.coordinates.points(self.env.position).tolist(),
            "orientation_rpy": brush_orientation(self.env.quaternion).tolist(),
        }

    def execute_waypoints(self, actions: list[Any]) -> ToolResult:
        """Forward one validated waypoint batch while respecting the contact latch."""
        if self.contact_blocked:
            return ToolResult(
                data={
                    "status": "partial",
                    "reason": "blocked",
                    "feedback": {"protection": _BLOCKED_CONTACT_HINT},
                }
            )
        orientation = self.env.quaternion
        waypoints = []
        for move in actions:
            if move.orientation_rpy is not None:
                orientation = flange_orientation(move.orientation_rpy).tolist()
            waypoints.append(
                {
                    "position_m": self.coordinates.world_position(move.xyz).tolist(),
                    "orientation_xyzw": orientation,
                    "duration_s": move.duration_s,
                }
            )
        return self._step(
            "MoveFlange", {"waypointsJson": json.dumps({"waypoints": waypoints})}
        )

    def submit_painting(self) -> ToolResult:
        """Submit the current canvas, including after contact protection blocks movement."""
        return self._step("SubmitPainting", {})

    def _step(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        self._check_cancelled()
        try:
            self.env.step(name, arguments)
        except RoboPaintError as exc:
            self.infrastructure_error = exc.as_dict()
            raise
        except Exception as exc:
            wrapped = RoboPaintError(
                "unity_runtime",
                f"Unexpected RoboPaint runtime error during {name}: {exc}",
                retryable=True,
            )
            self.infrastructure_error = wrapped.as_dict()
            raise wrapped from exc
        self.env_steps += 1
        state = self.robot_state()
        measured_xyz = np.asarray(state["xyz"])
        message = self.env.action_message
        match = _ACTION_STATUS.search(message)
        native_status = match.group(1) if match else None
        status = "error"
        if native_status in _COMPLETED_MOTION or (
            name == "SubmitPainting" and self.ended
        ):
            status = "ok"
        feedback: dict[str, Any] = {"action_status": native_status}
        if clock := _SIMULATED_TIME.search(message):
            feedback["simulated_time_s"] = float(clock.group(1))
        if native_status == "contact_protection":
            status = self._record_contact(arguments, measured_xyz, feedback)
        else:
            self.last_contact_xyz = None
            self.stalled_retreat_count = 0
        if native_status == "motion_not_reached" and name == "MoveFlange":
            target = json.loads(arguments["waypointsJson"])["waypoints"][-1][
                "position_m"
            ]
            feedback.update(
                CENTIMETERS.payload(
                    {
                        "commanded_target_xyz_m": self.coordinates.points(
                            target
                        ).tolist(),
                        "measured_xyz_m": measured_xyz.tolist(),
                    }
                )
            )
            feedback["target_source"] = "last_commanded_waypoint"
            feedback["hint"] = (
                "Flange did not reach the waypoint within duration_s. Compare measured_xyz_cm with "
                "commanded_target_xyz_cm. If Z stopped above the target, raise Z or adjust XY. "
                "Otherwise increase duration_s."
            )
        self.record_observation(
            command={"action": name}, result={"status": status, **feedback}
        )
        payload = {
            "status": status,
            "remaining_actions_in_attempt": 0
            if self.ended
            else self.env.max_steps_per_attempt - self.env_steps,
            "state": state,
            "feedback": clean_painting_cm_payload(feedback),
        }
        if self.contact_blocked and native_status == "contact_protection":
            payload["reason"] = "blocked"
        return ToolResult(data=payload)

    def _record_contact(
        self,
        arguments: dict[str, Any],
        measured_xyz: np.ndarray,
        feedback: dict[str, Any],
    ) -> str:
        previous = self.last_contact_xyz
        stalled = False
        if (
            previous is not None
            and measured_xyz[2] <= previous[2] + _CONTACT_TOLERANCE_M
        ):
            targets = self.coordinates.points(
                [
                    item["position_m"]
                    for item in json.loads(arguments["waypointsJson"])["waypoints"]
                ]
            )
            stalled = bool(
                np.all(
                    np.linalg.norm(targets[:, :2] - previous[:2], axis=1)
                    <= _CONTACT_TOLERANCE_M
                )
                and np.all(targets[:, 2] > previous[2] + _CONTACT_TOLERANCE_M)
            )
        self.last_contact_xyz = measured_xyz
        self.stalled_retreat_count = self.stalled_retreat_count + 1 if stalled else 0
        self.contact_blocked = self.stalled_retreat_count >= _MAX_STALLED_RETREATS
        if self.contact_blocked:
            feedback.update(protection=_BLOCKED_CONTACT_HINT, reason="blocked")
            return "partial"
        feedback["protection"] = (
            "Rigid handle or ferrule contacted the surface. Remaining waypoints were canceled "
            "and existing marks remain. Lift vertically at the measured XY, first by 2 cm "
            "over at least 2 s, then to travel height in the same batch. Omit orientation_rpy."
        )
        if stalled:
            feedback["protection"] += (
                " The retreat made no measurable upward progress. Retry at the measured XY "
                "or lift straight to travel height in one slower waypoint."
            )
        return "contact_protection"
