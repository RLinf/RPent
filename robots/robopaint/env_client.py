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

"""Client wrapper and deferred live grader for RoboPaint eai-standard services."""

from __future__ import annotations

import hashlib
import importlib
import json
import shutil
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from rpent.evaluation import write_json_atomic
from rpent.utils.logging import get_logger

logger = get_logger("robopaint_env_client")
SUPPORTED_PROTOCOLS = ("eai-standard/2.", "rcb-limited/2.")
DEFAULT_COLLECT_TIMEOUT_S = 2700
_NOTE = "RoboPaint standard mode scores the live sheet after the agent phase ends"


@dataclass
class _CollectSlot:
    lock: threading.Lock
    contaminated: bool = False
    attempted: bool = False
    verdict: dict[str, Any] | None = None
    error: str | None = None
    last_task_status: dict[str, Any] | None = None


_INDEX_LOCK = threading.Lock()
_SLOTS: dict[tuple[Path, str], _CollectSlot] = {}
_DIR_LOCKS: dict[Path, threading.Lock] = {}


def _status_dict(
    raw: dict[str, Any] | None = None, *, done: bool = False
) -> dict[str, Any]:
    s = raw or {}
    return {
        "task_success": False,
        "grading_pending": True,
        "available": False,
        "episode_done": bool(s.get("done")) if raw is not None else done,
        "reason": s.get("reason"),
        "control_steps": s.get("control_steps"),
        "elapsed_s": s.get("elapsed_s"),
        "grading": _NOTE,
    }


def _episode_id(data_dir: Path) -> str:
    try:
        with (data_dir / "episode.jsonl").open("rb") as f:
            for line in f:
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(ev, dict) and ev.get("ev") == "start":
                    return hashlib.sha256(line.strip()).hexdigest()
    except FileNotFoundError:
        pass
    st = data_dir.stat()
    return f"directory:{st.st_dev}:{st.st_ino}"


def _slot_for(data_dir: Path, episode: str) -> _CollectSlot:
    with _INDEX_LOCK:
        return _SLOTS.setdefault(
            (data_dir, episode),
            _CollectSlot(_DIR_LOCKS.setdefault(data_dir, threading.Lock())),
        )


def _norm_url(url: str) -> str:
    p = urlsplit(url.strip())
    return urlunsplit((p.scheme.lower(), p.netloc.lower(), p.path.rstrip("/"), "", ""))


def _load_robot_class() -> Any:
    try:
        return importlib.import_module("rcb_client").Robot
    except ModuleNotFoundError as exc:
        if exc.name != "rcb_client":
            raise
        if Path("/opt/tools").is_dir():
            if "/opt/tools" not in sys.path:
                sys.path.insert(0, "/opt/tools")
            try:
                return importlib.import_module("rcb_client").Robot
            except ModuleNotFoundError as fallback_exc:
                if fallback_exc.name != "rcb_client":
                    raise
        raise RuntimeError(
            "rcb_client unavailable; install robot-robopaint (includes sim-robopaint), "
            "or add embodied_first_exam/standard to PYTHONPATH"
        ) from exc


def _validate_live_verdict(final: Any) -> dict[str, Any]:
    if not (
        isinstance(final, dict)
        and final.get("finalized") is True
        and final.get("graded_by") == "live"
        and final.get("instance_exact") is True
        and type(final.get("success")) is bool
        and not final.get("infra_error")
        and not final.get("grade_error")
    ):
        raise RuntimeError("RoboPaint grading did not produce a valid live verdict")
    return final


def _try_load_final(data_dir: Path) -> dict[str, Any] | None:
    p = data_dir / "final.json"
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return (
        _validate_live_verdict(data)
        if isinstance(data, dict) and data.get("finalized") is True
        else None
    )


def collect_local_verdict(
    *,
    collect_script: Path,
    data_dir: Path,
    output_dir: Path,
    timeout: int,
    python_executable: str | None = None,
    expected_episode: str | None = None,
) -> dict[str, Any]:
    """Run ``rcb_limited.py end`` at most once per ``(data_dir, episode)`` in this process."""
    rdir, out = Path(data_dir).expanduser().resolve(), Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ep = _episode_id(rdir) if expected_episode is None else expected_episode
    slot = _slot_for(rdir, ep)

    def check_ep() -> None:
        if (cur := _episode_id(rdir)) != ep:
            if slot.attempted:
                _slot_for(rdir, cur).contaminated = True
            raise RuntimeError("RoboPaint episode changed before grading completed")
        if slot.contaminated:
            raise RuntimeError("RoboPaint data directory reused during grading")

    def store(final: dict[str, Any], seed: dict[str, Any] | None) -> dict[str, Any]:
        check_ep()
        write_json_atomic(out / "native-verdict.json", final)
        arts: dict[str, str | None] = {
            "native_verdict": "native-verdict.json",
            "episode_video": None,
        }
        video_err, video = None, rdir / "replay.mp4"
        if video.is_file() and final.get("video_done") and not final.get("video_error"):
            try:
                shutil.copyfile(video, out / "episode.mp4")
                arts["episode_video"] = "episode.mp4"
            except OSError as exc:
                video_err = f"{type(exc).__name__}: {exc}"
                logger.warning("failed to copy RoboPaint replay video: %s", exc)
        base = seed or _status_dict(done=True)
        verdict = {
            **base,
            "available": True,
            "grading_pending": False,
            "episode_done": True,
            "reason": final.get("reason", base.get("reason")),
            "control_steps": final.get("control_steps", base.get("control_steps")),
            "elapsed_s": final.get("elapsed_s", base.get("elapsed_s")),
            "task_success": final["success"],
            "native_verdict": final,
            "artifacts": arts,
        }
        if video_err is not None:
            verdict["video_copy_error"] = video_err
        check_ep()
        slot.verdict, slot.error = verdict, None
        return dict(verdict)

    with slot.lock:
        check_ep()
        seed = dict(slot.last_task_status) if slot.last_task_status else None
        if slot.verdict is not None:
            return store(slot.verdict["native_verdict"], seed)
        if existing := _try_load_final(rdir):
            slot.attempted = True
            return store(existing, seed)
        if slot.attempted:
            err = f" (initial error: {slot.error})" if slot.error else ""
            raise RuntimeError(
                f"RoboPaint collect already attempted and final.json unavailable{err}"
            )
        cmd = [
            python_executable or sys.executable,
            str(collect_script),
            "end",
            str(rdir),
            "--wait-key",
            "video_done",
            "--timeout",
            str(timeout),
        ]
        check_ep()
        slot.attempted = True
        try:
            with (out / "native-collect.log").open("ab") as log:
                proc = subprocess.run(
                    cmd,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=timeout + 15,
                    check=False,
                )
            fp = rdir / "final.json"
            if not fp.is_file():
                raise RuntimeError(
                    f"RoboPaint collect exited {proc.returncode} without a verdict"
                )
            final = _validate_live_verdict(json.loads(fp.read_text(encoding="utf-8")))
        except BaseException as exc:
            slot.error = f"{type(exc).__name__}: {exc}"
            if isinstance(exc, subprocess.TimeoutExpired):
                try:
                    if (rec := _try_load_final(rdir)) is not None:
                        return store(rec, seed)
                except Exception as rec_exc:
                    slot.error = f"{type(rec_exc).__name__}: {rec_exc}"
                    raise
            raise
        return store(final, seed)


def validate_grading_args(
    collect_script: Path | str | None,
    data_dir: Path | str | None,
    collect_timeout: int = DEFAULT_COLLECT_TIMEOUT_S,
) -> tuple[Path | None, Path | None]:
    """Validate and resolve optional local grading script, data directory, and timeout."""
    if (collect_script is None) != (data_dir is None):
        raise ValueError(
            "local grading requires both --robopaint-collect-script and --robopaint-data-dir"
        )
    if type(collect_timeout) is not int or collect_timeout < 1:
        raise ValueError(
            f"--robopaint-collect-timeout must be >= 1, got {collect_timeout!r}"
        )
    cs = Path(collect_script).expanduser() if collect_script else None
    dd = Path(data_dir).expanduser() if data_dir else None
    if cs is not None and not cs.is_file():
        raise ValueError(f"collect script missing: {collect_script}")
    if dd is not None and not dd.is_dir():
        raise ValueError(f"data directory missing: {data_dir}")
    return (
        cs.resolve(strict=True) if cs is not None else None,
        dd.resolve(strict=True) if dd is not None else None,
    )


class RoboPaintEnvClient:
    """Thin adapter over ``rcb_client.Robot`` with strict endpoint binding and live grading."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        client: Any = None,
        collect_script: Path | str | None = None,
        data_dir: Path | str | None = None,
        collect_timeout: int = DEFAULT_COLLECT_TIMEOUT_S,
    ) -> None:
        if client is None and not base_url:
            raise ValueError("RoboPaintEnvClient requires base_url or client")
        cs, dd = validate_grading_args(collect_script, data_dir, collect_timeout)
        self.collect_script, self.data_dir, self.collect_timeout = (
            cs,
            dd,
            collect_timeout,
        )
        self.grading_episode: str | None = None
        self._collect_slot: _CollectSlot | None = None
        if dd is not None:
            fp = dd / "final.json"
            if fp.is_file():
                try:
                    raw_final = json.loads(fp.read_text("utf-8"))
                except (OSError, json.JSONDecodeError) as exc:
                    raise ValueError(
                        f"data directory contains unreadable final.json: {exc}"
                    ) from exc
                if isinstance(raw_final, dict) and raw_final.get("finalized"):
                    raise ValueError(
                        "data directory already contains a finalized episode"
                    )
            self.grading_episode = _episode_id(dd)
            self._collect_slot = _slot_for(dd, self.grading_episode)
            if self._collect_slot.contaminated:
                raise ValueError("RoboPaint data directory reused during grading")
            if self._collect_slot.attempted and _try_load_final(dd) is None:
                raise ValueError(
                    "RoboPaint collect was already attempted for this episode"
                )
        norm, owns = (_norm_url(str(base_url)) if base_url else None), client is None
        resolved = _load_robot_class()(base=norm) if owns else client
        try:
            actual = getattr(resolved, "base", None)
            if (
                norm
                and isinstance(actual, str)
                and actual.strip()
                and _norm_url(actual) != norm
            ):
                raise RuntimeError(
                    f"connected to fallback endpoint {actual!r}, expected {norm!r}"
                )
            spec = resolved.spec()
            if not isinstance(spec, dict):
                raise ValueError(f"/spec must return a dict, got {type(spec).__name__}")
            proto = str(spec.get("protocol", ""))
            if not proto.startswith(SUPPORTED_PROTOCOLS):
                raise ValueError(f"unsupported RoboPaint standard protocol: {proto!r}")
            if "ee_pose" not in spec.get("action_types", {}):
                raise ValueError("RoboPaint service missing ee_pose action")
        except Exception:
            if owns and hasattr(resolved, "close"):
                resolved.close()
            raise
        self.client, self.base_url, self._spec, self.protocol = (
            resolved,
            norm,
            spec,
            proto,
        )
        self.environment_meta = {"protocol": proto, "mode": "standard"}
        self._closed = False

    @property
    def has_local_grader(self) -> bool:
        return self.collect_script is not None and self.data_dir is not None

    @property
    def last_verdict(self) -> dict[str, Any] | None:
        slot = self._collect_slot
        return dict(slot.verdict) if slot and slot.verdict is not None else None

    def spec(self) -> dict[str, Any]:
        return self._spec

    def get_obs(self, **kwargs: Any) -> Any:
        return self.client.get_obs(**kwargs)

    def submit(self, action_type: str, actions: Any, **kwargs: Any) -> Any:
        return self.client.submit(action_type, actions, **kwargs)

    def task_status(self) -> dict[str, Any]:
        snap = _status_dict(self.client.status())
        if self._collect_slot is not None:
            self._collect_slot.last_task_status = dict(snap)
        return snap

    def close(self) -> None:
        if self._closed:
            return
        if self._collect_slot and self._collect_slot.last_task_status is None:
            try:
                self.task_status()
            except Exception as exc:
                logger.warning("RoboPaint /status failed before collect: %s", exc)
        self._closed = True
        if callable(fn := getattr(self.client, "close", None)):
            fn()
