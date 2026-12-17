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

"""Isolate a single RoboUniverse operable environment from the RPent worker."""

from __future__ import annotations

import copy
import os
import pickle
import re
import signal
import subprocess
import tempfile
from multiprocessing import Pipe
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

import numpy as np

from rpent.components.env.isaac import require_isaac_eula

_STARTUP_TIMEOUT_S = 300.0
_OPERATION_TIMEOUT_S = 120.0
_GRADING_TIMEOUT_S = 600.0
_CLOSE_TIMEOUT_S = 10.0


class RoboUniverseRuntimeError(RuntimeError):
    """The simulator process failed to complete a requested operation."""


class RoboUniverseGradingError(RoboUniverseRuntimeError):
    """The official verifier failed to return a valid task verdict."""


def _control_space(task: dict[str, Any]) -> str:
    space = task.get("control_space", "auto")
    if space not in ("auto", "cartesian", "joints"):
        raise ValueError(
            "RoboUniverse control_space must be auto, cartesian, or joints"
        )
    return space


def episode_parameters(task: dict[str, Any], max_episode_steps: int) -> dict[str, Any]:
    """Validate a published task and restrict what reaches the simulator."""
    case = task.get("case")
    if (
        not isinstance(case, str)
        or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", case) is None
    ):
        raise ValueError("RoboUniverse task requires a published case ID")
    robot = task.get("robot")
    if robot not in (None, "franka", "agilex"):
        raise ValueError("Expected a RoboUniverse robot of franka or agilex")
    seed = task.get("seed")
    if seed is not None and (type(seed) is not int or seed < 0):
        raise ValueError("RoboUniverse seed must be a nonnegative integer")
    if type(max_episode_steps) is not int or max_episode_steps <= 0:
        raise ValueError("RoboUniverse max_episode_steps must be a positive integer")
    return {
        "case": case,
        "seed": seed,
        "robot": robot,
        "max_episode_steps": max_episode_steps,
        "control_space": _control_space(task),
    }


class RoboUniverseSession:
    """Own the subprocess for one task and expose its public episode state."""

    def __init__(
        self,
        task: dict[str, Any],
        max_episode_steps: int,
        *,
        data_root: str | Path,
        rlinf_root: str | Path,
        sim_python: str | Path,
        gpu: int | None = None,
        output_dir: str | Path | None = None,
        scratch_parent: str | Path | None = None,
    ) -> None:
        """Start a simulator interpreter and reset the selected published case."""
        episode = episode_parameters(task, max_episode_steps)
        upstream = Path(rlinf_root).expanduser().resolve()
        bridge = upstream / "rlinf" / "envs" / "sim" / "robouniverse"
        if (
            not (bridge / "catalog.py").is_file()
            or not (bridge / "materializer.py").is_file()
        ):
            raise ValueError(
                f"RLinf checkout at {upstream} lacks RoboUniverse catalog and materializer"
            )

        device = 0 if gpu is None else gpu
        if type(device) is not int or device < 0:
            raise ValueError("Invalid device index")
        env = dict(os.environ)
        interpreter = os.path.expanduser(os.fspath(sim_python))
        if os.sep in interpreter:
            interpreter = os.path.abspath(interpreter)

        scratch = Path(scratch_parent).resolve() if scratch_parent else None
        if scratch is not None:
            scratch.mkdir(parents=True, exist_ok=True)
        self._connection: Connection | None = None
        self._process: subprocess.Popen[bytes] | None = None
        self._directory = tempfile.TemporaryDirectory(
            prefix="rpent-robouniverse-", dir=scratch
        )
        work_dir = Path(self._directory.name)

        kit_cache = work_dir / "kit"
        kit_cache.mkdir()
        sensor_dir = work_dir / "sensors"
        sensor_dir.mkdir()
        env.update(
            OMNI_KIT_USER_CACHE=str(kit_cache),
            EMBODY_SIM_GPU=str(device),
            RPENT_R1_CAMERA_DIR=str(sensor_dir),
        )
        # Kit reads extension options from sys.argv, including in spawned backends.
        extension = Path(__file__).resolve().with_name("kit")
        self._log_path = work_dir / "simulator.log"
        if output_dir is not None:
            logs = Path(output_dir).expanduser().resolve()
            self._log_path = logs / f"{work_dir.name}.log"

        try:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            self._connection, child = Pipe()
            env["RPENT_R1_CHANNEL"] = str(child.fileno())
            with child, self._log_path.open("wb") as log:
                self._process = subprocess.Popen(
                    [
                        interpreter,
                        os.fspath(Path(__file__).with_name("backend.py").resolve()),
                        "--ext-folder",
                        str(extension),
                        "--enable",
                        "rpent.rgbd",
                    ],
                    env=env,
                    cwd=work_dir,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    pass_fds=(child.fileno(),),
                    start_new_session=True,
                )
            opened = self._request(
                "open",
                {
                    **episode,
                    "data_root": str(Path(data_root).expanduser().resolve()),
                    "rlinf_root": str(upstream),
                    "work_dir": str(work_dir),
                    "device": device,
                },
                timeout=_STARTUP_TIMEOUT_S,
            )
            self._set_episode(opened)
        except BaseException:
            self.close()
            raise

    @classmethod
    def from_environment(
        cls,
        task: dict[str, Any],
        max_episode_steps: int,
        *,
        output_dir: Path | str | None = None,
    ):
        """Read launch paths only from the simulator host."""
        require_isaac_eula()
        names = (
            "ROBOUNIVERSE_DATA_ROOT",
            "ROBOUNIVERSE_RLINF_ROOT",
            "ROBOUNIVERSE_SIM_PYTHON",
        )
        missing = [name for name in names if not os.environ.get(name)]
        if missing:
            raise RuntimeError("Missing simulator settings: " + ", ".join(missing))
        return cls(
            task,
            max_episode_steps,
            data_root=os.environ[names[0]],
            rlinf_root=os.environ[names[1]],
            sim_python=os.environ[names[2]],
            gpu=int(os.environ.get("EMBODY_SIM_GPU", "0")),
            output_dir=output_dir,
        )

    def _set_episode(self, opened: dict[str, Any]) -> None:
        self._metadata = opened["metadata"]
        self._instruction = opened["instruction"]
        self._observation = opened["observation"]
        self._limit = self._metadata["max_episode_steps"]
        self._lower = np.asarray(self._metadata["action_lower"], dtype=np.float64)
        self._upper = np.asarray(self._metadata["action_upper"], dtype=np.float64)
        self._verdict: str | None = None
        self._grading_error: RoboUniverseGradingError | None = None

    @property
    def reusable_case(self) -> str | None:
        """Identify the loaded case while the native process can accept a reset."""
        if (
            self._connection is None
            or self._process is None
            or self._process.poll() is not None
        ):
            return None
        return self._metadata["case"]

    def reopen(self, task: dict[str, Any], max_episode_steps: int) -> None:
        """Reset a loaded case and start a fresh episode in the same process."""
        episode = episode_parameters(task, max_episode_steps)
        if episode["case"] != self._metadata["case"]:
            raise ValueError("A RoboUniverse process can only reset its loaded case")
        if episode["robot"] not in (None, self._metadata["robot"]):
            raise ValueError(
                f"Case {episode['case']!r} belongs to {self._metadata['robot']!r}"
            )
        opened = self._request("reset", episode, timeout=_STARTUP_TIMEOUT_S)
        self._set_episode(opened)

    def _request(
        self,
        operation: str,
        value: Any = None,
        *,
        timeout: float = _OPERATION_TIMEOUT_S,
    ) -> Any:
        connection = self._connection
        if connection is None:
            raise RoboUniverseRuntimeError("RoboUniverse episode is closed")
        try:
            connection.send((operation, value))
            if not connection.poll(timeout):
                raise TimeoutError(f"Simulator timeout after {timeout}s")
            reply = connection.recv()
        except (EOFError, OSError, ValueError, pickle.UnpicklingError) as exc:
            self._disconnect(graceful=False)
            raise RoboUniverseRuntimeError(
                f"RoboUniverse {operation} did not complete. Simulator log {self._log_path}"
            ) from exc
        error = reply.get("error")
        if error:
            self._disconnect(graceful=False)
            error_type, message = error
            if operation in ("open", "reset") and error_type == "ValueError":
                raise ValueError(message)
            if operation == "finish":
                raise RoboUniverseGradingError(f"{error_type}: {message}")
            raise RoboUniverseRuntimeError(
                f"RoboUniverse {operation}: {error_type}: {message}"
            )
        return reply["result"]

    def get_task_language(self) -> str:
        """Return the published task instruction."""
        return self._instruction

    def get_env_meta(self) -> dict[str, Any]:
        """Return the action specification and public calibration."""
        return copy.deepcopy(self._metadata)

    def get_obs(self) -> dict[str, Any]:
        """Return the latest two RGB views, proprioception, and step index."""
        return self._observation

    def get_camera_rgbd(self) -> dict[str, dict[str, Any]]:
        """Return live depth_m, intrinsic_K, and camera_to_world for the current observation."""
        return self._request("rgbd")

    def step_joints(self, target: Any) -> dict[str, Any]:
        """Apply one finite joint position vector within the published limits."""
        if self._verdict is not None or self._grading_error is not None:
            raise RuntimeError("RoboUniverse episode has finished")
        if self._observation["step"] >= self._limit:
            raise RuntimeError("RoboUniverse episode reached its step limit")
        action = np.asarray(target, dtype=np.float64)
        if action.shape != self._lower.shape or not np.all(np.isfinite(action)):
            raise ValueError(
                f"Expected {self._lower.size} finite RoboUniverse joint targets"
            )
        action = np.clip(action, self._lower, self._upper)
        # Pass scalars across Python runtimes, where NumPy versions can differ.
        self._observation = self._request("step", action.tolist())
        return self._observation

    def probe_success(self) -> bool:
        """Check native evidence without committing an intermediate failure."""
        if self._verdict is not None:
            return self._verdict == "success"
        if self._grading_error is not None:
            raise self._grading_error
        result = self._request("probe_success", timeout=_GRADING_TIMEOUT_S)
        if isinstance(result, dict) and result.get("confirmed_success") is True:
            self._verdict = "success"
            return True
        return False

    def finish(self) -> dict[str, str]:
        """Run the task verifier at most once and return the cached verdict."""
        if self._grading_error is not None:
            raise self._grading_error
        if self._verdict is None:
            try:
                self._verdict = self._request("finish", timeout=_GRADING_TIMEOUT_S)
            except RoboUniverseGradingError as exc:
                self._grading_error = exc
                raise
        return {"verdict": self._verdict}

    def _disconnect(self, *, graceful: bool) -> None:
        connection, self._connection = self._connection, None
        process, self._process = self._process, None
        try:
            if graceful and connection is not None and process is not None:
                try:
                    connection.send(("close", None))
                    process.wait(timeout=_CLOSE_TIMEOUT_S)
                except (OSError, subprocess.TimeoutExpired):
                    pass
        finally:
            if process is not None:
                # Packaged backends may start a separate Kit process in this group.
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
            if connection is not None:
                connection.close()

    def close(self) -> None:
        """Close the simulator and remove its per-episode working directory."""
        try:
            self._disconnect(graceful=True)
        finally:
            self._directory.cleanup()
