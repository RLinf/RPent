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

"""Exercise the RoboUniverse episode process with a CPU-only operable-env case."""

from __future__ import annotations

import hashlib
import json
import os
import signal
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest

from components.sim.robouniverse.runtime import (
    RoboUniverseGradingError,
    RoboUniverseRuntimeError,
    RoboUniverseSession,
)

pytestmark = pytest.mark.skipif(
    os.name != "posix", reason="Simulator process uses Unix sockets"
)


def test_prim_path_intrinsics_match_the_wrist_camera_role():
    from components.sim.robouniverse.backend import _extract_camera_calibration_entry

    entries = {
        "/World/Right/gripper/Camera": {"K": np.eye(3).tolist()},
        "/World/External": {"K": (2 * np.eye(3)).tolist()},
    }
    for role, expected in (("wrist", 1), ("external", 2)):
        entry = _extract_camera_calibration_entry(entries, {"id": "camera"}, role)
        assert entry["intrinsic_K"][0][0] == expected


_CATALOG = """\
import csv
from pathlib import Path
from types import SimpleNamespace

class RoboUniverseCatalog:
    def __init__(self, root):
        with (Path(root) / "catalog.csv").open() as file:
            self.records = [SimpleNamespace(**record) for record in csv.DictReader(file)]

    def select(self, *, cases):
        return [record for record in self.records if record.case in cases]
"""

_MATERIALIZER = """\
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

class TaskMaterializer:
    def __init__(self, data_root, work_dir, **config):
        self.data_root = Path(data_root)
        self.work_dir = Path(work_dir)
        assert config["verify_sha256"]

    def materialize(self, record):
        task = self.work_dir / record.case
        archive = self.data_root / record.archive
        assert hashlib.sha256(archive.read_bytes()).hexdigest() == record.sha256
        with ZipFile(archive) as source:
            source.extractall(task)
        sim = task / "environment" / "sim"
        workspace = sim / "workspace"
        return SimpleNamespace(
            workspace_dir=workspace,
            runtime_dir=sim / "runtime",
            instruction=(workspace / "instruction.md").read_text(),
            env_spec=json.loads((workspace / "env_spec.json").read_text()),
        )
"""

_BACKEND = """\
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

class Backend:
    def __init__(self):
        self.steps = 0
        marker = os.environ.get("RPENT_FIXTURE_NATIVE_PID")
        if marker:
            child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
            Path(marker).write_text(str(child.pid))

    def reset(self, *, seed):
        self.steps = 0
        self.q = np.full(9, seed, dtype=np.float64)
        return self._observe()

    def _observe(self):
        return {
            "rgb": {
                "front": np.zeros((3, 4, 3), dtype=np.uint8),
                "hand": np.full((3, 4, 3), 255, dtype=np.uint8),
            },
            "proprio": {"joint_position": self.q[::-1]},
            "success": True,
            "private_scene": {"oracle": [1, 2, 3]},
        }

    def step(self, target):
        assert target.dtype == np.float64
        self.steps += 1
        self.q = target * 0.5
        return self._observe()

    def export_evidence(self, directory):
        (directory / "steps.txt").write_text(str(self.steps))
        return {"files": ["steps.txt"]}

    def close(self):
        if os.environ.get("RPENT_FIXTURE_SLOW_SHUTDOWN") == "1":
            import time
            time.sleep(30)

def create_backend(*, workspace, runtime_root, device):
    assert device == 4
    return Backend()

def evaluate(*, run_dir):
    with Path(os.environ["RPENT_FIXTURE_GRADING_LOG"]).open("a") as file:
        print("grader", file=file)
    if os.environ.get("RPENT_FIXTURE_FAIL_GRADING") == "1":
        raise RuntimeError("fixture grader crashed")
    steps = int((run_dir / "steps.txt").read_text())
    return {"verdict": "success" if steps else "inconclusive", "private_score": 123}
"""


@pytest.fixture
def episode_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """Build the task archive and a stand-in for the external data-loader package."""
    data_root = tmp_path / "data"
    data_root.mkdir()
    archive_path = data_root / "fixture.zip"
    workspace = "environment/sim/workspace/"
    spec = {
        "delivery_api": "operable-env/0.1",
        "backend_entrypoint": "fixture_backend:create_backend",
        "evaluator_entrypoint": "fixture_backend:evaluate",
        "instruction_path": "instruction.md",
        "timing": {"control_dt_s": 0.05},
        "reset": {"supported_seeds": [0, 7]},
        "action": {
            "kind": "joint_position_target",
            "names": [f"joint{n}" for n in range(9)],
            "units": ["rad"] * 7 + ["m", "m"],
            "lower": [-2.0] * 9,
            "upper": [2.0] * 9,
        },
        "observation": {
            "joint_names": [f"joint{n}" for n in reversed(range(9))],
            "cameras": [
                {"id": "front", "role": "external", "calibration_path": "camera.json"},
                {"id": "hand", "role": "wrist", "calibration_path": "camera.json"},
            ],
        },
    }
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr(workspace + "env_spec.json", json.dumps(spec))
        archive.writestr(workspace + "instruction.md", "A CPU-only example.")
        archive.writestr(
            workspace + "camera.json", '{"front":{"frame":"world"},"hand":{}}'
        )
        archive.writestr(workspace + "fixture_backend.py", _BACKEND)
    digest = hashlib.sha256(archive_path.read_bytes()).hexdigest()
    (data_root / "catalog.csv").write_text(
        "case,robot,archive,sha256,bytes\n"
        f"sample,franka,fixture.zip,{digest},{archive_path.stat().st_size}\n"
        f"unrequested,agilex,absent.zip,{digest},0\n",
        encoding="utf-8",
    )

    rlinf_root = os.environ.get("RPENT_TEST_ROBOUNIVERSE_RLINF_ROOT")
    if not rlinf_root:
        rlinf_root = str(tmp_path / "upstream")
        package = Path(rlinf_root) / "rlinf" / "envs" / "sim" / "robouniverse"
        package.mkdir(parents=True)
        for package_dir in [package, *list(package.parents)[:3]]:
            (package_dir / "__init__.py").touch()
        (Path(rlinf_root) / "rlinf" / "__init__.py").write_text(
            'raise RuntimeError("Native workers must not initialize RLinf training")'
        )
        (package / "catalog.py").write_text(_CATALOG)
        (package / "materializer.py").write_text(_MATERIALIZER)

    grading_log = tmp_path / "grading.txt"
    monkeypatch.setenv("RPENT_FIXTURE_GRADING_LOG", str(grading_log))
    return {
        "grading_log": grading_log,
        "runtime": {
            "data_root": data_root,
            "rlinf_root": rlinf_root,
            "sim_python": os.environ.get(
                "RPENT_TEST_ROBOUNIVERSE_SIM_PYTHON", sys.executable
            ),
            "gpu": 4,
        },
    }


def test_session_round_trips_rgb_actions_and_grade_once(episode_files: dict) -> None:
    """Only the selected case's public state crosses IPC and grading waits for finish."""
    log = episode_files["grading_log"]
    session = RoboUniverseSession(
        {"case": "sample", "seed": 7}, 1, **episode_files["runtime"]
    )
    try:
        assert session.get_task_language() == "A CPU-only example."
        meta = session.get_env_meta()
        assert (meta["robot"], meta["case"], meta["seed"]) == ("franka", "sample", 7)
        assert meta["max_episode_steps"] == 1
        assert meta["joint_units"][-2:] == ["m", "m"]
        assert meta["camera_calibration"]["external"]["frame"] == "world"
        initial = session.get_obs()
        assert set(initial) == {"rgb", "joint_position", "step"}
        assert initial["step"] == 0
        assert initial["rgb"]["external"].shape == (3, 4, 3)
        assert initial["rgb"]["wrist"][0, 0, 0] == 255
        np.testing.assert_array_equal(initial["joint_position"], [7.0] * 9)
        assert not log.exists()

        with pytest.raises(ValueError, match="finite"):
            session.step_joints([float("nan")] * 9)
        assert session.get_obs()["step"] == 0
        updated = session.step_joints([20.0] * 9)
        np.testing.assert_array_equal(updated["joint_position"], [1.0] * 9)
        assert updated["step"] == 1
        assert not log.exists()
        with pytest.raises(RuntimeError, match="step limit"):
            session.step_joints([0.0] * 9)
        assert session.finish() == {"verdict": "success"}
        assert session.finish() == {"verdict": "success"}
        assert log.read_text() == "grader\n"
        with pytest.raises(RuntimeError, match="finished"):
            session.step_joints([0.0] * 9)
    finally:
        session.close()
        session.close()


def test_joint_readback_follows_action_order_even_for_equal_widths(episode_files):
    session = RoboUniverseSession({"case": "sample"}, 2, **episode_files["runtime"])
    try:
        target = np.arange(9) / 10
        measured = session.step_joints(target)["joint_position"]
        np.testing.assert_allclose(measured, target * 0.5)
    finally:
        session.close()


def test_session_rejects_an_unpublished_seed(episode_files: dict) -> None:
    """A supplied seed is validated against the selected episode manifest."""
    with pytest.raises(ValueError, match="seed 4"):
        RoboUniverseSession(
            {"case": "sample", "seed": 4}, 2, **episode_files["runtime"]
        )
    assert not episode_files["grading_log"].exists()


def test_grader_exception_cannot_be_treated_as_task_failure(
    episode_files: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed grader is an infrastructure error that is not run twice."""
    monkeypatch.setenv("RPENT_FIXTURE_FAIL_GRADING", "1")
    monkeypatch.setenv("RPENT_FIXTURE_SLOW_SHUTDOWN", "1")
    session = RoboUniverseSession(
        {"case": "sample", "seed": 0}, 2, **episode_files["runtime"]
    )
    try:
        for _ in range(2):
            with pytest.raises(
                RoboUniverseGradingError, match="fixture grader crashed"
            ):
                session.finish()
        assert episode_files["grading_log"].read_text() == "grader\n"
        assert session.reusable_case is None
    finally:
        session.close()


@pytest.mark.skipif(sys.platform != "linux", reason="Uses Linux process state")
def test_close_terminates_a_leftover_simulator_child(
    episode_files: dict, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Closing RPent's session also stops any native process left by the backend."""
    marker = tmp_path / "native.pid"
    monkeypatch.setenv("RPENT_FIXTURE_NATIVE_PID", str(marker))
    session = RoboUniverseSession({"case": "sample"}, 2, **episode_files["runtime"])
    pid = int(marker.read_text())
    stat = Path(f"/proc/{pid}/stat")

    def still_running() -> bool:
        try:
            status = stat.read_text().rpartition(") ")[2].split()[0]
        except (FileNotFoundError, ProcessLookupError):
            return False
        return status != "Z"

    try:
        session.close()
        deadline = time.monotonic() + 2
        while still_running() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert not still_running()
    finally:
        if still_running():
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_simulator_interpreter_can_be_relative_to_the_launch_directory(
    episode_files: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The child changes workspace without losing the configured interpreter."""
    runtime = episode_files["runtime"] | {
        "sim_python": f"bin/{Path(sys.executable).name}"
    }
    monkeypatch.chdir(Path(sys.executable).parent.parent)
    session = RoboUniverseSession({"case": "sample"}, 2, **runtime)
    try:
        assert session.get_obs()["step"] == 0
    finally:
        session.close()


def test_close_releases_only_owned_scratch_and_preserves_output(
    episode_files: dict, tmp_path: Path
) -> None:
    """Worker-owned scratch is removed without deleting explicit recording output."""
    scratch = tmp_path / "pool-worker"
    output = tmp_path / "recordings"
    session = RoboUniverseSession(
        {"case": "sample"},
        2,
        scratch_parent=scratch,
        output_dir=output,
        **episode_files["runtime"],
    )
    try:
        assert len(list(scratch.iterdir())) == 1
        assert session.finish() == {"verdict": "inconclusive"}
    finally:
        session.close()
    assert not list(scratch.iterdir())
    assert len(list(output.glob("*.log"))) == 1


def test_reopen_resets_motion_and_verifier_in_the_same_process(
    episode_files: dict,
) -> None:
    with_case = {"case": "sample"}
    session = RoboUniverseSession(with_case, 2, **episode_files["runtime"])
    try:
        pid = session._process.pid
        session.step_joints(np.zeros(9))
        assert session.finish() == {"verdict": "success"}
        assert session.reusable_case == "sample"
        session.reopen({**with_case, "seed": 7}, 1)
        assert session._process.pid == pid
        assert session.get_env_meta()["seed"] == 7
        assert session.get_env_meta()["max_episode_steps"] == 1
        assert session.get_obs()["step"] == 0
        np.testing.assert_array_equal(
            session.get_obs()["joint_position"], np.full(9, 7)
        )
        assert session.finish() == {"verdict": "inconclusive"}
        assert episode_files["grading_log"].read_text() == "grader\ngrader\n"
    finally:
        session.close()
    assert session.reusable_case is None


def test_closed_interpreter_is_replaced_before_the_next_episode(
    episode_files, monkeypatch
):
    from robots.robouniverse.r1 import open_episode
    from rpent.r1.scene import SceneCache

    sessions = []

    def create(task, limit, **kwargs):
        session = RoboUniverseSession(task, limit, **episode_files["runtime"])
        sessions.append(session)
        return session

    monkeypatch.setattr(RoboUniverseSession, "from_environment", create)
    scene = SceneCache()
    task = {"case": "sample", "control_space": "joints", "reuse_runtime": True}
    try:
        with open_episode(task, cache=scene):
            pass
        (first,) = sessions
        first.close()
        with pytest.raises(RoboUniverseRuntimeError, match="closed"):
            first.get_camera_rgbd()
        with pytest.raises(RoboUniverseRuntimeError, match="closed"):
            first.probe_success()
        with open_episode({**task, "seed": 7}, cache=scene) as kit:
            assert kit.init_state_id == 7
            assert len(sessions) == 2
    finally:
        scene.close()
