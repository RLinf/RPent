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

"""RoboPaint single-attempt Unity data, terminal export, cleanup, and control tests."""

import hashlib
import io
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Thread
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest
import yaml
from PIL import Image
from scipy.spatial.transform import Rotation

from robots.rl.envs import robopaint
from robots.rl.envs.robopaint import (
    CANVAS_SIZE,
    PAPER_RGB,
    TABLE_HEIGHT_ABOVE_BASE_M,
    LocalRoboPaintEnv,
    RoboPaintError,
    RoboPaintRLPrimitives,
    brush_coordinates,
    brush_orientation,
    clean_painting_cm_payload,
    cleanup_killed_worker,
    flange_orientation,
)
from robots.rl.geometry import display_shape, encode_png
from robots.rl.units import CENTIMETERS


def _png(color=PAPER_RGB, *, size=CANVAS_SIZE, image_format="PNG"):
    stream = io.BytesIO()
    Image.new("RGB", size, color).save(stream, format=image_format)
    return stream.getvalue()


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _export(root, *, canvas=None, **metadata):
    directory = root / uuid4().hex
    directory.mkdir(parents=True)
    canvas = _png() if canvas is None else canvas
    fields = {
        "episode_guid": directory.name,
        "action_count": 1,
        "terminal_status": "submitted",
        "explicit_submission": True,
        "submission_integrity": True,
        "saved_utc": datetime.now(timezone.utc).isoformat(),
        "physical_sha256": _digest(canvas),
        **metadata,
    }
    (directory / "canvas.png").write_bytes(canvas)
    (directory / "metadata.json").write_text(json.dumps(fields), encoding="utf-8")
    return directory


@pytest.fixture
def flight(monkeypatch, tmp_path):
    reference = _png((75, 112, 134))
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    (dataset / "reference.png").write_bytes(reference)
    player = tmp_path / "AgentArk.x86_64"
    player.touch()
    monkeypatch.setenv("ROBOPAINT_DATASET_ROOT", str(dataset))
    monkeypatch.setenv("AGENTARK_ENV_PATH", str(player))
    monkeypatch.setattr(robopaint, "_process_ids", list)
    identity = robopaint._ProcessIdentity(100, 100, 1)
    monkeypatch.setattr(robopaint, "_process_identity", lambda pid: identity)
    task = {
        "task_name": "test-paint",
        "dataset_version": "robo-unit-v1",
        "reference_image": "reference.png",
        "reference_sha256": _digest(reference),
        "max_steps_per_attempt": 2,
        "seed": 107,
    }
    views = tuple(np.full((720, 960, 3), pixel, dtype=np.uint8) for pixel in (31, 17))
    instances = []

    def observation(status):
        return {
            4: {
                "vis": views,
                "step_msg": (
                    "Actual flange position_m=[-0.080179,0.450221,0.061349], "
                    "orientation_xyzw=[0.0006029,0.9999998,0,0]. "
                    f"Simulated time=1.23456789 s. Action status={status}."
                ),
            }
        }

    class ArkEnv:
        def __init__(self, cfg):
            instances.append(self)
            settings = cfg["env_config_overrides"]
            self.directory = Path(settings["task_params"]["canvas_output_directory"])
            self.sub_env = SimpleNamespace(env=SimpleNamespace(_process=identity))
            self.actions = []
            self.close_count = 0
            self.limit = settings["max_steps_per_attempt"]
            self.close_exports_invalid = False
            self.step_error = None
            self.next_status = "motion_complete"
            data_on_disk = (
                Path(settings["task_params"]["reference_directory"]) / "reference.png"
            )
            assert data_on_disk.read_bytes() == reference
            assert settings["max_attempts"] == 1

        def reset(self, *, task_name, group_seed, env_id, max_attempts):
            assert (task_name, group_seed, env_id, max_attempts) == (
                "RobotPainting",
                107,
                0,
                1,
            )
            return observation("ready"), {
                "attempt": {"done": False},
                "rollout": {"success": False, "truncated": False},
            }

        def step(self, actions):
            [(uid, action)] = actions.items()
            assert uid == 4
            call = json.loads(
                action.removeprefix("<tool_call>").removesuffix("</tool_call>")
            )
            self.actions.append(call)
            if self.step_error is not None:
                raise self.step_error
            explicit = call["name"] == "SubmitPainting"
            done = explicit or len(self.actions) == self.limit
            if explicit:
                _export(self.directory, action_count=len(self.actions))
            return (
                observation(self.next_status),
                {},
                {"__all__": done},
                {"attempt": {"done": done, "success": explicit}},
            )

        def close(self):
            self.close_count += 1
            if self.close_exports_invalid:
                _export(self.directory, physical_sha256="invalid")
            elif (
                len(self.actions) == self.limit
                and self.actions[-1]["name"] != "SubmitPainting"
            ):
                _export(
                    self.directory,
                    terminal_status="quit_boundary",
                    action_count=self.limit + 1,
                    explicit_submission=False,
                    submission_integrity=False,
                )

    packages = {
        "agent_ark": SimpleNamespace(__path__=[]),
        "agent_ark.ark_env": SimpleNamespace(__path__=[]),
        "agent_ark.ark_env.ark_env": SimpleNamespace(ArkEnv=ArkEnv),
    }
    for name, module in packages.items():
        monkeypatch.setitem(sys.modules, name, module)
    scores = []

    def score_canvas(*args, **kwargs):
        scores.append(kwargs["canvas"])
        return {"reward": 0.25, "reward_components": {"color": 0.2}}

    monkeypatch.setitem(
        sys.modules,
        "robots.rl.reward.client",
        SimpleNamespace(score_canvas=score_canvas),
    )
    scratch = tmp_path / "worker"
    scratch.mkdir()
    output = tmp_path / "output"

    def open_session(
        task,
        reward_endpoint="http://localhost:5000",
        *,
        record_artifacts=True,
        **kwargs,
    ):
        return LocalRoboPaintEnv(
            task,
            scratch,
            record_artifacts=record_artifacts,
            output_dir=output,
            reward_endpoint=reward_endpoint,
            **kwargs,
        )

    return SimpleNamespace(
        task=task,
        root=dataset,
        sessions=instances,
        open=open_session,
        output=output,
        scores=scores,
    )


def test_reference_flange_and_base():
    reference = [-0.092375, 0.701060, 0.430403, -0.561013]
    measured = Rotation.from_euler("xyz", brush_orientation(reference))
    expected = Rotation.from_euler("xyz", [np.pi, 0.0, 2.618191])
    assert (measured.inv() * expected).magnitude() < 1e-4
    restored = Rotation.from_quat(flange_orientation(measured.as_euler("xyz")))
    assert (restored.inv() * Rotation.from_quat(reference)).magnitude() < 1e-4
    frame = brush_coordinates()
    np.testing.assert_allclose(frame.points([1, 2, 3]), [2, -1, 3])
    assert frame.tcp == "native_flange"
    assert frame.table_height_m == pytest.approx(TABLE_HEIGHT_ABOVE_BASE_M)


@pytest.mark.parametrize(
    ("shape", "target"), [((720, 960), (384, 512)), ((725, 1024), (362, 512))]
)
def test_image_transport_preserves_aspect(shape, target):
    rgb = np.zeros((*shape, 3), dtype=np.uint8)
    assert display_shape(shape, 512) == target
    with Image.open(io.BytesIO(encode_png(rgb, size=target[::-1]))) as image:
        assert image.size == target[::-1]


def test_built_in_config_matches_official_unity_physics(tmp_path):
    # RoboPaintBench 67e9adbb benchmarks/golden_gate/eval.yaml, env_cfg.
    official = yaml.safe_load(
        """
        task_type: RLTask
        no_graphics: false
        unity_start_timeout_s: 1800
        additional_args: [-screen-fullscreen, "0", -screen-width, "1280", -screen-height, "720"]
        runtime_sandbox:
          enabled: true
          auto_prepare: true
          pool_size: 1
          runtime_platform: linux
          shared_task_store_path: AGENTARK_TASK_STORE_PATH
          pool_root: ROBOTPAINTING_RUN_DIR/runtime
          link_mode: auto
        env_config_overrides:
          override_by_task: true
          num_parallel_envs: 1
          obs_mode: decision
          width: 960
          height: 720
          engine_para: {time_scale: 1}
          max_attempts: 3
          max_steps_per_attempt: 96
          reroll_group_seed_on_same_task: false
          task_params:
            reference_mode: image
            brush_mode: fixed
            pigment_mode: infinite
            physics_frequency_hz: 480
            grip_force_limit_newtons: 35
            board_mode: fixed
            save_canvas_enabled: true
            canvas_output_directory: ROBOTPAINTING_RUN_DIR/paintings
            reference_directory: ROBOTPAINTING_RUN_DIR/inputs
            reference_filenames: [GoldenGateBridge_reference.png]
            painting_goal_filename: painting_goal.txt
          env_wrapper_cfg:
            attempt_initial_images: [ROBOTPAINTING_RUN_DIR/inputs/GOLDEN_GATE_IMAGE]
            context_manager:
              messages: {include_images: true, append_only: true, return_mode: delta}
        """
    )
    player = tmp_path / "Player/AgentArk.x86_64"
    run = tmp_path / "episode"
    mods = player.parent / "AgentArk_Data/Resources/Mods"
    settings = official["env_config_overrides"]
    settings.update(max_attempts=1, virtual_display=False, virtual_display_force=False)
    settings["task_params"].update(
        canvas_output_directory=str(run / "paintings"),
        reference_directory=str(run / "inputs"),
        reference_filenames=["reference.png"],
    )
    wrapper = settings["env_wrapper_cfg"]
    wrapper["attempt_initial_images"] = [str(run / "inputs/reference.png")]
    wrapper["context_manager"]["messages"].update(
        enabled=False, only_return_messages=False
    )
    wrapper["context_manager"]["history"] = {"max_history_attempts": 0}
    official["runtime_sandbox"].update(
        shared_task_store_path=str(mods / "all_tasks"), pool_root=str(run / "runtime")
    )
    official["additional_args"] += [
        "-force-glcore33",
        "-logFile",
        str(run / "player.log"),
    ]
    official.update(
        env_path=str(player),
        mod_path=str(mods),
        unity_start_timeout_s=120,
        unity_start_max_attempts=1,
        base_port=29012,
        base_port_stride=1,
        base_port_max_tries=4,
        auto_port_scan=False,
    )
    assert (
        robopaint._unity_config(player, run, 96, robopaint._slot_ports(29000, 3, 4))
        == official
    )


@pytest.mark.parametrize(
    "kind",
    [
        "wrong-hash",
        "wrong-dimensions",
        "jpeg",
        "absolute",
        "parent",
        "missing",
        "official",
    ],
)
def test_training_open_validates_dataset_before_unity(flight, kind):
    task = dict(flight.task)
    if kind in {"wrong-dimensions", "jpeg"}:
        data = (
            _png(size=(1024, 724))
            if kind == "wrong-dimensions"
            else _png(image_format="JPEG")
        )
        (flight.root / "reference.png").write_bytes(data)
        task["reference_sha256"] = _digest(data)
    elif kind == "wrong-hash":
        (flight.root / "reference.png").write_bytes(_png((4, 5, 6)))
    elif kind == "absolute":
        task["reference_image"] = (flight.root / "reference.png").as_posix()
    elif kind == "parent":
        task["reference_image"] = "../dataset/reference.png"
    elif kind == "missing":
        task.pop("reference_image")
    else:
        task = {"task_name": "golden_gate"}
    with pytest.raises(RoboPaintError) as error:
        flight.open(task)
    assert error.value.retryable is False
    assert flight.sessions == []


def test_root_escape_via_symlink_is_rejected(flight):
    target = flight.root.parent / "outside.png"
    target.write_bytes((flight.root / "reference.png").read_bytes())
    try:
        (flight.root / "alias.png").symlink_to(target)
    except OSError as exc:
        pytest.skip(f"Cannot create symlink in this environment: {exc}")
    with pytest.raises(RoboPaintError, match="must resolve to a file inside") as error:
        flight.open({**flight.task, "reference_image": "alias.png"})
    assert error.value.retryable is False
    assert flight.sessions == []


def test_subject_mask_and_reference_bytes_share_validated_dataset(flight):
    data = _png((60, 60, 60))
    (flight.root / "mask.png").write_bytes(data)
    task = {**flight.task, "subject_mask": "mask.png"}
    with pytest.raises(RoboPaintError, match="SHA-256"):
        flight.open(task)
    env = flight.open({**task, "subject_mask_sha256": _digest(data)})
    try:
        assert env.subject_mask == data
        assert _digest(env.reference) == flight.task["reference_sha256"]
    finally:
        env.close()


@pytest.mark.parametrize("mode", ["submit", "step-limit"])
def test_native_terminal_validates_and_exposes_exact_png(flight, mode):
    env = flight.open(flight.task)
    (ark,) = flight.sessions
    try:
        env.step("MoveFlange", {})
        assert env.attempt_actions == 1
        assert not env.episode_ended
        assert env.terminal_result is None
        terminal = "SubmitPainting" if mode == "submit" else "MoveFlange"
        env.step(terminal, {})
        assert env.episode_ended
        canvas = (flight.output / "native" / "canvas.png").read_bytes()
        assert canvas == env.canvas_bytes == _png()
        reason = "submit_painting" if mode == "submit" else "environment_step_limit"
        assert env.terminal_result == {
            "termination_reason": reason,
            "canvas_sha256": _digest(canvas),
            "reward": 0.25,
            "reward_components": {"color": 0.2},
        }
        assert len(flight.scores) == 1 and flight.scores[0] is env.canvas_bytes
        with pytest.raises(RoboPaintError, match="session already ended"):
            env.step(terminal, {})
    finally:
        env.close()
        env.close()
    assert ark.close_count == 1
    assert not env.directory.exists()


def test_close_releases_without_validating_or_scoring_possible_quit_artwork(flight):
    env = flight.open(flight.task)
    (ark,) = flight.sessions
    ark.close_exports_invalid = True
    env.close()
    assert ark.close_count == 1
    assert env.canvas_bytes is env.terminal_result is None
    assert flight.scores == []
    assert not env.directory.exists()
    assert not (flight.output / "native/canvas.png").exists()


def test_open_requires_a_reward_endpoint(flight):
    with pytest.raises(RoboPaintError, match="requires a reward endpoint") as exc:
        flight.open(flight.task, reward_endpoint="")
    assert exc.value.retryable is False
    assert flight.sessions == []


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Unity runs on Linux")
def test_unrecorded_actions_leave_no_rpent_step_logs_or_fsync(flight, monkeypatch):
    def fsync(fd):
        pytest.fail(
            f"RoboPaint called fsync on FD {fd} with artifact recording disabled"
        )

    monkeypatch.setattr(os, "fsync", fsync)
    env = flight.open(flight.task, record_artifacts=False)
    try:
        existing = set(env.directory.rglob("*"))
        assert (env.directory / "player.log").resolve() == Path("/dev/null")
        env.step("MoveFlange", {})
        assert set(env.directory.rglob("*")) == existing
        assert not flight.output.exists()
    finally:
        env.close()


def test_export_waits_for_the_original_physical_canvas(tmp_path, monkeypatch):
    monkeypatch.setattr(robopaint, "_EXPORT_TIMEOUT_S", 1.0)
    original = _png((138, 67, 42))
    started = datetime.now(timezone.utc)

    def export_after_unity_write():
        time.sleep(0.06)
        _export(tmp_path, canvas=original)

    export = Thread(target=export_after_unity_write)
    export.start()
    try:
        canvas, digest, _ = robopaint._read_export(
            tmp_path, robopaint._ExportReason.EXPLICIT_SUBMIT, 1, started
        )
    finally:
        export.join()
    assert canvas == original
    assert digest == _digest(original)


def test_unconfirmed_physical_action_cannot_repeat(flight):
    env = flight.open(flight.task)
    (ark,) = flight.sessions
    ark.step_error = TimeoutError("Unity connection dropped")
    try:
        with pytest.raises(RoboPaintError, match="uncertain execution") as failure:
            env.step("MoveFlange", {})
        assert failure.value.retryable is True
        with pytest.raises(RoboPaintError, match="open a new session") as repeated:
            env.step("MoveFlange", {})
        assert repeated.value.retryable is False
        assert len(ark.actions) == 1
    finally:
        env.close()


@pytest.mark.parametrize(
    ("reward", "success"),
    [(0.0, False), (0.49, False), (0.5, True), (1.0, True)],
)
def test_score_and_success_kept_separate_from_step_limit(
    flight, monkeypatch, reward, success
):
    calls = []

    def score_canvas(endpoint, **kwargs):
        calls.append((endpoint, kwargs))
        return {"reward": reward, "reward_components": {"color": 0.1}}

    monkeypatch.setitem(
        sys.modules,
        "robots.rl.reward.client",
        SimpleNamespace(score_canvas=score_canvas),
    )
    env = flight.open(flight.task, reward_endpoint="http://localhost:5000")
    primitives = RoboPaintRLPrimitives(
        env=env, sam3_client=None, check_cancelled=lambda: None
    )
    try:
        env.step("MoveFlange", {})
        assert primitives.episode_ended is False
        assert primitives.native_success() is False
        env.step("MoveFlange", {})
        assert primitives.episode_ended is True
        assert primitives.native_success() is success
        assert primitives.terminal_flags({}) == {"terminated": False, "truncated": True}
        assert env.terminal_result["reward"] == reward
        assert env.terminal_result["termination_reason"] == "environment_step_limit"
        [(endpoint, call)] = calls
        assert endpoint == "http://localhost:5000"
        assert call["canvas"] is env.canvas_bytes
        assert call["reference"] is env.reference
        assert call["subject_mask"] is None
    finally:
        env.close()


@pytest.mark.parametrize(
    "bad", [None, False, "0.3", float("nan"), float("inf"), 1.01, -0.01]
)
def test_bad_native_terminal_reward_latches_deterministic_error(
    flight, monkeypatch, bad
):
    def score_canvas(*args, **kwargs):
        return {"reward": bad, "reward_components": {}}

    monkeypatch.setitem(
        sys.modules,
        "robots.rl.reward.client",
        SimpleNamespace(score_canvas=score_canvas),
    )
    env = flight.open(flight.task, reward_endpoint="http://localhost:5000")
    primitives = RoboPaintRLPrimitives(
        env=env, sam3_client=None, check_cancelled=lambda: None
    )
    try:
        with pytest.raises(RoboPaintError, match="Expected finite reward") as error:
            primitives.submit_painting()
        assert error.value.retryable is False
        assert primitives.infrastructure_error["kind"] == "invalid_reward"
        assert primitives.infrastructure_error["retryable"] is False
        assert env.terminal_result is None
    finally:
        env.close()


@pytest.mark.parametrize(
    ("end", "status", "total", "accepted"),
    [
        (robopaint._ExportReason.STEP_LIMIT, "reset_boundary", 1, True),
        (robopaint._ExportReason.STEP_LIMIT, "reset_boundary", 2, False),
        (robopaint._ExportReason.STEP_LIMIT, "quit_boundary", 1, True),
        (robopaint._ExportReason.STEP_LIMIT, "quit_boundary", 2, True),
        (robopaint._ExportReason.STEP_LIMIT, "quit_boundary", 3, False),
        (robopaint._ExportReason.EXPLICIT_SUBMIT, "submitted", 1, True),
        (robopaint._ExportReason.EXPLICIT_SUBMIT, "submitted", 2, False),
        (robopaint._ExportReason.EXPLICIT_SUBMIT, "quit_boundary", 1, False),
    ],
)
def test_artwork_metadata_action_identity(
    tmp_path, monkeypatch, end, status, total, accepted
):
    monkeypatch.setattr(robopaint, "_EXPORT_TIMEOUT_S", 0.09)
    monkeypatch.setattr(robopaint, "_EXPORT_SETTLE_S", 0.02)
    started = datetime.now(timezone.utc)
    _export(tmp_path, saved_utc=(started - timedelta(seconds=5)).isoformat())
    _export(
        tmp_path,
        action_count=total,
        terminal_status=status,
        explicit_submission=status == "submitted",
        submission_integrity=status == "submitted",
    )
    if accepted:
        canvas, sha, raw = robopaint._read_export(tmp_path, end, 1, started)
        assert canvas == _png()
        assert sha == _digest(canvas)
        assert json.loads(raw)["terminal_status"] == status
    else:
        with pytest.raises(RoboPaintError, match="found 0") as error:
            robopaint._read_export(tmp_path, end, 1, started)
        assert error.value.retryable is False


@pytest.mark.parametrize(
    "invalid", ["duplicates", "digest", "size", "guid", "integrity", "escape"]
)
def test_reject_terminal_artwork_corruption(tmp_path, monkeypatch, invalid):
    monkeypatch.setattr(robopaint, "_EXPORT_TIMEOUT_S", 0.09)
    monkeypatch.setattr(robopaint, "_EXPORT_SETTLE_S", 0.02)
    started = datetime.now(timezone.utc)
    expected = {
        "duplicates": "canvas_uniqueness",
        "digest": "canvas_sha256",
        "size": "invalid_png",
        "guid": "canvas_uniqueness",
        "integrity": "canvas_uniqueness",
        "escape": "canvas_path",
    }
    options = {
        "digest": {"physical_sha256": "0" * 64},
        "size": {"canvas": _png(size=(512, 384))},
        "guid": {"episode_guid": "INVALID-GUID"},
        "integrity": {"submission_integrity": "true"},
    }
    canvas_dir = tmp_path / "requested"
    candidate = _export(canvas_dir, **options.get(invalid, {}))
    if invalid == "duplicates":
        _export(canvas_dir)
    elif invalid == "escape":
        outside = tmp_path / "outside.png"
        source = candidate / "canvas.png"
        source.rename(outside)
        try:
            source.symlink_to(outside)
        except OSError as exc:
            pytest.skip(f"Cannot create symlink in this environment: {exc}")
    with pytest.raises(RoboPaintError) as error:
        robopaint._read_export(
            canvas_dir, robopaint._ExportReason.EXPLICIT_SUBMIT, 1, started
        )
    assert error.value.kind == expected[invalid]
    assert error.value.retryable is False


@pytest.mark.skipif(
    not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal"),
    reason="Requires Linux CPython with pidfd support",
)
@pytest.mark.parametrize(
    "registered", [False, True], ids=["startup-window", "registered"]
)
def test_cleanup_reaps_only_private_unity_process_session(tmp_path, registered):
    worker = tmp_path / "worker"
    directory = worker / "episode-paint"
    directory.mkdir(parents=True)
    log_file = directory / "player.log"
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    sleeper = "import time; time.sleep(20)"
    script = (
        "import signal, subprocess, sys, time; "
        "child = subprocess.Popen([sys.executable, '-c', sys.argv[1]]); "
        "signal.signal(signal.SIGTERM, lambda *_: (child.wait(timeout=4), sys.exit())); "
        "print(child.pid, flush=True); time.sleep(20)"
    )
    with (
        subprocess.Popen(
            [sys.executable, "-c", script, sleeper, "-logFile", str(log_file)],
            stdout=subprocess.PIPE,
            start_new_session=True,
        ) as unity,
        subprocess.Popen(
            [sys.executable, "-c", sleeper, str(log_file), "-logFile"],
            start_new_session=True,
        ) as unrelated,
    ):
        try:
            child = int(unity.stdout.readline())
            assert robopaint._process_identity(child).sid == unity.pid
            if registered:
                owner = robopaint._process_identity(unity.pid)
                (directory / "active_unity.json").write_text(
                    json.dumps(
                        {
                            "pid": owner.pid,
                            "sid": owner.sid,
                            "start_time_ticks": owner.start_time_ticks,
                            "episode_dir": str(directory),
                            "log_file": str(log_file),
                        }
                    ),
                    encoding="utf-8",
                )
            for _ in range(2):
                cleanup_killed_worker(
                    worker, port_base=port, port_slot=0, port_stride=1
                )
            assert unity.wait(timeout=3) is not None
            assert robopaint._process_identity(child) is None
            assert unrelated.poll() is None
            assert not worker.exists()
        finally:
            unrelated.terminate()
            if unity.poll() is None:
                unity.kill()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux worker cleanup")
def test_occupied_slot_preserves_worker_scratch_for_inspection(tmp_path):
    worker = tmp_path / "worker"
    worker.mkdir()
    with socket.socket() as port:
        port.bind(("127.0.0.1", 0))
        port.listen()
        bound = port.getsockname()[1]
        with pytest.raises(RuntimeError, match=f"port {bound} is still occupied"):
            cleanup_killed_worker(worker, port_base=bound, port_slot=0, port_stride=1)
    assert worker.exists()


def test_contact_stall_still_allows_scored_submission(flight, monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "robots.rl.reward.client",
        SimpleNamespace(
            score_canvas=lambda *args, **kwargs: {
                "reward": 0.8,
                "reward_components": {"color": 0.5},
            }
        ),
    )
    env = flight.open(
        {**flight.task, "max_steps_per_attempt": 12},
        reward_endpoint="http://localhost:5000",
    )
    (ark,) = flight.sessions
    primitives = RoboPaintRLPrimitives(
        env=env, sam3_client=None, check_cancelled=lambda: None
    )
    command = SimpleNamespace(
        xyz=[0.450221, 0.080179, 0.081349], orientation_rpy=None, duration_s=2.0
    )
    ark.next_status = "contact_protection"
    try:
        assert (
            primitives.execute_waypoints([command]).data["status"]
            == "contact_protection"
        )
        for count in range(1, 7):
            receipt = primitives.execute_waypoints([command]).data
            assert primitives.contact_blocked is (count == 6)
        assert receipt["status"] == "partial"
        assert "submit_painting" in receipt["feedback"]["protection"]
        assert primitives.execute_waypoints([command]).data["status"] == "partial"
        assert len(ark.actions) == 7
        ark.next_status = "submitted"
        assert primitives.submit_painting().data["status"] == "ok"
        assert len(ark.actions) == 8
        assert primitives.terminal_result["reward"] == 0.8
    finally:
        env.close()


def test_robo_paint_receipt_rounds_centimetres_and_eagerly_encodes_only_requested_views(
    flight,
):
    env = flight.open(flight.task)
    primitives = RoboPaintRLPrimitives(
        env=env, sam3_client=None, check_cancelled=lambda: None
    )
    primitives.display_size = 512
    cmd = SimpleNamespace(
        xyz=[0.450221, 0.080179, 0.061349], orientation_rpy=None, duration_s=2.0
    )
    try:
        batch = primitives.execute_waypoints([cmd])
        assert batch.images == []
        assert primitives.latest_snapshot.cameras == {}
        batch.data = clean_painting_cm_payload(CENTIMETERS.payload(batch.data))
        text = batch.to_text()
        assert re.search(r"\d+\.\d{6,}", text) is None
        data = json.loads(text)
        assert data["state"]["xyz"] == [45.02, 8.02, 6.13]
        assert data["feedback"]["simulated_time_s"] == 1.2346
        assert [round(value, 4) for value in data["state"]["orientation_rpy"]] == data[
            "state"
        ]["orientation_rpy"]
        side = primitives.view_env(camera="side")
        with Image.open(io.BytesIO(side.images[0])) as image:
            assert image.size == (512, 384)
    finally:
        env.close()


def test_unity_close_timeout_during_settle_latches_retryable_infra_error(
    flight, monkeypatch
):
    from robots.rl.pool.worker import WorkerInfrastructureError, _WorkerSessionHost
    from robots.rl.toolkit import RLToolkit

    env = flight.open(flight.task, reward_endpoint="http://localhost:5000")
    original_close = env._close_player

    def _boom_close() -> None:
        raise RuntimeError("1 Unity processes did not exit")

    monkeypatch.setattr(env, "_close_player", _boom_close)
    toolkit = RLToolkit(
        runtime_kwargs={"env": env, "sam3_client": None},
        environment="robopaint",
    )
    worker = object.__new__(_WorkerSessionHost)
    worker.environment = "robopaint"
    worker._env = env
    worker._toolkit = toolkit
    worker._sessions = {}
    worker._spec = SimpleNamespace(finalize_on_exit=False)
    try:
        with pytest.raises(WorkerInfrastructureError) as exc_info:
            worker.execute({"name": "submit_painting", "arguments": {}})
        assert exc_info.value.retryable is True
        assert exc_info.value.detail["kind"] == "unity_close"
        assert "1 Unity processes did not exit" in exc_info.value.detail["message"]
        assert toolkit.infrastructure_error is not None
        assert toolkit.infrastructure_error["kind"] == "unity_close"
        assert toolkit.infrastructure_error["retryable"] is True
        assert env.terminal_result is None
    finally:
        monkeypatch.setattr(env, "_close_player", original_close)
        env.close()


def test_unexpected_runtime_error_in_robopaint_step_latches_retryable_infra_error(
    flight, monkeypatch
):
    env = flight.open(flight.task, reward_endpoint="http://localhost:5000")
    primitives = RoboPaintRLPrimitives(
        env=env, sam3_client=None, check_cancelled=lambda: None
    )

    def _boom_step(name: str, arguments: dict) -> None:
        raise RuntimeError("unexpected unity bridge failure")

    monkeypatch.setattr(env, "step", _boom_step)
    try:
        with pytest.raises(
            RoboPaintError, match="unexpected unity bridge failure"
        ) as err:
            primitives.submit_painting()
        assert err.value.kind == "unity_runtime"
        assert err.value.retryable is True
        assert primitives.infrastructure_error is not None
        assert primitives.infrastructure_error["kind"] == "unity_runtime"
        assert primitives.infrastructure_error["retryable"] is True
    finally:
        env.close()


def test_robopaint_worker_rejects_done_without_terminal_result_as_retryable():
    from robots.rl.pool.worker import WorkerInfrastructureError, _WorkerSessionHost
    from rpent.tools import ToolResult

    class _FakeToolkit:
        infrastructure_error = None
        truncated = False
        sam3_service_errors: list = []

        def execute_tool(self, name: str, arguments: dict):
            return ToolResult(data={"status": "error"})

        def completion_result(self):
            return None

        def solved(self) -> bool:
            return False

        def progress(self):
            return None

    worker = object.__new__(_WorkerSessionHost)
    worker.environment = "robopaint"
    worker._env = SimpleNamespace(episode_ended=True, terminal_result=None)
    worker._toolkit = _FakeToolkit()
    worker._sessions = {}
    worker._spec = SimpleNamespace(finalize_on_exit=False)
    with pytest.raises(WorkerInfrastructureError) as exc_info:
        worker.execute({"name": "submit_painting", "arguments": {}})
    assert exc_info.value.retryable is True
    assert exc_info.value.detail["kind"] == "unity_settle_incomplete"
