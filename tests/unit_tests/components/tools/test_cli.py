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

import json
import shutil
import sys
import threading

import pytest

from components.tools.flywheel.cli import main
from components.tools.flywheel.export import load_dataset


def test_cli_exports_images_with_requested_threads(trajectory, tmp_path, monkeypatch):
    pytest.importorskip("lerobot")
    from lerobot.datasets import image_writer

    writers = set()
    write_image = image_writer.write_image

    def record_writer(image, path):
        writers.add(threading.current_thread())
        write_image(image, path)

    monkeypatch.setattr(image_writer, "write_image", record_writer)
    output = tmp_path / "export"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rpent-flywheel",
            "--vla",
            "--input-root",
            str(trajectory["root"]),
            "--output-dir",
            str(output),
            "--image-writer-threads",
            "4",
        ],
    )
    assert main() == 0
    assert len(load_dataset(output)) == 6
    assert writers
    assert threading.current_thread() not in writers
    assert all(not writer.is_alive() for writer in writers)


def test_cli_unsupported_format_aborts_without_partial_export(
    trajectory, tmp_path, monkeypatch, caplog
):
    pytest.importorskip("lerobot")
    jobs = tmp_path / "jobs"
    shutil.copytree(trajectory["root"], jobs / "first")
    second = shutil.copytree(trajectory["root"], jobs / "second")
    actions = trajectory["actions"]
    actions[1]["action"]["format"] = "unsupported.action"
    (second / "actions.jsonl").write_text(
        "".join(json.dumps(action) + "\n" for action in actions)
    )
    output = tmp_path / "export"
    monkeypatch.setattr(
        sys,
        "argv",
        ["rpent-flywheel", "--input-root", str(jobs), "--output-dir", str(output)],
    )
    assert main() == 1
    assert "unsupported.action" in caplog.text
    assert str(second) in caplog.text
    assert actions[1]["action_id"] in caplog.text
    assert not output.exists()
    assert not list(tmp_path.glob(".export-*"))


def test_cli_tool_cases_logs_input_errors_and_returns_one(tmp_path, caplog):
    output = tmp_path / "cases.json"
    missing = tmp_path / "missing_runs"

    assert (
        main(
            [
                "tool-cases",
                "move_to",
                "--input-root",
                str(missing),
                "--output",
                str(output),
            ]
        )
        == 1
    )
    assert str(missing) in caplog.text
    assert not output.exists()

    caplog.clear()
    assert (
        main(
            [
                "tool-cases",
                "move_to",
                "--input-root",
                str(tmp_path),
                "--good-sample",
                "-1",
                "--output",
                str(output),
            ]
        )
        == 1
    )
    assert "good_sample" in caplog.text
    assert not output.exists()
