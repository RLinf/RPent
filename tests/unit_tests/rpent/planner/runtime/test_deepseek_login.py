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

"""Load the packaged login plugin in the SDK runtime with an offline device flow."""

import json
import subprocess
from pathlib import Path

import pytest

from rpent.cli import dsh_login

pytest.importorskip("deepseek_harness_runtime")


@pytest.mark.parametrize("outcome", ["authorized", "error", "eof"])
def test_native_device_login(tmp_path, monkeypatch, capsys, outcome):
    stub = Path(__file__).parent / "fixtures/deepseek_login_flow.mjs"
    patch = tmp_path / "offline-login.json"
    patch.write_text(
        json.dumps(
            [
                {
                    "insert": [
                        {
                            "id": "rpent-offline-login",
                            "name": str(stub),
                            "config": {"outcome": outcome},
                        }
                    ]
                },
                {
                    "id": "rpent-login",
                    "inject": ["authorization", "rpentLoginTestReady"],
                },
            ]
        )
    )
    processes = []
    popen = subprocess.Popen

    def start(args, **kwargs):
        process = popen([*args, "--patch", str(patch)], **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(dsh_login.subprocess, "Popen", start)
    home = tmp_path / "home"
    if outcome == "authorized":
        assert dsh_login.login(home, timeout_s=15)
    else:
        match = "TEST_DENIED" if outcome == "error" else "before authorization"
        with pytest.raises(RuntimeError, match=match) as caught:
            dsh_login.login(home, timeout_s=15)
        error = str(caught.value)
        assert "Private provider response" not in error
        if outcome == "eof":
            assert "exit status: 7" in error and "fixture ended" in error
            assert "<redacted>" in error and "PRIVATE_TEST_VALUE" not in error
    assert processes[0].poll() is not None
    assert (
        "Open https://example.invalid/device\nEnter code: TEST-CODE"
        in capsys.readouterr().out
    )
    assert not list(home.glob("sessions/**/*.jsonl"))
