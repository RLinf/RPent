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
import sys
from pathlib import Path

import pytest

from rpent.cli import dsh_login

pytest.importorskip("deepseek_harness_runtime")


@pytest.mark.parametrize(
    ("outcome", "message"),
    [
        ("authorized", "Authorized."),
        ("cancelled", "Authorization cancelled."),
        ("error", "Error: TEST_DENIED"),
        ("private_error", "Error: LOGIN_FAILED"),
        ("eof", "exited before authorization"),
        (
            "no_flow",
            "could not find the openai-codex sign-in method (AUTH_FLOW_UNAVAILABLE)",
        ),
        ("no_device", "did not offer device-code sign-in (DEVICE_CODE_UNAVAILABLE)"),
    ],
)
def test_native_device_login(tmp_path, monkeypatch, capsys, outcome, message):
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
    # The production plugin allows 30 seconds for native provider registration.
    timeout = "45" if outcome == "no_flow" else "15"
    monkeypatch.setattr(
        sys,
        "argv",
        ["rpent-dsh-login", "--dsh-home", str(home), "--timeout-s", timeout],
    )
    if outcome == "authorized":
        assert dsh_login.main() == 0
    else:
        with pytest.raises(SystemExit) as caught:
            dsh_login.main()
        assert caught.value.code == 1
    output = capsys.readouterr()
    assert message in (output.out if outcome == "authorized" else output.err)
    assert (
        "Open https://example.invalid/device\nEnter code: TEST-CODE" in output.out
    ) == (outcome not in {"no_flow", "no_device"})
    if outcome == "eof":
        assert "exit status: 7" in output.err and "fixture ended" in output.err
        assert "<redacted>" in output.err
    assert "Private provider response" not in output.out + output.err
    assert "PRIVATE_TEST" not in output.out + output.err
    assert processes[0].poll() is not None
    assert not list(home.glob("sessions/**/*.jsonl"))
