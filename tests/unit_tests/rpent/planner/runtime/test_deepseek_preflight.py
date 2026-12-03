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

"""Real runtime metadata preflight, without credentials or model requests."""

import pytest

from rpent.planner.deepseek_config import preflight_configuration

deepseek_harness = pytest.importorskip("deepseek_harness")


@pytest.fixture
def preflight_home(tmp_path, monkeypatch):
    processes = []
    start = deepseek_harness.HarnessClient.start

    def capture(client):
        start(client)
        processes.append(client._proc)

    monkeypatch.setattr(deepseek_harness.HarnessClient, "start", capture)
    home = tmp_path / "home"
    home.mkdir(mode=0o700)
    yield home
    assert processes and all(process.poll() is not None for process in processes)
    assert not list(home.glob("sessions/**/*.jsonl"))


@pytest.mark.parametrize(
    "model,effort,error,match",
    [
        ("gpt-6.1-sol", "xhigh", RuntimeError, "rpent-dsh-login"),
        ("gpt-6.1-sol", "not-an-effort", ValueError, "reasoning or image"),
        ("gpt-5.3-codex-spark", "high", ValueError, "reasoning or image"),
        ("rpent-unknown-test-model", "high", RuntimeError, "inspect the model catalog"),
    ],
)
def test_preflight_reports_the_failed_check(
    preflight_home, model, effort, error, match
):
    with pytest.raises(error, match=match):
        preflight_configuration(
            dsh_home=preflight_home, model=model, reasoning_effort=effort
        )
    assert not (preflight_home / ".credentials.yaml").exists()


@pytest.mark.parametrize(
    "model,require_images,modalities",
    [
        ("gpt-6.1-sol", True, ["text", "image"]),
        ("gpt-5.3-codex-spark", False, ["text"]),
    ],
)
def test_preflight_reads_the_native_catalog_and_grant_metadata(
    preflight_home, model, require_images, modalities
):
    # rc2's native store can list a grant with an empty payload. No login is needed.
    grant = preflight_home / ".credentials.yaml"
    grant.touch(mode=0o600)
    grant.write_text(
        "version: 1\nrecords:\n  llm-pi-ai/openai-codex:\n    kind: grant\n    payload: {}\n"
    )
    result = preflight_configuration(
        dsh_home=preflight_home,
        model=model,
        reasoning_effort="high",
        require_images=require_images,
    )
    efforts = result.pop("reasoning_efforts")
    assert isinstance(efforts, list) and "high" in efforts
    assert result == {
        "status": "ready",
        "provider": "openai-codex",
        "model": model,
        "reasoning_effort": "high",
        "input_modalities": modalities,
        "credential_configured": True,
        "credential_kind": "grant",
        "dsh_home": str(preflight_home),
    }


def test_pinned_sdk_exposes_runtime_failure_diagnostics(tmp_path):
    patch = tmp_path / "invalid-rpent-patch.json"
    patch.write_text("{invalid")
    client = deepseek_harness.HarnessClient(
        deepseek_harness.HarnessConfig(
            dsh_home=str(tmp_path),
            cwd=str(tmp_path),
            patches=(str(patch),),
            env={"DSH_TELEMETRY_DISABLED": "1"},
        )
    )
    try:
        client.start()
        exit_code = client._proc.wait(timeout=10)
        assert exit_code != 0
        diagnostics = client._runtime_diagnostics()
        assert f"exit code: {exit_code}" in diagnostics
        assert patch.name in diagnostics
    finally:
        client.close()
