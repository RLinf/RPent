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

"""Offline tests for the Franka RPC client contract."""

from __future__ import annotations

import numpy as np

from robots.franka.env_client import FrankaEnvClient


class FakeRpcClient:
    """Record calls and return deterministic method-tagged payloads."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple, dict, float | None]] = []

    def call(
        self,
        method: str,
        args: tuple = (),
        kwargs: dict | None = None,
        *,
        timeout_s: float | None = None,
    ):
        payload = kwargs or {}
        self.calls.append((method, args, payload, timeout_s))
        return {"method": method, **payload}


def test_franka_client_uses_explicit_env_methods():
    rpc = FakeRpcClient()
    client = FrankaEnvClient(rpc)

    client.move_delta([0.01, 0.0, -0.02])
    client.rotate_delta([0.0, 0.0, 0.1])
    client.set_gripper(open=True)
    client.chunk_step(np.zeros((2, 7), dtype=np.float64))

    calls_by_method = {
        method: payload for method, _args, payload, _timeout in rpc.calls
    }
    assert set(calls_by_method) == {
        "env.get_env_meta",
        "env.reset",
        "env.move_delta",
        "env.rotate_delta",
        "env.set_gripper",
        "env.chunk_step",
    }
    np.testing.assert_allclose(
        calls_by_method["env.move_delta"]["delta_xyz"],
        np.array([0.01, 0.0, -0.02], dtype=np.float32),
    )
    assert calls_by_method["env.set_gripper"] == {"open": True}
    assert calls_by_method["env.chunk_step"]["actions"].dtype == np.float32


def test_franka_client_abort_motion_and_live_frames_sidecar(tmp_path):
    from robots.franka.env_server import FrankaEnvFacade, _AbortState, _LiveFrameSidecar

    rpc = FakeRpcClient()
    client = FrankaEnvClient(rpc, reset_on_connect=False)
    abort_res = client.abort_motion()
    assert abort_res["method"] == "env.abort_motion"
    client.get_live_frames()
    assert any(m == "env.get_live_frames" for m, *_ in rpc.calls)

    # Verify fallback to get_observation() when env.get_live_frames fails.
    class _FallbackRpc(FakeRpcClient):
        def call(self, method, args=(), kwargs=None, *, timeout_s=None):
            if method == "env.get_live_frames":
                raise RuntimeError("unsupported")
            return super().call(method, args, kwargs, timeout_s=timeout_s)

    c2 = FrankaEnvClient(_FallbackRpc(), reset_on_connect=False)
    fb_obs = c2.get_live_frames()
    assert fb_obs["method"] == "env.get_observation"

    # Verify FrankaEnvFacade file-backed abort_motion and sidecar live frames.
    abort_path = tmp_path / "abort.gen"
    live_path = tmp_path / "live.pkl"

    class _DummyBackend:
        def __getattr__(self, name):
            return lambda **kw: {"backend": name}

    facade = FrankaEnvFacade(
        _DummyBackend(),
        abort_flag_path=abort_path,
        live_frames_path=live_path,
    )
    assert "env.abort_motion" in facade._readonly_methods
    assert "env.get_live_frames" in facade._readonly_methods

    sidecar = _LiveFrameSidecar(live_path)
    sidecar.write({"main_images": np.zeros((4, 4, 3), dtype=np.uint8), "ignored": 123})
    snap = facade.get_live_frames()
    assert "main_images" in snap and "ignored" not in snap

    assert _AbortState(abort_path).read() == 0
    res1 = facade.abort_motion()
    assert res1 == {"ok": True, "abort_generation": 1}
    assert _AbortState(abort_path).read() == 1


def test_franka_client_concurrent_get_live_frames_and_observations() -> None:
    """Concurrent get_live_frames and get_observation calls keep states synchronized."""
    import threading

    class _ThreadSafeRpc:
        def __init__(self) -> None:
            self._counter = 0
            self._lock = threading.Lock()

        def call(self, method: str, args=(), kwargs=None, *, timeout_s=None):
            _ = args, kwargs, timeout_s
            with self._lock:
                self._counter += 1
                idx = self._counter
            if method == "env.get_live_frames":
                return {"main_images": np.zeros((2, 2, 3), dtype=np.uint8)}
            if method == "env.get_observation":
                return {
                    "main_images": np.ones((2, 2, 3), dtype=np.uint8),
                    "states": np.full(7, idx, dtype=np.float32),
                }
            if method == "env.get_robot_state":
                return {"ok": True}
            return {"ok": True}

    client = FrankaEnvClient(_ThreadSafeRpc(), reset_on_connect=False)
    errors: list[Exception] = []

    def _live_worker() -> None:
        try:
            for _ in range(40):
                obs = client.get_live_frames()
                assert "main_images" in obs
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    def _obs_worker() -> None:
        try:
            for _ in range(40):
                obs = client.get_observation()
                assert "states" in obs
                st = client.get_robot_state()
                assert "wrapped_state_vector" in st
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [
        threading.Thread(target=_live_worker),
        threading.Thread(target=_obs_worker),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
    assert errors == []
    assert client.last_obs is not None
