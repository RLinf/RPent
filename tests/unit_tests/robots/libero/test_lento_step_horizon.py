# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for LIBERO step budget, chunk_step delegation, reset_protocol meta, and control_steps."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from components.sim.libero.contacts import _PadContactConnection
from components.sim.libero.env_server import LiberoEnvFacade, build_env_cfg


def test_build_env_cfg_sets_horizon_and_ignore_done():
    cfg = build_env_cfg(
        task_suite_name="libero_10_task",
        specific_reset_id=0,
        seed=0,
        max_episode_steps=6000,
    )
    assert cfg.init_params.horizon == 6000
    assert cfg.init_params.ignore_done is True


def test_facade_preserves_chunk_step_and_mid_chunk_success():
    """LiberoEnvFacade delegates chunk_step natively without early truncation and preserves VLA mid-chunk success."""

    class _DefaultChunkBackend:
        def __init__(self) -> None:
            self.chunk_calls = 0
            self.step_calls = 0

        def reset(self):
            return {"robot0_eef_pos": np.zeros((1, 3))}, {}

        def step(self, action):
            del action
            self.step_calls += 1
            return (
                {"robot0_eef_pos": np.zeros((1, 3))},
                np.array([0.0]),
                np.array([False]),
                np.array([False]),
                {},
            )

        def chunk_step(self, actions):
            self.chunk_calls += 1
            n = actions.shape[1]
            terms = np.zeros((1, n), dtype=bool)
            if n >= 3:
                terms[0, 2] = True  # Mid-chunk VLA task success at step index 2.
            return (
                [{"robot0_eef_pos": np.zeros((1, 3))} for _ in range(n)],
                np.zeros((1, n)),
                terms,
                np.zeros((1, n), dtype=bool),
                [{} for _ in range(n)],
            )

    backend = _DefaultChunkBackend()
    facade = LiberoEnvFacade(backend, meta={"suite": "demo", "task": 0, "seed": 0})
    facade.reset()

    _, _, term, trunc, _ = facade.step(np.zeros(7))
    assert not bool(term)
    assert not bool(trunc)
    assert backend.step_calls == 1

    # chunk_step delegates directly to backend.chunk_step (no per-step loop / early truncation)
    # and preserves mid-chunk terminated=True across the full returned chunk.
    obs_list, rewards, terms, truncs, _ = facade.chunk_step(
        np.zeros((6, 7)), return_all_frames=True
    )
    assert backend.chunk_calls == 1
    assert backend.step_calls == 1
    assert len(obs_list) == 6
    assert len(rewards) == 6
    assert list(np.asarray(terms, dtype=bool)) == [
        False,
        False,
        True,
        False,
        False,
        False,
    ]
    assert bool(np.asarray(terms).any())
    assert not bool(np.asarray(truncs).any())


def test_env_client_decouples_core_meta_from_reset_protocol(
    make_server_and_client,
):
    from components.sim.libero.reset_seed import (
        RESET_PROTOCOL,
        RESET_PROTOCOL_SEEDED,
        RESET_PROTOCOL_UPSTREAM,
        RESET_PROTOCOL_XR3,
    )
    from robots.libero.env_client import LiberoEnvClient

    class _FakeBackend:
        def __init__(self) -> None:
            self.reset_calls = 0

        def reset(self):
            self.reset_calls += 1
            return {"states": [[0.0] * 8]}, {}

    core = {"suite": "libero_10_task", "task": 3, "seed": 0, "max_episode_steps": 6000}

    # 1. External server lacking reset_protocol connects cleanly.
    b_legacy = _FakeBackend()
    with make_server_and_client(LiberoEnvFacade(b_legacy, meta=core), "socket") as rpc:
        client = LiberoEnvClient(rpc, expected_meta=core)
        assert client.server_meta == core
        assert b_legacy.reset_calls == 1

    # 2. External server launched with --no-deterministic-reset (reset_protocol=None) connects cleanly
    #    when required_reset_protocol is not requested.
    b_nodet = _FakeBackend()
    meta_nodet = {**core, "reset_protocol": None}
    with make_server_and_client(
        LiberoEnvFacade(b_nodet, meta=meta_nodet), "socket"
    ) as rpc:
        client = LiberoEnvClient(rpc, expected_meta=core)
        assert client.server_meta["reset_protocol"] is None
        assert b_nodet.reset_calls == 1

        # Requesting required_reset_protocol rejects BEFORE reset().
        b_nodet.reset_calls = 0
        with pytest.raises(AssertionError, match="reset_protocol mismatch"):
            LiberoEnvClient(
                rpc, expected_meta=core, required_reset_protocol=RESET_PROTOCOL
            )
        assert b_nodet.reset_calls == 0

    # 3. Server advertising versioned RESET_PROTOCOL_XR3 satisfies explicit checks,
    #    and rejects mismatched protocol versions (upstream v1, seeded v2, or legacy v1) BEFORE reset().
    b_xr3 = _FakeBackend()
    meta_xr3 = {**core, "reset_protocol": RESET_PROTOCOL_XR3}
    with make_server_and_client(LiberoEnvFacade(b_xr3, meta=meta_xr3), "socket") as rpc:
        client = LiberoEnvClient(
            rpc,
            expected_meta=core,
            required_reset_protocol=RESET_PROTOCOL_XR3,
        )
        assert client.server_meta["reset_protocol"] == RESET_PROTOCOL_XR3
        assert b_xr3.reset_calls == 1

        # Requesting upstream v1, seeded v2, or removed legacy v1 rejects BEFORE reset().
        b_xr3.reset_calls = 0
        for wrong_proto in (
            RESET_PROTOCOL_UPSTREAM,
            RESET_PROTOCOL_SEEDED,
            "libero_worker_python_numpy_seed_v1",
        ):
            with pytest.raises(AssertionError, match="reset_protocol mismatch"):
                LiberoEnvClient(
                    rpc,
                    expected_meta=core,
                    required_reset_protocol=wrong_proto,
                )
        assert b_xr3.reset_calls == 0

        # Mismatched core metadata still rejects BEFORE reset().
        with pytest.raises(AssertionError, match="env_meta mismatch"):
            LiberoEnvClient(rpc, expected_meta={**core, "task": 9})
        assert b_xr3.reset_calls == 0


def test_pad_contact_connection_reports_control_steps(monkeypatch):
    sent: list[Any] = []
    commands = iter([("rpent_pad_contacts", None), ("reset", None)])

    class _Pipe:
        def recv(self):
            return next(commands)

        def send(self, payload):
            sent.append(payload)

    native = SimpleNamespace(sim=SimpleNamespace(), timestep=15, horizon=6000)
    monkeypatch.setattr(
        "components.sim.libero.contacts.read_pad_contacts",
        lambda sim, ns: {
            "schema_version": "rpent.pad_contacts.v1",
            "contacts": {"left": [], "right": []},
        },
    )
    conn = _PadContactConnection(_Pipe())
    conn.set_env(SimpleNamespace(env=native))
    cmd, data = conn.recv()
    assert (cmd, data) == ("reset", None)
    assert len(sent) == 1
    assert sent[0]["control_steps"] == 15


def test_lento_toolkit_initializes_and_syncs_control_steps_from_native_timestep(
    tmp_path,
):
    from tests.unit_tests.robots.libero.test_lento_surface import (
        FakeLiberoEnv,
        _make_toolkit,
    )

    class _SettledEnv(FakeLiberoEnv):
        def __init__(self, **kw: Any) -> None:
            super().__init__(**kw)
            self._native_timestep = 0

        def reset(self):
            self._native_timestep = 15
            return super().reset()

        def step(self, action: np.ndarray):
            self._native_timestep += 1
            return super().step(action)

        def get_pad_contacts(self) -> dict[str, Any]:
            return {
                "schema_version": "rpent.pad_contacts.v1",
                "contacts": {"left": [], "right": []},
                "control_steps": self._native_timestep,
            }

    tk, _ = _make_toolkit(tmp_path, env=_SettledEnv(image_size=16), image_size=16)
    init_state = tk.execute_tool("data_state", {}).data
    assert init_state["robot"]["control_steps"] == 15
    assert init_state["robot"]["contact"]["control_steps"] == 15

    res = tk.execute_tool("set_gripper", {"gripper": 1.0, "steps": 4})
    assert res.data["state"]["robot"]["control_steps"] == 19
    assert res.data["state"]["robot"]["contact"]["control_steps"] == 19
