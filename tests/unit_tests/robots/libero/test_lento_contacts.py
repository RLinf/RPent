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

"""Offline unit tests for XR3 LIBERO read-only finger-pad contact sensing."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from robots.libero.lento.contacts import (
    _PAD_CONTACTS_CMD,
    PAD_CONTACT_SCOPE,
    PAD_CONTACTS_SCHEMA,
    _PadContactConnection,
    format_contact_telemetry,
    pad_contact_worker,
    read_pad_contacts,
)
from robots.libero.lento.surface import LentoLiberoToolkit
from rpent.dashboard.events import NullDashboardEventSink
from rpent.utils import templates
from tests.unit_tests.robots.libero.test_lento_surface import FakeLiberoEnv


@pytest.fixture(autouse=True)
def _stub_output_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        templates, "default_variables", lambda: {"output_dir": str(tmp_path)}
    )


@dataclass
class _FakeContact:
    geom1: int
    geom2: int
    dist: float
    pos: list[float]


class _FakeSim:
    """Minimal MuJoCo sim stub exercising every filter gate in read_pad_contacts."""

    def __init__(
        self,
        *,
        geom_names: dict[int, str],
        geom_bodyid: list[int],
        body_names: dict[int, str],
        body_weldid: list[int],
        contacts: list[_FakeContact],
        forces: list[list[float]],
    ) -> None:
        self._geom_names = geom_names
        self._body_names = body_names
        self._forces = forces
        self.model = SimpleNamespace(
            _model=SimpleNamespace(
                geom_bodyid=np.asarray(geom_bodyid, dtype=np.int32),
                body_weldid=np.asarray(body_weldid, dtype=np.int32),
            ),
            geom_id2name=lambda gid: self._geom_names.get(int(gid)),
            body_id2name=lambda bid: self._body_names.get(int(bid)),
        )
        self.data = SimpleNamespace(
            _data=SimpleNamespace(
                ncon=len(contacts),
                contact=contacts,
            )
        )

    def contact_force(self, model: Any, data: Any, index: int, out: np.ndarray) -> None:
        del model, data
        out[:] = self._forces[index]


def _make_standard_sim(
    *,
    prefix: str = "gripper0_right_",
    contacts: list[_FakeContact],
    forces: list[list[float]],
) -> _FakeSim:
    # Geoms:
    # 0: left pad (body 1: gripper0_right_leftfinger)
    # 1: right pad (body 2: gripper0_right_rightfinger)
    # 2: robot link (body 3: robot0_link7)
    # 3: fixed table (body 0: world, weldid=0)
    # 4: movable soup can (body 4: alphabet_soup_1_main, weldid=4)
    # 5: non-pad finger collision (body 1: gripper0_right_leftfinger)
    return _FakeSim(
        geom_names={
            0: f"{prefix}finger1_pad_collision",
            1: f"{prefix}finger2_pad_collision",
            2: "robot0_link7_collision",
            3: "table_collision",
            4: "alphabet_soup_1_g0",
            5: f"{prefix}finger1_collision",
        },
        geom_bodyid=[1, 2, 3, 0, 4, 1],
        body_names={
            0: "world",
            1: f"{prefix}leftfinger",
            2: f"{prefix}rightfinger",
            3: "robot0_link7",
            4: "alphabet_soup_1_main",
        },
        body_weldid=[0, 1, 2, 3, 4],
        contacts=contacts,
        forces=forces,
    )


@pytest.mark.parametrize("prefix", ["gripper0_", "gripper0_right_"])
def test_read_pad_contacts_supports_14_and_15_prefixes_and_all_filters(prefix: str):
    contacts = [
        # Accepted left pad contact (geom1=pad, geom2=soup, dist=-0.001, force=3.5 N).
        _FakeContact(geom1=0, geom2=4, dist=-0.001, pos=[0.1, 0.2, 0.3]),
        # Accepted right pad contact with reversed geom order (geom1=soup, geom2=pad, dist=0.0).
        _FakeContact(geom1=4, geom2=1, dist=0.0, pos=[0.15, 0.2, 0.3]),
        # Rejected: positive distance (dist > 0).
        _FakeContact(geom1=0, geom2=4, dist=0.0001, pos=[0.0, 0.0, 0.0]),
        # Rejected: non-finite distance.
        _FakeContact(geom1=0, geom2=4, dist=float("nan"), pos=[0.0, 0.0, 0.0]),
        # Rejected: pad-to-pad self contact (other body starts with gripper0_).
        _FakeContact(geom1=0, geom2=1, dist=-0.002, pos=[0.0, 0.0, 0.0]),
        # Rejected: pad-to-arm self contact (other body starts with robot0_).
        _FakeContact(geom1=0, geom2=2, dist=-0.002, pos=[0.0, 0.0, 0.0]),
        # Rejected: fixed world scenery (body_weldid == 0).
        _FakeContact(geom1=0, geom2=3, dist=-0.002, pos=[0.0, 0.0, 0.0]),
        # Rejected: force at exact threshold boundary (<= 0.02 N).
        _FakeContact(geom1=0, geom2=4, dist=-0.001, pos=[0.0, 0.0, 0.0]),
        # Rejected: non-finite force.
        _FakeContact(geom1=1, geom2=4, dist=-0.001, pos=[0.0, 0.0, 0.0]),
        # Rejected: non-pad finger collision geom.
        _FakeContact(geom1=5, geom2=4, dist=-0.001, pos=[0.0, 0.0, 0.0]),
    ]
    forces = [
        [3.5, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.021, 0.1, -0.1, 0.0, 0.0, 0.0],
        [5.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [5.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [5.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [5.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [5.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.02, 0.0, 0.0, 0.0, 0.0, 0.0],
        [float("inf"), 0.0, 0.0, 0.0, 0.0, 0.0],
        [5.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ]
    sim = _make_standard_sim(prefix=prefix, contacts=contacts, forces=forces)
    ns = "episode_ns_1"
    out = read_pad_contacts(sim, ns, contact_force_fn=sim.contact_force)

    # Exact planner-safe keys only (never bilateral, recent_stable, or object names).
    assert set(out) == {"schema_version", "contacts"}
    assert out["schema_version"] == PAD_CONTACTS_SCHEMA
    expected_token = hashlib.sha256(f"{ns}:4".encode()).hexdigest()
    assert out["contacts"] == {
        "left": [
            {
                "token": expected_token,
                "world_contact_xyz": [0.1, 0.2, 0.3],
                "normal_force_n": pytest.approx(3.5),
            }
        ],
        "right": [
            {
                "token": expected_token,
                "world_contact_xyz": [0.15, 0.2, 0.3],
                "normal_force_n": pytest.approx(0.021),
            }
        ],
    }

    # Namespace rotation changes token for the same rigid body.
    out2 = read_pad_contacts(sim, "episode_ns_2", contact_force_fn=sim.contact_force)
    assert out2["contacts"]["left"][0]["token"] != expected_token
    assert (
        out2["contacts"]["left"][0]["token"]
        == hashlib.sha256(b"episode_ns_2:4").hexdigest()
    )


def test_pad_contact_worker_rotates_namespace_on_reset_and_tracks_reconfigure(
    monkeypatch: pytest.MonkeyPatch,
):
    sim1 = _make_standard_sim(
        contacts=[_FakeContact(geom1=0, geom2=4, dist=-0.001, pos=[0.1, 0.2, 0.3])],
        forces=[[4.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
    )
    sim2 = _make_standard_sim(
        contacts=[_FakeContact(geom1=1, geom2=4, dist=-0.001, pos=[0.4, 0.5, 0.6])],
        forces=[[6.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
    )

    class _FakeOffScreenEnv:
        created: list[_FakeOffScreenEnv] = []

        def __init__(self, sim: _FakeSim | None = None, **kwargs: Any) -> None:
            del kwargs
            self.env = SimpleNamespace(sim=sim or sim2)
            self.closed = False
            self.resets = 0
            self.seeds: list[int] = []
            _FakeOffScreenEnv.created.append(self)

        def seed(self, s: int) -> None:
            self.seeds.append(s)

        def reset(self, **kwargs: Any) -> dict[str, Any]:
            del kwargs
            self.resets += 1
            return {"ok": True}

        def close(self) -> None:
            self.closed = True

    import components.sim.libero.contacts as contacts_mod

    orig_read = contacts_mod.read_pad_contacts
    monkeypatch.setattr(
        contacts_mod,
        "read_pad_contacts",
        lambda sim, ns: orig_read(sim, ns, contact_force_fn=sim.contact_force),
    )

    class _FakePipe:
        def __init__(self, commands: list[tuple[str, Any]]) -> None:
            self._commands = list(commands)
            self.sent: list[Any] = []
            self.closed = False

        def recv(self) -> tuple[str, Any]:
            if not self._commands:
                raise EOFError
            return self._commands.pop(0)

        def send(self, payload: Any) -> None:
            self.sent.append(payload)

        def close(self) -> None:
            self.closed = True

    def _fake_rlinf_worker(parent: Any, p: Any, env_fn_wrapper: Any, buf: Any) -> None:
        del parent, buf
        env = env_fn_wrapper.data()
        while True:
            try:
                cmd, data = p.recv()
            except EOFError:
                p.close()
                break
            if cmd == "reset":
                p.send(env.reset(**data))
            elif cmd == "reconfigure":
                env.close()
                seed = data.pop("seed")
                env = fake_venv_mod.OffScreenRenderEnv(**data)
                env.seed(seed)
                p.send(None)
            elif cmd == "close":
                p.send(env.close())
                p.close()
                break

    fake_venv_mod = SimpleNamespace(
        OffScreenRenderEnv=_FakeOffScreenEnv,
        _worker=_fake_rlinf_worker,
    )
    monkeypatch.setattr(
        contacts_mod.importlib, "import_module", lambda name: fake_venv_mod
    )

    parent_pipe = _FakePipe([])
    child_pipe = _FakePipe(
        [
            (_PAD_CONTACTS_CMD, None),
            ("reset", {}),
            (_PAD_CONTACTS_CMD, None),
            ("reconfigure", {"seed": 7}),
            (_PAD_CONTACTS_CMD, None),
            ("close", None),
        ]
    )
    pad_contact_worker(
        "fake.venv",
        parent_pipe,
        child_pipe,
        SimpleNamespace(data=lambda: _FakeOffScreenEnv(sim=sim1)),
        None,
    )

    # Restore original OffScreenRenderEnv after worker exits.
    assert fake_venv_mod.OffScreenRenderEnv is _FakeOffScreenEnv
    assert len(child_pipe.sent) == 6
    c_before_reset = child_pipe.sent[0]
    c_after_reset = child_pipe.sent[2]
    c_after_reconfig = child_pipe.sent[4]

    # Before & after reset: same left contact, DIFFERENT episode namespace token!
    tok1 = c_before_reset["contacts"]["left"][0]["token"]
    tok2 = c_after_reset["contacts"]["left"][0]["token"]
    assert tok1 != tok2

    # After reconfigure: switched to sim2 (right pad contact) with fresh token!
    assert c_after_reconfig["contacts"]["left"] == []
    assert len(c_after_reconfig["contacts"]["right"]) == 1
    tok3 = c_after_reconfig["contacts"]["right"][0]["token"]
    assert tok3 not in {tok1, tok2}
    assert c_after_reconfig["contacts"]["right"][0]["normal_force_n"] == pytest.approx(
        6.0
    )


def test_format_contact_telemetry_strips_forbidden_fields_and_degrades():
    assert format_contact_telemetry(None, control_steps=0) == {"available": False}
    assert format_contact_telemetry({"available": False}, control_steps=3) == {
        "available": False
    }
    assert format_contact_telemetry({"contacts": "bad"}, control_steps=3) == {
        "available": False
    }

    raw_with_extras = {
        "schema_version": PAD_CONTACTS_SCHEMA,
        "bilateral": True,
        "recent_stable": True,
        "token": "leaked_top_level",
        "unexpected_payload_contact": False,
        "contacts": {
            "left": [
                {
                    "token": "abc",
                    "world_contact_xyz": [0.1, 0.2, 0.3],
                    "normal_force_n": 2.5,
                    "object_name": "soup_can",
                }
            ],
            "right": [],
        },
    }
    formatted = format_contact_telemetry(raw_with_extras, control_steps=12)
    assert formatted == {
        "available": True,
        "schema_version": PAD_CONTACTS_SCHEMA,
        "contacts": {
            "left": [
                {
                    "token": "abc",
                    "world_contact_xyz": [0.1, 0.2, 0.3],
                    "normal_force_n": 2.5,
                }
            ],
            "right": [],
        },
        "control_steps": 12,
        "scope": PAD_CONTACT_SCOPE,
    }
    for forbidden in (
        "bilateral",
        "recent_stable",
        "token",
        "unexpected_payload_contact",
    ):
        assert forbidden not in formatted
    assert "object_name" not in formatted["contacts"]["left"][0]


def test_xr3_toolkit_populates_contact_state_degrades_and_documents_data_state(
    tmp_path: Path,
):
    # 1. Stub without get_pad_contacts degrades to {"available": False}.
    tk_plain = LentoLiberoToolkit(
        runtime_kwargs={"env": FakeLiberoEnv(image_size=16)},
        dashboard_events=NullDashboardEventSink(),
        pointing_mode="pixel",
        image_size=16,
        state_output_dir=tmp_path / "plain",
    )
    plain_state = tk_plain.execute_tool("data_state", {}).data
    assert plain_state["robot"]["contact"] == {"available": False}

    # Verify data_state description documents robot.contact (XR3 contracts.py:112).
    data_state_tool = {t.name: t for t in tk_plain.list_tools()}["data_state"]
    assert "robot.contact" in data_state_tool.description
    assert "normal_force_n" in data_state_tool.description
    assert "semantic-map IDs" in data_state_tool.description

    # 2. Env providing get_pad_contacts populates full XR3 state.robot.contact.
    class ContactEnv(FakeLiberoEnv):
        def __init__(self, **kw: Any) -> None:
            super().__init__(**kw)
            self.pad_payload: dict[str, Any] = {
                "schema_version": PAD_CONTACTS_SCHEMA,
                "contacts": {"left": [], "right": []},
            }

        def get_pad_contacts(self) -> dict[str, Any]:
            return self.pad_payload

    contact_env = ContactEnv(image_size=16)
    tk_contact = LentoLiberoToolkit(
        runtime_kwargs={"env": contact_env},
        dashboard_events=NullDashboardEventSink(),
        pointing_mode="pixel",
        image_size=16,
        state_output_dir=tmp_path / "contact",
    )
    s0 = tk_contact.execute_tool("data_state", {}).data
    assert s0["robot"]["contact"] == {
        "available": True,
        "schema_version": PAD_CONTACTS_SCHEMA,
        "contacts": {"left": [], "right": []},
        "control_steps": 0,
        "scope": PAD_CONTACT_SCOPE,
    }

    # Simulate holding an object after closing gripper.
    contact_env.pad_payload = {
        "schema_version": PAD_CONTACTS_SCHEMA,
        "bilateral": True,  # must be stripped before reaching planner state
        "recent_stable": True,  # must be stripped
        "contacts": {
            "left": [
                {
                    "token": "tok_a",
                    "world_contact_xyz": [0.0, 0.0, 0.1],
                    "normal_force_n": 4.2,
                }
            ],
            "right": [
                {
                    "token": "tok_a",
                    "world_contact_xyz": [0.0, 0.05, 0.1],
                    "normal_force_n": 4.1,
                }
            ],
        },
    }
    grip = tk_contact.execute_tool("set_gripper", {"gripper": 1.0, "steps": 5})
    c1 = grip.data["state"]["robot"]["contact"]
    assert c1["available"] is True
    assert c1["control_steps"] == 5
    assert len(c1["contacts"]["left"]) == 1
    assert len(c1["contacts"]["right"]) == 1
    assert "bilateral" not in c1
    assert "recent_stable" not in c1


def test_pad_contact_connection_error_response_when_uninitialized():
    sent: list[Any] = []
    cmds = [(_PAD_CONTACTS_CMD, None), ("noop", None)]

    class _Conn:
        def recv(self) -> Any:
            return cmds.pop(0)

        def send(self, val: Any) -> None:
            sent.append(val)

    conn = _PadContactConnection(_Conn())
    cmd, data = conn.recv()
    assert (cmd, data) == ("noop", None)
    assert len(sent) == 1 and "error" in sent[0]
