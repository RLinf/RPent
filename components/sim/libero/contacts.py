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

"""Read-only LIBERO Panda finger-pad contact sensing aligned with XR3-V3.

This module intentionally reads MuJoCo contact arrays only at observation
boundaries without hooking ``sim.step``, mutating physics, modifying ``rlinf``,
or disclosing scene object names/poses or evaluator-only fields (such as
``bilateral`` or ``recent_stable``) to the planner.
"""

from __future__ import annotations

import hashlib
import importlib
import multiprocessing
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import numpy as np

# Aligned with XR3-V3 grasp_contacts.py:128 and observation.py:38-40.
PAD_CONTACTS_SCHEMA = "rpent.pad_contacts.v1"
PAD_CONTACT_SCOPE = (
    "measured finger-pad contacts, not all robot contacts; Agent assesses possession"
)

# Aligned with XR3-V3 grasp_contacts.py:74 (normal force threshold in Newtons).
PAD_FORCE_THRESHOLD_N = 0.02

# Aligned with XR3-V3 grasp_contacts.py:49-53 (supports robosuite 1.4 & 1.5 prefixes).
PAD_GEOM_SIDES: dict[str, str] = {
    prefix + f"finger{index}_pad_collision": side
    for prefix in ("gripper0_", "gripper0_right_")
    for index, side in ((1, "left"), (2, "right"))
}

# Aligned with XR3-V3 grasp_contacts.py:67 (filter robot self-contacts & pad-to-pad).
ROBOT_BODY_PREFIXES: tuple[str, str] = ("robot0_", "gripper0_")

_PAD_CONTACTS_CMD = "rpent_pad_contacts"


def unwrap_robosuite_env(env: Any) -> Any:
    """Unwrap SeededWorker / ControlEnv / LIBERO wrappers to reach the robosuite env."""
    cur = env
    seen: set[int] = set()
    while id(cur) not in seen:
        seen.add(id(cur))
        wrapped = getattr(cur, "wrapped", None)
        if wrapped is not None and wrapped is not cur:
            cur = wrapped
            continue
        inner = getattr(cur, "env", None)
        if inner is not None and inner is not cur:
            cur = inner
            continue
        break
    return cur


def unwrap_robosuite_sim(env: Any) -> Any:
    """Unwrap LIBERO/robosuite wrapper chain to reach the underlying MuJoCo ``sim``."""
    return unwrap_robosuite_env(env).sim


def read_pad_contacts(
    sim: Any,
    namespace: str,
    *,
    contact_force_fn: Callable[[Any, Any, int, np.ndarray], Any] | None = None,
) -> dict[str, Any]:
    """Read raw finger-pad contacts from MuJoCo without stepping or forwarding physics.

    Bit-exact alignment with XR3-V3 ``rpent_xr/runtime/robots/libero/grasp_contacts.py``:
    - Pad geom whitelist: ``grasp_contacts.py:49-53`` (1.4 ``gripper0_`` and 1.5 ``gripper0_right_``).
    - Penetration gate ``contact.dist <= 0`` (finite): ``grasp_contacts.py:56-57``.
    - Robot self-contact filter (``robot0_`` / ``gripper0_``): ``grasp_contacts.py:66-68``.
    - Fixed-world scenery filter (``body_weldid == 0``): ``grasp_contacts.py:69-71``.
    - Normal force gate ``force[0] > 0.02`` N (all finite): ``grasp_contacts.py:72-75``.
    - Per-episode opaque body token ``sha256(f"{namespace}:{root}")``: ``grasp_contacts.py:76-83``.

    Only planner-safe raw pad readings are returned; evaluator-only flags
    (``bilateral``, ``recent_stable``, ``unexpected_payload_contact``) and
    object names/ground-truth poses are never emitted.
    """
    if contact_force_fn is None:
        # Lazy import so importing this module never precedes MUJOCO_GL setup.
        import mujoco

        contact_force_fn = mujoco.mj_contactForce

    model = sim.model._model
    data = sim.data._data
    contacts: dict[str, list[dict[str, Any]]] = {"left": [], "right": []}

    for index in range(int(data.ncon)):
        contact = data.contact[index]
        # XR3 grasp_contacts.py:56-57: require finite non-positive contact distance.
        if not np.isfinite(contact.dist) or contact.dist > 0:
            continue
        for pad, other in (
            (contact.geom1, contact.geom2),
            (contact.geom2, contact.geom1),
        ):
            # XR3 grasp_contacts.py:62-64: match left/right Panda finger pads only.
            side = PAD_GEOM_SIDES.get(sim.model.geom_id2name(int(pad)))
            if side is None:
                continue
            body = int(model.geom_bodyid[int(other)])
            body_name = sim.model.body_id2name(body) or ""
            # XR3 grasp_contacts.py:66-68: exclude robot self-contact and pad-to-pad.
            if body_name.startswith(ROBOT_BODY_PREFIXES):
                continue
            root = int(model.body_weldid[body])
            # XR3 grasp_contacts.py:69-71: exclude fixed scenery (world body root=0).
            if root == 0:
                continue
            force = np.zeros(6, dtype=np.float64)
            contact_force_fn(model, data, index, force)
            # XR3 grasp_contacts.py:74-75: require finite force and normal force > 0.02 N.
            if not np.isfinite(force).all() or float(force[0]) <= PAD_FORCE_THRESHOLD_N:
                continue
            # XR3 grasp_contacts.py:76-83: opaque per-episode SHA-256 rigid-body token.
            token = hashlib.sha256(f"{namespace}:{root}".encode()).hexdigest()
            contacts[side].append(
                {
                    "token": token,
                    "world_contact_xyz": np.asarray(contact.pos, dtype=float).tolist(),
                    "normal_force_n": float(force[0]),
                }
            )

    return {
        "schema_version": PAD_CONTACTS_SCHEMA,
        "contacts": contacts,
    }


def format_contact_telemetry(
    raw_contact: Any, *, control_steps: int | None
) -> dict[str, Any]:
    """Format raw pad readings into the XR3 ``state.robot.contact`` schema.

    Aligned with XR3-V3 ``rpent_xr/runtime/rpent/xr3_v3/observation.py:34-42``:
    exposes only ``available``, ``schema_version``, ``contacts`` (sanitized
    ``left``/``right`` lists), ``control_steps``, and ``scope``; drops any
    extra keys and degrades cleanly to ``{"available": False}`` when absent.
    """
    if not isinstance(raw_contact, dict):
        return {"available": False}
    if raw_contact.get("available") is False:
        return {"available": False}
    pad_readings = raw_contact.get("contacts")
    if not isinstance(pad_readings, dict) or not all(
        isinstance(pad_readings.get(side), list) for side in ("left", "right")
    ):
        return {"available": False}

    sanitized: dict[str, list[dict[str, Any]]] = {"left": [], "right": []}
    for side in ("left", "right"):
        for entry in pad_readings[side]:
            if not isinstance(entry, dict):
                continue
            token = entry.get("token")
            xyz = entry.get("world_contact_xyz")
            force = entry.get("normal_force_n")
            if not isinstance(token, str) or xyz is None or force is None:
                continue
            sanitized[side].append(
                {
                    "token": token,
                    "world_contact_xyz": [float(v) for v in xyz],
                    "normal_force_n": float(force),
                }
            )

    schema_version = raw_contact.get("schema_version")
    return {
        "available": True,
        "schema_version": (
            schema_version
            if isinstance(schema_version, str) and schema_version
            else PAD_CONTACTS_SCHEMA
        ),
        "contacts": sanitized,
        "control_steps": control_steps,
        "scope": PAD_CONTACT_SCOPE,
    }


class _PadContactConnection:
    """Intercept the read-only pad-contact pipe command and rotate reset namespaces.

    Inspired by XR3-V3 ``rpent_xr/runtime/robots/libero/worker_rpc.py:25-49``:
    leaves ``rlinf``'s stock ``_worker`` loop and physics stepping unmodified.
    """

    def __init__(self, connection: Any) -> None:
        self.connection = connection
        self.env: Any = None
        self.namespace: str = uuid.uuid4().hex

    def __getattr__(self, name: str) -> Any:
        return getattr(self.connection, name)

    def set_env(self, env: Any) -> None:
        self.env = env
        self.namespace = uuid.uuid4().hex

    def recv(self) -> Any:
        while True:
            command, data = self.connection.recv()
            if command == _PAD_CONTACTS_CMD:
                try:
                    if self.env is None:
                        raise RuntimeError("environment not initialized in worker")
                    native = unwrap_robosuite_env(self.env)
                    result: dict[str, Any] = read_pad_contacts(
                        native.sim, self.namespace
                    )
                    if hasattr(native, "timestep"):
                        result["control_steps"] = int(native.timestep)
                except Exception as exc:
                    result = {"error": f"{type(exc).__name__}: {exc}"}
                self.connection.send(result)
                continue
            if command == "reset":
                # Rotate namespace per episode so contact tokens never link across episodes.
                self.namespace = uuid.uuid4().hex
            return command, data


def pad_contact_worker(
    module_name: str,
    parent: Any,
    child: Any,
    factory: Any,
    buffer: Any,
) -> None:
    """Subprocess entrypoint wrapping ``rlinf``'s ``_worker`` with read-only contact RPC.

    Also wraps ``module.OffScreenRenderEnv`` inside the child process so
    ``cmd == "reconfigure"`` updates ``connection.env`` and rotates the episode
    namespace without modifying ``rlinf``.
    """
    module = importlib.import_module(module_name)
    connection = _PadContactConnection(child)

    orig_offscreen = getattr(module, "OffScreenRenderEnv", None)
    if orig_offscreen is not None:

        def _tracked_offscreen_env(*args: Any, **kwargs: Any) -> Any:
            created = orig_offscreen(*args, **kwargs)
            connection.set_env(created)
            return created

        module.OffScreenRenderEnv = _tracked_offscreen_env

    def _create() -> Any:
        created = factory.data()
        connection.set_env(created)
        return created

    try:
        module._worker(parent, connection, SimpleNamespace(data=_create), buffer)
    finally:
        if orig_offscreen is not None:
            module.OffScreenRenderEnv = orig_offscreen


@contextmanager
def pad_contact_worker_port(base_class: Any) -> Iterator[None]:
    """Attach read-only ``get_pad_contacts()`` to ``rlinf``'s worker during env creation.

    Scoped context manager (aligned with XR3-V3 ``worker_rpc.py:63-120``):
    restores ``ReconfigureSubprocEnvWorker`` immediately in ``finally``.
    """
    if not isinstance(base_class, type):
        yield
        return
    upstream = next(
        (c for c in base_class.__mro__ if c.__module__.startswith("rlinf.")), None
    )
    if upstream is None:
        yield
        return
    module = importlib.import_module(upstream.__module__.rsplit(".", 1)[0] + ".venv")
    original = module.ReconfigureSubprocEnvWorker
    if hasattr(original, "get_pad_contacts"):
        yield
        return

    class _PadContactWorker(original):
        def __init__(self, env_fn: Callable[[], Any], share_memory: bool = False):
            if share_memory:
                raise ValueError(
                    "LIBERO pad-contact worker requires non-shared observations"
                )
            ctx = multiprocessing.get_context("spawn")
            self.parent_remote, self.child_remote = ctx.Pipe()
            self.share_memory = False
            self.buffer = None
            self.process = ctx.Process(
                target=pad_contact_worker,
                args=(
                    module.__name__,
                    self.parent_remote,
                    self.child_remote,
                    module.CloudpickleWrapper(env_fn),
                    None,
                ),
                daemon=True,
            )
            self.process.start()
            self.child_remote.close()
            module.EnvWorker.__init__(self, env_fn)

        def get_pad_contacts(self) -> dict[str, Any]:
            self.parent_remote.send((_PAD_CONTACTS_CMD, None))
            result = self.parent_remote.recv()
            if isinstance(result, dict) and result.get("error"):
                raise RuntimeError(result["error"])
            return result

    module.ReconfigureSubprocEnvWorker = _PadContactWorker
    try:
        yield
    finally:
        module.ReconfigureSubprocEnvWorker = original
