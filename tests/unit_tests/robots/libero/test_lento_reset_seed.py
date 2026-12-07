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

"""Offline unit tests for LIBERO deterministic reset seed wrapper (P0-4)."""

from __future__ import annotations

import ast
import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from components.sim.libero.reset_seed import (
    DEFAULT_RESET_PROTOCOL_MODE,
    RESET_PROTOCOL,
    RESET_PROTOCOL_SEEDED,
    RESET_PROTOCOL_UPSTREAM,
    RESET_PROTOCOL_XR3,
    SeededWorker,
    deterministic_libero_class,
    resolve_reset_protocol_id,
    resolve_reset_protocol_mode,
    seed_legacy_rngs,
)


def test_seed_legacy_rngs_reproduces_python_and_numpy_singletons():
    seed_legacy_rngs(12345)
    py_a = [random.random() for _ in range(5)]
    np_a = np.random.rand(5).tolist()

    # Perturb both singletons before re-seeding.
    random.seed(999)
    np.random.seed(999)
    _ = random.random(), np.random.rand(3)

    seed_legacy_rngs(np.int64(12345))
    py_b = [random.random() for _ in range(5)]
    np_b = np.random.rand(5).tolist()

    assert py_a == py_b
    assert np_a == np_b


@pytest.mark.parametrize("bad_seed", [-1, 2**32, True, False, 1.5, "0", None])
def test_seed_legacy_rngs_rejects_invalid_seeds(bad_seed: Any):
    with pytest.raises(ValueError, match="unsigned 32-bit seed"):
        seed_legacy_rngs(bad_seed)


def test_seeded_worker_seeds_legacy_rngs_and_delegates_attributes():
    class _InnerEnv:
        def __init__(self) -> None:
            self.tag = "libero_inner"
            self.seed_calls: list[tuple[int, float, float]] = []

        def seed(self, s: int) -> str:
            # Observe singleton state immediately after SeededWorker seeds them.
            self.seed_calls.append((s, random.random(), float(np.random.rand())))
            return f"seeded:{s}"

    inner = _InnerEnv()
    worker = SeededWorker(inner)
    assert worker.tag == "libero_inner"

    assert worker.seed(7) == "seeded:7"
    # Perturb and call seed(7) again: inner must observe identical RNG draws.
    random.seed(777)
    np.random.seed(777)
    assert worker.seed(7) == "seeded:7"
    assert inner.seed_calls[0] == inner.seed_calls[1]


def test_deterministic_libero_class_wraps_factory_and_enforces_single_eval_guard():
    draws: list[tuple[float, float]] = []

    class _BaseLiberoEnv:
        def __init__(
            self,
            *,
            num_envs: int = 1,
            specific_reset_id: int | None = 0,
            is_eval: bool = True,
            seed: int = 42,
        ) -> None:
            self.num_envs = num_envs
            self.specific_reset_id = specific_reset_id
            self.cfg = SimpleNamespace(is_eval=is_eval)
            self.seed = seed

        def get_env_fns(self) -> list[Any]:
            def _make() -> Any:
                draws.append((random.random(), float(np.random.rand())))
                return SimpleNamespace(seed=lambda s: s)

            return [_make]

    Wrapped = deterministic_libero_class(_BaseLiberoEnv)
    assert Wrapped.rpent_reset_protocol == RESET_PROTOCOL

    # Single fixed eval env: factory reseeds legacy singletons before construction.
    env = Wrapped(num_envs=1, specific_reset_id=0, is_eval=True, seed=42)
    fns = env.get_env_fns()
    assert len(fns) == 1

    random.seed(111)
    np.random.seed(111)
    w1 = fns[0]()
    assert isinstance(w1, SeededWorker)

    random.seed(222)
    np.random.seed(222)
    w2 = fns[0]()
    assert isinstance(w2, SeededWorker)
    assert draws[0] == draws[1]

    # Guard checks reject multi-env, unpinned reset id, or non-eval configs.
    for kwargs in (
        {"num_envs": 2, "specific_reset_id": 0, "is_eval": True},
        {"num_envs": 1, "specific_reset_id": None, "is_eval": True},
        {"num_envs": 1, "specific_reset_id": 0, "is_eval": False},
    ):
        bad = Wrapped(**kwargs)
        with pytest.raises(ValueError, match="fixed evaluation worker"):
            bad.get_env_fns()


def test_seed_env_generators_rebinds_robosuite15_sampler_rngs():
    """Robosuite 1.5 placement samplers keep independent np.random.Generator instances."""
    child_a = SimpleNamespace(rng=np.random.default_rng())
    child_b = SimpleNamespace(rng=np.random.default_rng())
    composite = SimpleNamespace(
        rng=np.random.default_rng(),
        samplers={"cabinet": child_a, "rack": child_b},
    )
    cond = SimpleNamespace(rng=np.random.default_rng())
    inner = SimpleNamespace(
        rng=np.random.default_rng(),
        placement_initializer=composite,
        conditional_placement_initializer=cond,
        conditional_placement_on_objects_initializer=None,
        object_property_initializers=[SimpleNamespace(rng=np.random.default_rng())],
    )

    class _FakeRobosuite15ControlEnv:
        def __init__(self, env: Any) -> None:
            self.env = env

        def seed(self, seed: int) -> None:
            # Mirrors liberopro ControlEnv.seed: only replaces inner.rng.
            self.env.rng = np.random.default_rng(seed)

    worker = SeededWorker(_FakeRobosuite15ControlEnv(inner))
    worker.seed(0)
    sample1 = (
        float(child_a.rng.uniform(0.0, 1.0)),
        float(child_b.rng.uniform(0.0, 1.0)),
        float(cond.rng.uniform(0.0, 1.0)),
    )
    # Advance generators arbitrarily, then re-seed with 0.
    _ = [child_a.rng.uniform() for _ in range(10)]
    worker.seed(0)
    sample2 = (
        float(child_a.rng.uniform(0.0, 1.0)),
        float(child_b.rng.uniform(0.0, 1.0)),
        float(cond.rng.uniform(0.0, 1.0)),
    )
    assert sample1 == sample2
    # Each sampler gets an independent derived SeedSequence substream (no shared mutable RNG).
    assert child_a.rng is not child_b.rng
    assert child_a.rng is not cond.rng
    assert child_a.rng is not inner.rng
    assert sample1[0] != sample1[1]


def test_seeded_worker_hard_reset_rebuilds_samplers_and_retries_deterministically():
    """On hard_reset=True, seeding must happen after _load_model() and before first sampling."""

    class _HardResetNativeEnv:
        def __init__(self, *, fail_first_attempt: bool = False) -> None:
            self.rng = np.random.default_rng()
            self.hard_reset = True
            self.deterministic_reset = False
            self.fail_first_attempt = fail_first_attempt
            self.attempts_in_this_reset = 0
            self.placement_initializer: Any = None
            self.conditional_placement_initializer: Any = None
            self.conditional_placement_on_objects_initializer: Any = None
            self.object_property_initializers: list[Any] = []
            self._load_model()

        def _load_model(self) -> None:
            # Mirrors robosuite 1.5 / LIBERO-Pro: rebuilds samplers with OS-entropy default_rng()
            # and appends to object_property_initializers without clearing the list.
            self.placement_initializer = SimpleNamespace(
                rng=np.random.default_rng(),
                samplers={
                    "wooden_cabinet_1_sampler": SimpleNamespace(
                        rng=np.random.default_rng()
                    ),
                    "flat_stove_1_sampler": SimpleNamespace(
                        rng=np.random.default_rng()
                    ),
                },
            )
            self.object_property_initializers.append(
                SimpleNamespace(sample=lambda: float(np.random.uniform(0.0, 1.0)))
            )

        def _reset_internal(self) -> tuple[float, float, float]:
            self.attempts_in_this_reset += 1
            if self.fail_first_attempt and self.attempts_in_this_reset == 1:
                raise RuntimeError("RandomizationError")
            for prop_init in self.object_property_initializers:
                prop_init.sample()
            cab = self.placement_initializer.samplers["wooden_cabinet_1_sampler"]
            stove = self.placement_initializer.samplers["flat_stove_1_sampler"]
            return (
                float(cab.rng.uniform(-1.0, 1.0)),
                float(stove.rng.uniform(-1.0, 1.0)),
                float(np.random.uniform(-1.0, 1.0)),
            )

        def reset(self) -> tuple[float, float, float]:
            self._load_model()
            return self._reset_internal()

    class _FakeControlEnv:
        def __init__(self, native: _HardResetNativeEnv) -> None:
            self.env = native

        def seed(self, seed: int) -> None:
            self.env.rng = np.random.default_rng(seed)

        def reset(self) -> tuple[float, float, float]:
            self.env.attempts_in_this_reset = 0
            while True:
                try:
                    return self.env.reset()
                except RuntimeError as exc:
                    if str(exc) != "RandomizationError":
                        raise

    # 1. Standard hard_reset: two resets with the same seed match bit-for-bit even after sampler rebuild.
    worker = SeededWorker(_FakeControlEnv(_HardResetNativeEnv()))
    worker.seed(0)
    pose_1 = worker.reset()
    # Perturb global RNGs between resets.
    random.seed(99999)
    np.random.seed(99999)
    worker.seed(0)
    pose_2 = worker.reset()
    assert pose_1 == pose_2

    # 2. RandomizationError retry: attempt 1 advances substream (no infinite loop) and is reproducible.
    retry_env_a = _HardResetNativeEnv(fail_first_attempt=True)
    worker_a = SeededWorker(_FakeControlEnv(retry_env_a))
    worker_a.seed(7)
    retry_pose_1 = worker_a.reset()
    assert retry_env_a.attempts_in_this_reset == 2

    retry_env_b = _HardResetNativeEnv(fail_first_attempt=True)
    worker_b = SeededWorker(_FakeControlEnv(retry_env_b))
    worker_b.seed(7)
    retry_pose_2 = worker_b.reset()
    assert retry_env_b.attempts_in_this_reset == 2
    assert retry_pose_1 == retry_pose_2
    # Attempt 1 substream must differ from attempt 0 substream.
    no_retry = SeededWorker(
        _FakeControlEnv(_HardResetNativeEnv(fail_first_attempt=False))
    )
    no_retry.seed(7)
    attempt0_pose = no_retry.reset()
    assert retry_pose_1 != attempt0_pose


def test_reset_protocol_ids_are_versioned_and_default_is_upstream():
    assert DEFAULT_RESET_PROTOCOL_MODE == "upstream"
    assert RESET_PROTOCOL == RESET_PROTOCOL_SEEDED
    assert RESET_PROTOCOL_XR3 == "xr3_v3_reset_seed_v1"
    assert (
        len({RESET_PROTOCOL_UPSTREAM, RESET_PROTOCOL_SEEDED, RESET_PROTOCOL_XR3}) == 3
    )
    # None of the current protocols may reuse the removed pre-hard_reset v1 ID.
    legacy_v1 = "libero_worker_python_numpy_seed_v1"
    assert legacy_v1 not in {
        RESET_PROTOCOL_UPSTREAM,
        RESET_PROTOCOL_SEEDED,
        RESET_PROTOCOL_XR3,
    }

    assert resolve_reset_protocol_mode() == "upstream"
    assert resolve_reset_protocol_mode("upstream") == "upstream"
    assert resolve_reset_protocol_mode("seeded") == "seeded"
    assert resolve_reset_protocol_mode("xr3") == "xr3"
    assert resolve_reset_protocol_mode(deterministic_reset=False) == "upstream"
    assert resolve_reset_protocol_mode(deterministic_reset=True) == "seeded"
    assert resolve_reset_protocol_id("upstream") == RESET_PROTOCOL_UPSTREAM
    assert resolve_reset_protocol_id("seeded") == RESET_PROTOCOL_SEEDED
    assert resolve_reset_protocol_id("xr3") == RESET_PROTOCOL_XR3

    with pytest.raises(ValueError, match="conflicting reset options"):
        resolve_reset_protocol_mode("upstream", deterministic_reset=True)
    with pytest.raises(ValueError, match="conflicting reset options"):
        resolve_reset_protocol_mode("seeded", deterministic_reset=False)
    with pytest.raises(ValueError, match="conflicting reset options"):
        resolve_reset_protocol_mode("xr3", deterministic_reset=True)
    with pytest.raises(ValueError, match="conflicting reset options"):
        resolve_reset_protocol_mode("xr3", deterministic_reset=False)
    with pytest.raises(ValueError, match="reset_protocol must be one of"):
        resolve_reset_protocol_mode("invalid")


def test_xr3_mode_is_idempotent_across_reset_counts_and_matches_xr3_policy_takeover():
    """xr3 mode reproduces XR3-V3's 3rd underlying OffScreenRenderEnv.reset() on every reset."""

    class _MockLiberoProEnv:
        def __init__(self, *, fail_first_attempt: bool = False) -> None:
            self.rng = np.random.default_rng()
            self.hard_reset = True
            self.deterministic_reset = False
            self.fail_first_attempt = False
            self.attempts_in_this_reset = 0
            self.object_property_initializers: list[Any] = []
            # 1st underlying reset happens inside __init__ (just like OffScreenRenderEnv).
            self._load_model()
            self._reset_internal()
            self.fail_first_attempt = fail_first_attempt

        def _load_model(self) -> None:
            # Mirrors BDDLBaseDomain._setup_placement_initializer(): appends without clearing.
            self.object_property_initializers.append(
                SimpleNamespace(sample=lambda: float(np.random.uniform(0.0, 1.0)))
            )

        def _reset_internal(self) -> tuple[int, float, float]:
            self.attempts_in_this_reset += 1
            if self.fail_first_attempt and self.attempts_in_this_reset == 1:
                raise RuntimeError("RandomizationError")
            for prop_init in self.object_property_initializers:
                prop_init.sample()
            return (
                len(self.object_property_initializers),
                float(np.random.uniform(-0.01, 0.01)),
                float(np.random.uniform(0.29, 0.31)),
            )

        def reset(self) -> tuple[int, float, float]:
            self._load_model()
            return self._reset_internal()

    class _MockControlEnv:
        def __init__(self, native: _MockLiberoProEnv) -> None:
            self.env = native

        def seed(self, seed: int) -> None:
            self.env.rng = np.random.default_rng(seed)

        def reset(self) -> tuple[int, float, float]:
            self.env.attempts_in_this_reset = 0
            while True:
                try:
                    return self.env.reset()
                except RuntimeError as exc:
                    if str(exc) != "RandomizationError":
                        raise

    # Reference: exact XR3-V3 original behavior (v1: seed_legacy_rngs, no clear,
    # 1 __init__ + 1 BaseEnvClient reset_on_init + 1 primitives.reset = 3 underlying resets).
    seed_legacy_rngs(0)
    xr3_orig = _MockControlEnv(_MockLiberoProEnv())
    seed_legacy_rngs(0)
    xr3_orig.seed(0)
    xr3_orig.reset()  # BaseEnvClient(reset_on_init=True)
    seed_legacy_rngs(0)
    xr3_orig.seed(0)
    xr3_ref_pose = xr3_orig.reset()  # primitives.reset()
    assert xr3_ref_pose[0] == 3  # 1 from __init__ + 2 from LiberoEnv.reset()

    # Our xr3 mode: 1st, 2nd (#371), 3rd, and 5th reset ALL match XR3 reference bit-for-bit!
    seed_legacy_rngs(0)
    worker_xr3 = SeededWorker(
        _MockControlEnv(_MockLiberoProEnv()), initial_seed=0, mode="xr3"
    )
    for reset_idx in range(5):
        # Perturb global RNGs arbitrarily between resets.
        random.seed(1000 + reset_idx)
        np.random.seed(1000 + reset_idx)
        worker_xr3.seed(0)
        pose = worker_xr3.reset()
        assert pose == xr3_ref_pose

    # Also idempotent when reset() is called directly without an intervening seed().
    random.seed(55555)
    np.random.seed(55555)
    assert worker_xr3.reset() == xr3_ref_pose

    # Contrast: seeded (v2) normalizes to 1 property initializer copy and differs from xr3.
    seed_legacy_rngs(0)
    worker_seeded = SeededWorker(
        _MockControlEnv(_MockLiberoProEnv()), initial_seed=0, mode="seeded"
    )
    worker_seeded.seed(0)
    seeded_pose = worker_seeded.reset()
    assert seeded_pose[0] == 1
    assert seeded_pose != xr3_ref_pose

    # RandomizationError retry in xr3 mode advances RNGs deterministically and terminates.
    retry_a = SeededWorker(
        _MockControlEnv(_MockLiberoProEnv(fail_first_attempt=True)),
        initial_seed=7,
        mode="xr3",
    )
    retry_a.seed(7)
    pose_retry_a = retry_a.reset()
    assert retry_a.wrapped.env.attempts_in_this_reset == 2

    retry_b = SeededWorker(
        _MockControlEnv(_MockLiberoProEnv(fail_first_attempt=True)),
        initial_seed=7,
        mode="xr3",
    )
    retry_b.seed(7)
    pose_retry_b = retry_b.reset()
    assert retry_b.wrapped.env.attempts_in_this_reset == 2
    assert pose_retry_a == pose_retry_b

    # deterministic_libero_class(mode="xr3") advertises RESET_PROTOCOL_XR3.
    class _BaseEnv:
        def __init__(self) -> None:
            self.num_envs = 1
            self.specific_reset_id = 0
            self.cfg = SimpleNamespace(is_eval=True)
            self.seed = 0

        def get_env_fns(self) -> list[Any]:
            return [lambda: _MockControlEnv(_MockLiberoProEnv())]

    Xr3EnvClass = deterministic_libero_class(_BaseEnv, mode="xr3")
    assert Xr3EnvClass.rpent_reset_protocol == RESET_PROTOCOL_XR3
    w = Xr3EnvClass().get_env_fns()[0]()
    assert isinstance(w, SeededWorker)
    assert w._mode == "xr3"
    w.seed(0)
    assert w.reset() == xr3_ref_pose
    assert w.reset() == xr3_ref_pose


def test_reset_seed_module_has_no_robots_imports():
    """Enforce #370 one-way boundary: components/sim must never import robots.*."""
    path = (
        Path(__file__).resolve().parents[4]
        / "components"
        / "sim"
        / "libero"
        / "reset_seed.py"
    )
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("robots")
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("robots")
