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

"""Opt-in reproducible reset for LIBERO's legacy and robosuite 1.5 placement RNGs.

LIBERO's region samplers consume the process-local ``np.random`` singleton,
while robosuite 1.5 / LIBERO-Pro also constructs per-sampler
``np.random.Generator`` instances inside ``_load_model()`` on every
``hard_reset=True`` reset. Fixed ``qpos`` init-states do not restore fixture
body transforms. Seeding both legacy singletons and independent
``SeedSequence`` substreams right after ``_load_model()`` and before
``_reset_internal()``'s first sampling restores bit-exact reproducibility
without modifying installed packages or importing ``robots.*`` (preserving
the ``#370`` one-way component boundary).

Ported from XR3-V3 ``rpent_xr/runtime/robots/libero/reset_seed.py`` and
extended for robosuite 1.5 / LIBERO-Pro ``hard_reset=True`` sampler rebuilds.
"""

from __future__ import annotations

import random
from typing import Any

import numpy as np

# Versioned reset protocol identifiers. Two algorithms that produce different
# initial fixture poses MUST NEVER share a protocol ID:
# - v1 (legacy, removed): "libero_worker_python_numpy_seed_v1" (pre-hard_reset fix)
# - upstream v1: bare RLinf LiberoEnv reset matching upstream #371
# - seeded v2: clears leaked object_property_initializers + reseeds after _load_model()
# - xr3 v1: idempotent XR3-V3 policy-takeover scene parity (2x property-initializer
#   sampling offset + legacy/native RNG reseeding before _load_model())
RESET_PROTOCOL_UPSTREAM = "libero_upstream_default_v1"
RESET_PROTOCOL_SEEDED = "libero_worker_hard_reset_seed_v2"
RESET_PROTOCOL_XR3 = "xr3_v3_reset_seed_v1"
RESET_PROTOCOL = RESET_PROTOCOL_SEEDED
RESET_PROTOCOL_MODES = ("upstream", "seeded", "xr3")
DEFAULT_RESET_PROTOCOL_MODE = "upstream"


def resolve_reset_protocol_mode(
    reset_protocol: str | None = None,
    *,
    deterministic_reset: bool | None = None,
) -> str:
    """Resolve CLI/API reset-protocol inputs to ``'upstream'``, ``'seeded'``, or ``'xr3'``."""
    if reset_protocol is not None and reset_protocol not in RESET_PROTOCOL_MODES:
        raise ValueError(
            f"reset_protocol must be one of {RESET_PROTOCOL_MODES!r}; got {reset_protocol!r}"
        )
    if deterministic_reset is not None:
        mapped = "seeded" if deterministic_reset else "upstream"
        if reset_protocol is not None and reset_protocol != mapped:
            raise ValueError(
                f"conflicting reset options: reset_protocol={reset_protocol!r} "
                f"with deterministic_reset={deterministic_reset!r}"
            )
        return mapped
    return DEFAULT_RESET_PROTOCOL_MODE if reset_protocol is None else reset_protocol


def resolve_reset_protocol_id(mode: str) -> str:
    """Map a reset-protocol mode name to its versioned wire protocol ID."""
    resolved = resolve_reset_protocol_mode(mode)
    if resolved == "seeded":
        return RESET_PROTOCOL_SEEDED
    if resolved == "xr3":
        return RESET_PROTOCOL_XR3
    return RESET_PROTOCOL_UPSTREAM


_SAMPLER_ATTRS = (
    "placement_initializer",
    "conditional_placement_initializer",
    "conditional_placement_on_objects_initializer",
    "object_property_initializers",
)


def _validate_seed(seed: int | np.integer) -> int:
    if (
        not isinstance(seed, (int, np.integer))
        or isinstance(seed, bool)
        or not 0 <= int(seed) < 2**32
    ):
        raise ValueError("LIBERO reset needs an unsigned 32-bit seed")
    return int(seed)


def _validate_attempt(attempt: int) -> int:
    if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt < 0:
        raise ValueError("LIBERO reset attempt must be a non-negative integer")
    return attempt


def _unwrap_native_env(env: Any) -> Any:
    """Unwrap SeededWorker / ControlEnv wrappers to reach the robosuite env."""
    cur = env
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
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


def _derived_uint32(seed: int, *domain_tags: int) -> int:
    seq = np.random.SeedSequence([seed, *domain_tags])
    return int(seq.generate_state(1, dtype=np.uint32)[0])


def seed_legacy_rngs(seed: int | np.integer) -> None:
    """Seed both Python's ``random`` and NumPy's legacy ``np.random`` singletons."""
    int_seed = _validate_seed(seed)
    random.seed(int_seed)
    np.random.seed(int_seed)


def _collect_generator_targets(inner: Any) -> list[Any]:
    """Collect env/robot/sampler objects carrying an ``np.random.Generator`` in deterministic order."""
    targets: list[Any] = []
    seen: set[int] = set()

    def _visit(obj: Any) -> None:
        if obj is None or id(obj) in seen:
            return
        seen.add(id(obj))
        if isinstance(getattr(obj, "rng", None), np.random.Generator):
            targets.append(obj)
        samplers = getattr(obj, "samplers", None)
        if isinstance(samplers, dict):
            for child in samplers.values():
                _visit(child)
        elif isinstance(samplers, (list, tuple)):
            for child in samplers:
                _visit(child)

    _visit(inner)
    robots = getattr(inner, "robots", None)
    if isinstance(robots, (list, tuple)):
        for robot in robots:
            _visit(robot)
    for attr in _SAMPLER_ATTRS:
        val = getattr(inner, attr, None)
        if isinstance(val, (list, tuple)):
            for item in val:
                _visit(item)
        else:
            _visit(val)
    return targets


def seed_env_generators(
    env: Any,
    seed: int | np.integer,
    *,
    attempt: int = 0,
) -> None:
    """Deterministically rebind robosuite 1.5 ``np.random.Generator`` sampler RNGs.

    Each generator owner (``env.rng``, robots, and each placement/property
    sampler) receives an independent derived ``np.random.SeedSequence``
    substream rather than sharing a single mutable generator.
    """
    int_seed = _validate_seed(seed)
    int_attempt = _validate_attempt(attempt)
    inner = _unwrap_native_env(env)
    targets = _collect_generator_targets(inner)
    if not targets:
        return
    root_seq = (
        np.random.SeedSequence(int_seed)
        if int_attempt == 0
        else np.random.SeedSequence([int_seed, int_attempt])
    )
    for target, child_seq in zip(targets, root_seq.spawn(len(targets)), strict=True):
        target.rng = np.random.default_rng(child_seq)


def _rebind_native_rng(native: Any, seed: int) -> None:
    """Mirror ``ControlEnv.seed(seed)`` by rebinding ``native.rng`` when present."""
    if isinstance(getattr(native, "rng", None), np.random.Generator):
        native.rng = np.random.default_rng(seed)


def _seed_load_phase(native: Any, seed: int, attempt: int) -> None:
    """Seed legacy RNGs and env.rng deterministically before ``_load_model()``."""
    load_seed = _derived_uint32(seed, attempt, 1)
    seed_legacy_rngs(load_seed)
    if isinstance(getattr(native, "rng", None), np.random.Generator):
        native.rng = np.random.default_rng(np.random.SeedSequence([seed, attempt, 1]))


def _seed_reset_attempt(native: Any, seed: int, attempt: int) -> None:
    """Seed legacy RNGs and independent per-sampler generators before ``_reset_internal()``."""
    legacy_seed = seed if attempt == 0 else _derived_uint32(seed, attempt, 2)
    seed_legacy_rngs(legacy_seed)
    seed_env_generators(native, seed, attempt=attempt)


_SEEDED_WORKER_MODES = ("seeded", "xr3")


class SeededWorker:
    """Thin proxy around a worker-side LIBERO env that re-seeds legacy and sampler RNGs.

    Supports two deterministic protocols:

    * ``mode="seeded"`` (``libero_worker_hard_reset_seed_v2``): clears leaked
      ``object_property_initializers`` before ``_load_model()`` and re-seeds both
      legacy singletons and per-sampler ``np.random.Generator`` substreams before
      ``_reset_internal()``.
    * ``mode="xr3"`` (``xr3_v3_reset_seed_v1``): idempotently reproduces XR3-V3's
      exact policy-takeover scene on every reset regardless of prior reset count:
      clears leaked ``object_property_initializers``, seeds legacy RNGs and
      ``native.rng`` right before ``_load_model()`` on attempt 0, and normalizes
      ``object_property_initializers`` to three copies (matching XR3-V3's 3rd
      underlying ``OffScreenRenderEnv.reset()``: 1 in ``__init__``, 1 in
      ``BaseEnvClient.__init__(reset_on_init=True)``, 1 in ``primitives.reset()``).
    """

    def __init__(
        self,
        wrapped: Any,
        *,
        initial_seed: int | np.integer | None = None,
        mode: str = "seeded",
    ) -> None:
        if mode not in _SEEDED_WORKER_MODES:
            raise ValueError(
                f"SeededWorker mode must be one of {_SEEDED_WORKER_MODES!r}; got {mode!r}"
            )
        self.wrapped = wrapped
        self._mode: str = mode
        self._seed: int | None = (
            _validate_seed(initial_seed) if initial_seed is not None else None
        )
        self._reset_attempt: int = 0
        self._loaded_in_attempt: bool = False
        self._in_reset_internal: bool = False
        self._hooked_env_ids: set[int] = set()
        self._install_reset_hooks()

    def __getattr__(self, key: str) -> Any:
        return getattr(self.wrapped, key)

    def _install_reset_hooks(self) -> None:
        native = _unwrap_native_env(self.wrapped)
        if native is None or id(native) in self._hooked_env_ids:
            return
        orig_load_model = getattr(native, "_load_model", None)
        orig_reset_internal = getattr(native, "_reset_internal", None)
        if not callable(orig_load_model) and not callable(orig_reset_internal):
            return
        self._hooked_env_ids.add(id(native))

        if callable(orig_load_model):

            def _seeded_load_model(*args: Any, **kwargs: Any) -> Any:
                # BDDLBaseDomain._setup_placement_initializer() rebuilds
                # placement_initializer on every hard_reset=True but forgets to
                # clear object_property_initializers, appending duplicate
                # OpenCloseSampler/TurnOnOffSampler entries on each reset and
                # shifting np.random before fixture sampling.
                prop_inits = getattr(native, "object_property_initializers", None)
                if isinstance(prop_inits, list):
                    prop_inits.clear()
                if self._mode == "xr3":
                    self._loaded_in_attempt = True
                    if self._seed is not None and self._reset_attempt == 0:
                        seed_legacy_rngs(self._seed)
                        _rebind_native_rng(native, self._seed)
                    result = orig_load_model(*args, **kwargs)
                    # XR3-V3 runs 3 underlying OffScreenRenderEnv resets before
                    # policy takeover (1 in __init__, 1 in BaseEnvClient
                    # reset_on_init=True, 1 in primitives.reset()), leaving 3
                    # copies of the task's object_property_initializers.
                    # Normalize to 3 copies on every hard_reset so 1, 2, or N
                    # client resets always yield the identical XR3 reference scene.
                    prop_inits_after = getattr(
                        native, "object_property_initializers", None
                    )
                    if isinstance(prop_inits_after, list) and prop_inits_after:
                        single_copy = list(prop_inits_after)
                        prop_inits_after.extend(single_copy)
                        prop_inits_after.extend(single_copy)
                    return result

                if self._seed is not None:
                    _seed_load_phase(native, self._seed, self._reset_attempt)
                return orig_load_model(*args, **kwargs)

            native._load_model = _seeded_load_model

        if callable(orig_reset_internal):

            def _seeded_reset_internal(*args: Any, **kwargs: Any) -> Any:
                if self._seed is not None and not self._in_reset_internal:
                    attempt = self._reset_attempt
                    self._reset_attempt += 1
                    loaded = self._loaded_in_attempt
                    self._loaded_in_attempt = False
                    if self._mode == "xr3":
                        if attempt == 0 and not loaded:
                            seed_legacy_rngs(self._seed)
                            _rebind_native_rng(native, self._seed)
                    else:
                        _seed_reset_attempt(native, self._seed, attempt)
                    self._in_reset_internal = True
                    try:
                        return orig_reset_internal(*args, **kwargs)
                    finally:
                        self._in_reset_internal = False
                return orig_reset_internal(*args, **kwargs)

            native._reset_internal = _seeded_reset_internal

    def seed(self, seed: int | np.integer) -> Any:
        int_seed = _validate_seed(seed)
        self._seed = int_seed
        self._reset_attempt = 0
        self._loaded_in_attempt = False
        seed_legacy_rngs(int_seed)
        result = self.wrapped.seed(int_seed)
        if self._mode == "seeded":
            seed_env_generators(self.wrapped, int_seed, attempt=0)
        self._install_reset_hooks()
        return result

    def reset(self, *args: Any, **kwargs: Any) -> Any:
        self._reset_attempt = 0
        self._loaded_in_attempt = False
        self._install_reset_hooks()
        if self._seed is not None:
            seed_legacy_rngs(self._seed)
            if self._mode == "seeded":
                seed_env_generators(self.wrapped, self._seed, attempt=0)
            else:
                _rebind_native_rng(_unwrap_native_env(self.wrapped), self._seed)
        return self.wrapped.reset(*args, **kwargs)


def deterministic_libero_class(base_class: type, *, mode: str = "seeded") -> type:
    """Wrap ``LiberoEnv`` so its fixed single-task eval worker applies ``mode`` seeding."""
    if mode not in _SEEDED_WORKER_MODES:
        raise ValueError(
            f"deterministic_libero_class mode must be one of {_SEEDED_WORKER_MODES!r}; got {mode!r}"
        )
    protocol_id = resolve_reset_protocol_id(mode)

    class DeterministicLiberoEnv(base_class):
        rpent_reset_protocol = protocol_id

        def get_env_fns(self) -> list[Any]:
            # This adapter is for the fixed single-task RPC worker. A task
            # reconfiguration constructs an unwrapped worker upstream.
            if (
                self.num_envs != 1
                or self.specific_reset_id is None
                or not self.cfg.is_eval
            ):
                raise ValueError(
                    "deterministic reset requires one fixed evaluation worker"
                )
            result: list[Any] = []
            for factory in super().get_env_fns():

                def wrapped(
                    factory: Any = factory,
                    seed: int = self.seed,
                    worker_mode: str = mode,
                ) -> Any:
                    seed_legacy_rngs(seed)
                    worker = factory()
                    if worker_mode == "seeded":
                        seed_env_generators(worker, seed)
                    return SeededWorker(worker, initial_seed=seed, mode=worker_mode)

                result.append(wrapped)
            return result

    return DeterministicLiberoEnv


__all__ = [
    "DEFAULT_RESET_PROTOCOL_MODE",
    "RESET_PROTOCOL",
    "RESET_PROTOCOL_MODES",
    "RESET_PROTOCOL_SEEDED",
    "RESET_PROTOCOL_UPSTREAM",
    "RESET_PROTOCOL_XR3",
    "SeededWorker",
    "deterministic_libero_class",
    "resolve_reset_protocol_id",
    "resolve_reset_protocol_mode",
    "seed_env_generators",
    "seed_legacy_rngs",
]
