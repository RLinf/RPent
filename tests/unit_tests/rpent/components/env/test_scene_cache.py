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

"""Contracts for SceneCache lifecycle and lazy RobotSpec episode_provider."""

from __future__ import annotations

import sys
import types
from contextlib import contextmanager

import pytest

from rpent.components.env.scene import SceneCache, check_step_limit
from rpent.robots.robot_spec import episode_provider


class _FakeScene:
    def __init__(self, label: str, *, fail_close: bool = False) -> None:
        self.label = label
        self.fail_close = fail_close
        self.closed = 0
        self.resets = 0

    def close(self) -> None:
        self.closed += 1
        if self.fail_close:
            raise RuntimeError("close boom")


def test_check_step_limit_rejects_non_positive_and_bool() -> None:
    check_step_limit(1)
    check_step_limit(200)
    for bad in (0, -5, True, False, 1.5, "10"):
        with pytest.raises(ValueError, match="max_episode_steps"):
            check_step_limit(bad)  # type: ignore[arg-type]


def test_scene_cache_reuses_resets_replaces_and_honors_discard_scene_flag() -> None:
    created: list[_FakeScene] = []
    cache = SceneCache()

    def make(label: str) -> _FakeScene:
        scene = _FakeScene(label)
        created.append(scene)
        return scene

    with cache.use(
        "k1", lambda: make("s1"), reset=lambda s: setattr(s, "resets", s.resets + 1)
    ) as s1:
        assert s1.label == "s1"
        assert s1.resets == 0

    # Same key reuses scene and runs reset.
    with cache.use(
        "k1", lambda: make("unused"), reset=lambda s: setattr(s, "resets", s.resets + 1)
    ) as s1_again:
        assert s1_again is s1
        assert s1.resets == 1

    # Exception with discard_scene=False keeps the cached scene alive.
    class _KeepSceneError(RuntimeError):
        discard_scene = False

    with pytest.raises(_KeepSceneError):
        with cache.use("k1", lambda: make("unused")) as s1_keep:
            assert s1_keep is s1
            raise _KeepSceneError("transient")
    assert s1.closed == 0

    # Ordinary exception discards and closes the cached scene.
    with pytest.raises(RuntimeError, match="sim crash"):
        with cache.use("k1", lambda: make("unused")) as s1_drop:
            assert s1_drop is s1
            raise RuntimeError("sim crash")
    assert s1.closed == 1

    # Key change replaces the active scene cleanly.
    with cache.use("k2", lambda: make("s2")) as s2:
        assert s2.label == "s2"
    with cache.use("k3", lambda: make("s3")) as s3:
        assert s2.closed == 1
        assert s3.label == "s3"
    cache.close()
    assert s3.closed == 1


def test_scene_cache_custom_discard_and_health_tracking() -> None:
    cache = SceneCache()
    scene = _FakeScene("proc")
    discarded: list[_FakeScene] = []

    with pytest.raises(RuntimeError, match="episode boom"):
        with cache.use("proc_key", lambda: scene, discard=discarded.append):
            raise RuntimeError("episode boom")
    assert discarded == [scene]
    assert scene.closed == 0
    assert cache.healthy is True

    # Changing process key when custom discard is bound requires a new simulator.
    with pytest.raises(ValueError, match="Changing process settings"):
        with cache.use(
            "other_key", lambda: _FakeScene("other"), discard=discarded.append
        ):
            pass

    # Failed close marks cache unhealthy so future use fails fast.
    bad_cache = SceneCache()
    with pytest.raises(RuntimeError, match="close boom"):
        with bad_cache.use("k", lambda: _FakeScene("bad", fail_close=True)):
            raise RuntimeError("trigger discard")
    assert bad_cache.healthy is False
    with pytest.raises(RuntimeError, match="restart"):
        with bad_cache.use("k", lambda: _FakeScene("new")):
            pass


def test_scene_cache_rejects_concurrent_reentry() -> None:
    cache = SceneCache()
    with cache.use("k", lambda: _FakeScene("s")):
        with pytest.raises(RuntimeError, match="already in use"):
            with cache.use("k", lambda: _FakeScene("s2")):
                pass
    cache.close()


def test_episode_provider_defers_rollout_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pkg_name = "_fake_robot_pkg_for_test"
    rollout_name = f"{pkg_name}.rollout"
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = []  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, pkg_name, pkg)

    provider = episode_provider(pkg_name)
    assert rollout_name not in sys.modules

    rollout_mod = types.ModuleType(rollout_name)

    @contextmanager
    def _open_episode(task_id: int):
        yield f"kit:{task_id}"

    rollout_mod.open_episode = _open_episode  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, rollout_name, rollout_mod)

    with provider(7) as kit:
        assert kit == "kit:7"
