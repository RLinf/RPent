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

"""Task selection must preserve the requested benchmark identity."""

import sys
import types
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from components.sim.libero import env_server
from components.sim.libero.env_server import LiberoEnvFacade, make_env


@pytest.fixture
def backend(monkeypatch):
    initialized = []
    reads = []
    counts = (2, 0, 4)

    def initial_states(task):
        reads.append(task)
        return range(counts[task])

    suite = SimpleNamespace(
        get_num_tasks=lambda: len(counts), get_task_init_states=initial_states
    )

    class LiberoEnv:
        def __init__(self, cfg, **kwargs):
            self.cfg = cfg
            # As in RLinf, variant resolution and counting precede assignment,
            # while simulator construction happens only after assignment.
            self.specific_reset_id = cfg.specific_reset_id
            self.trial_id_bins = [
                len(suite.get_task_init_states(task))
                for task in range(suite.get_num_tasks())
            ]
            self.update_reset_state_ids()
            initialized.append(self.specific_reset_id)

        def get_env_fns(self):
            return [Mock]

        def update_reset_state_ids(self):
            self.reset_state_ids = [self.specific_reset_id]

    for name in ("rlinf", "rlinf.envs", "rlinf.envs.sim", "rlinf.envs.sim.libero"):
        module = types.ModuleType(name)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
    module = types.ModuleType("rlinf.envs.sim.libero.libero_env")
    module.LiberoEnv = LiberoEnv
    monkeypatch.setitem(sys.modules, module.__name__, module)
    utils = types.ModuleType("rlinf.envs.sim.libero.utils")
    utils.get_benchmark_overridden = lambda _: lambda: suite
    monkeypatch.setitem(sys.modules, utils.__name__, utils)
    env_server._task_count.cache_clear()
    yield SimpleNamespace(initialized=initialized, reads=reads)
    env_server._task_count.cache_clear()


@pytest.mark.parametrize("task", [-1, -3, 3, 10])
def test_invalid_task_cannot_alias_another_task(backend, task):
    with pytest.raises(ValueError, match="task_id.*demo"):
        make_env(task_id=task, seed=0, suite_name="demo")
    assert not backend.reads
    assert not backend.initialized


def test_invalid_task_preserves_the_warm_scene(backend, monkeypatch):
    from robots.libero.rollout import open_episode
    from rpent.components.env.scene import SceneCache

    monkeypatch.setenv("LIBERO_TYPE", "")
    cache, scene = SceneCache(), Mock()
    with cache.use("warm", lambda: scene):
        pass
    with (
        pytest.raises(ValueError, match="task_id"),
        open_episode({"task": 3}, cache=cache),
    ):
        pass
    scene.close.assert_not_called()
    cache.close()
    scene.close.assert_called_once_with()


def test_empty_selected_task_is_rejected_before_simulator_start(backend):
    with pytest.raises(ValueError, match="demo.*task 1.*no initial states"):
        make_env(task_id=1, seed=0, suite_name="demo")
    assert not backend.initialized


@pytest.mark.parametrize(
    ("task", "seed", "reset_id"), [(0, 3, 1), (2, 0, 2), (2, 5, 3), (2, 7, 5)]
)
def test_valid_task_offsets_and_seed_wrapping_are_preserved(
    backend, task, seed, reset_id
):
    env = make_env(task_id=task, seed=seed, suite_name="demo")
    config = env.cfg
    assert env.reset_state_ids == [reset_id]
    assert config.seed == seed
    assert config.task_suite_name == "demo"
    assert backend.initialized == [reset_id]
    env.update_reset_state_ids()
    assert env.reset_state_ids == [reset_id]
    assert config.specific_reset_id == reset_id
    assert backend.reads == [0, 1, 2]


def test_control_worker_only_returns_requested_images(backend):
    from components.sim.libero.calibration import ControlObservation

    env = make_env(task_id=2, seed=1, suite_name="demo", control_state=True)
    assert not env.cfg.init_params.use_camera_obs
    assert isinstance(env.get_env_fns()[0](), ControlObservation)
    env.env = Mock()
    env.env.render.return_value = ["frame"]
    assert env.render_camera("wrist", 4, 8, True) == "frame"
    env.env.render.assert_called_once_with(
        camera_name="wrist", width=8, height=4, depth=True
    )
    assert env._wrap_obs([{"control_state": 7, "rgb": "frame"}]) == {
        "control_state": [7]
    }


def test_reseeding_pins_the_next_trial_without_rereading_the_suite(backend):
    env = make_env(task_id=2, seed=1, suite_name="demo")
    facade = LiberoEnvFacade(env, meta={"seed": 1})
    for seed, reset_id in [(1, 3), (6, 4), (1, 3)]:
        facade.select_seed(seed)
        assert env.seed == env.cfg.seed == facade.get_env_meta()["seed"] == seed
        assert env.reset_state_ids == [reset_id]
        assert env.specific_reset_id == env.cfg.specific_reset_id == reset_id
    assert backend.reads == [0, 1, 2]
