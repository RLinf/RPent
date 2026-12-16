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


"""Offline DROID calibration, subtask and replay checks."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from robots.robolab.absolute_ik import (
    _FAST_KIT_FLAGS as RL_FAST_KIT_FLAGS,
)
from robots.robolab.absolute_ik import (
    _SINGLE_ENV_PHYSX_CAPACITIES,
    RoboLabEpisodeRuntime,
    _apply_fast_render_cfg,
    _apply_single_env_physx_cfg,
    require_isaac_eula,
)
from robots.robolab.r1 import RoboLabPrimitives, open_episode


def test_robolab_default_views_match_across_render_qualities():
    camera = RoboLabPrimitives.__new__(RoboLabPrimitives)
    camera.display_size = camera.default_image_size
    assert camera._display_shape((360, 640)) == (360, 640)
    assert camera._display_shape((432, 768)) == (360, 640)
    camera.display_size = 1024
    assert camera._display_shape((1080, 1920)) == (576, 1024)


def test_robolab_single_env_physx_shrinks_1gib_buffers_without_touching_solver() -> (
    None
):
    physx = SimpleNamespace(
        gpu_temp_buffer_capacity=2**30,
        gpu_heap_capacity=2**30,
        gpu_collision_stack_size=2**30,
        gpu_max_rigid_contact_count=2**23,
        gpu_max_rigid_patch_count=5 * 2**15,
        gpu_found_lost_pairs_capacity=2**21,
        gpu_found_lost_aggregate_pairs_capacity=2**25,
        gpu_total_aggregate_pairs_capacity=2**21,
        gpu_max_soft_body_contacts=2**20,
        gpu_max_particle_contacts=2**20,
        gpu_max_num_partitions=8,
        solver_type=1,
        bounce_threshold_velocity=0.2,
        friction_offset_threshold=0.04,
        enable_stabilization=True,
    )
    cfg = SimpleNamespace(
        scene=SimpleNamespace(num_envs=1),
        sim=SimpleNamespace(physx=physx),
    )
    _apply_single_env_physx_cfg(cfg)
    for attr, expected_cap in _SINGLE_ENV_PHYSX_CAPACITIES.items():
        assert getattr(physx, attr) == expected_cap
    # Solver accuracy parameters must stay 100% untouched.
    assert physx.solver_type == 1
    assert physx.bounce_threshold_velocity == pytest.approx(0.2)
    assert physx.friction_offset_threshold == pytest.approx(0.04)
    assert physx.enable_stabilization is True

    # Already-smaller buffer capacities must never be inflated, and num_envs > 1 is untouched.
    small_physx = SimpleNamespace(gpu_heap_capacity=2**20)
    _apply_single_env_physx_cfg(
        SimpleNamespace(
            scene=SimpleNamespace(num_envs=1),
            sim=SimpleNamespace(physx=small_physx),
        )
    )
    assert small_physx.gpu_heap_capacity == 2**20

    multi_physx = SimpleNamespace(gpu_heap_capacity=2**30)
    _apply_single_env_physx_cfg(
        SimpleNamespace(
            scene=SimpleNamespace(num_envs=16),
            sim=SimpleNamespace(physx=multi_physx),
        )
    )
    assert multi_physx.gpu_heap_capacity == 2**30


def test_robolab_fast_render_cfg_preserves_nrd_denoiser_and_shrinks_dlss_and_viewer() -> (
    None
):
    assert not any("texturestreaming" in f.lower() for f in RL_FAST_KIT_FLAGS)
    render_cfg = SimpleNamespace(
        rendering_mode=None,
        dlss_mode=1,
        enable_dl_denoiser=True,
        enable_dlssg=True,
        enable_global_illumination=True,
        enable_reflections=True,
        enable_ambient_occlusion=True,
        enable_shadows=True,
    )
    viewer_cfg = SimpleNamespace(resolution=(1280, 720))
    cfg = SimpleNamespace(
        sim=SimpleNamespace(render=render_cfg),
        viewer=viewer_cfg,
    )
    _apply_fast_render_cfg(cfg)
    assert render_cfg.rendering_mode == "balanced"
    assert render_cfg.dlss_mode == 0
    assert type(render_cfg.dlss_mode) is int
    assert render_cfg.enable_dl_denoiser is True
    assert render_cfg.enable_global_illumination is True
    assert render_cfg.enable_dlssg is False
    assert render_cfg.enable_reflections is False
    assert render_cfg.enable_ambient_occlusion is False
    assert render_cfg.enable_shadows is True
    assert viewer_cfg.resolution == (64, 64)


def test_robolab_reset_scene_restores_ik_lambda_and_resets_recorders() -> None:
    rt = RoboLabEpisodeRuntime.__new__(RoboLabEpisodeRuntime)
    rt._render_dirty = False
    calls: list[tuple[str, Any]] = []
    ik_params = {"lambda_val": 0.25}
    term_cfg = SimpleNamespace(controller=SimpleNamespace(ik_params=ik_params))
    fake_env = SimpleNamespace(
        reset_eval_state=lambda: calls.append(("reset_eval_state", None)),
        reset=lambda seed=None: calls.append(("reset", seed)),
        action_manager=SimpleNamespace(
            get_term=lambda name: (
                SimpleNamespace(cfg=term_cfg) if name == "arm_action" else None
            )
        ),
        recorder_manager=SimpleNamespace(
            clear=lambda: calls.append(("recorder_clear", None)),
            _terms={
                "subtask": SimpleNamespace(
                    subtask_state_machines=[
                        SimpleNamespace(
                            subtasks=[1, 2],
                            reset=lambda: calls.append(("sm_reset", None)),
                        )
                    ],
                    reset=lambda env_ids=None: calls.append(
                        ("subtask_reset", list(env_ids or []))
                    ),
                    infos=[{"score": 0.8}],
                    _final_infos=[{"score": 0.8}],
                )
            },
        ),
    )
    rt._scene = fake_env

    rt._reset_scene(42)

    assert ik_params["lambda_val"] == pytest.approx(0.01)
    assert ("recorder_clear", None) in calls
    assert ("reset_eval_state", None) in calls
    assert ("reset", 42) in calls
    assert ("subtask_reset", [0]) in calls
    assert fake_env.recorder_manager._terms["subtask"].infos[0]["score"] == 0.0
    assert rt._render_dirty is True


def test_robolab_reset_scene_restores_articulation_targets_ik_controller_and_predicate_state(
    monkeypatch,
) -> None:
    class _FakeTensor:
        def __init__(self, vals: list[float]) -> None:
            self.vals = list(vals)

        def clone(self) -> _FakeTensor:
            return _FakeTensor(self.vals)

        def zero_(self) -> _FakeTensor:
            self.vals = [0.0 for _ in self.vals]
            return self

    pos_targets: list[list[float]] = []
    vel_targets: list[list[float]] = []
    eff_targets: list[list[float]] = []
    ik_resets: list[bool] = []
    proc_act = _FakeTensor([1.5, -2.0])
    fake_art = SimpleNamespace(
        data=SimpleNamespace(
            default_joint_pos=_FakeTensor([0.1, 0.2, 0.3]),
            default_joint_vel=_FakeTensor([0.0, 0.0, 0.0]),
        ),
        set_joint_position_target=lambda t: pos_targets.append(list(t.vals)),
        set_joint_velocity_target=lambda t: vel_targets.append(list(t.vals)),
        set_joint_effort_target=lambda t: eff_targets.append(list(t.vals)),
    )
    fake_ws_mod = SimpleNamespace(
        _global_world=SimpleNamespace(_predicate_state={"latched_goal": {"done": True}})
    )
    monkeypatch.setitem(sys.modules, "robolab.core.world.world_state", fake_ws_mod)

    rt = RoboLabEpisodeRuntime.__new__(RoboLabEpisodeRuntime)
    rt._render_dirty = False
    rt._scene = SimpleNamespace(
        scene=SimpleNamespace(articulations={"robot": fake_art}),
        reset_eval_state=lambda: None,
        reset=lambda seed=None: None,
        action_manager=SimpleNamespace(
            get_term=lambda name: SimpleNamespace(
                cfg=SimpleNamespace(
                    controller=SimpleNamespace(ik_params={"lambda_val": 0.05})
                ),
                _ik_controller=SimpleNamespace(reset=lambda: ik_resets.append(True)),
                _processed_actions=proc_act,
            )
        ),
        recorder_manager=None,
    )

    rt._reset_scene(7)

    assert pos_targets == [[0.1, 0.2, 0.3]]
    assert vel_targets == [[0.0, 0.0, 0.0]]
    assert eff_targets == [[0.0, 0.0, 0.0]]
    assert ik_resets == [True]
    assert proc_act.vals == [0.0, 0.0]
    assert fake_ws_mod._global_world._predicate_state == {}


def test_robolab_catalog_120_specific_and_subtask_reset():
    from robots.robolab.absolute_ik import (
        _read_subtask_score,
        _reset_subtask_tracker,
    )

    catalog = json.loads(
        (
            Path(__file__).resolve().parents[4] / "robots/robolab/task_catalog.json"
        ).read_text()
    )
    assert catalog.get("instruction_tier") == "specific"
    tasks = catalog["tasks"]
    assert len(tasks) == 120
    for name, entry in tasks.items():
        assert entry.get("instruction"), name
        assert entry.get("instruction_default"), name

    # Verify _read_subtask_score & _reset_subtask_tracker on wrapped IsaacLab recorder term
    called_reset = []
    sm0 = SimpleNamespace(get_total_score=lambda: 0.75, subtasks=["s1", "s2"])
    sm1 = SimpleNamespace(get_total_score=lambda: 0.5, subtasks=["s1", "s2"])
    term = SimpleNamespace(
        subtask_state_machines=[sm0, sm1],
        reset=lambda env_ids=None: called_reset.append(list(env_ids)),
        infos=[{"score": 0.75}, {"score": 0.5}],
        _final_infos=[{"score": 0.75}, {"score": 0.5}],
        _last_error_infos=[{"err": 1}, {"err": 2}],
        _last_error_scores=[0.75, 0.5],
    )
    fake_env = SimpleNamespace(
        recorder_manager=SimpleNamespace(_terms={"record_subtask_completion": term})
    )
    assert _read_subtask_score(fake_env, 0) == pytest.approx(0.75)
    _reset_subtask_tracker(fake_env, [0])
    assert called_reset == [[0]]
    assert term.infos[0]["score"] == 0.0 and term.infos[0]["total"] == 2
    assert term.infos[1] == {"score": 0.5}
    assert term._final_infos[0] is None and term._final_infos[1] == {"score": 0.5}
    assert term._last_error_infos[0] is None and term._last_error_infos[1] == {"err": 2}
    assert term._last_error_scores[0] == 0.0 and term._last_error_scores[1] == 0.5


def test_requires_accepted_isaac_terms(monkeypatch):
    monkeypatch.delenv("OMNI_KIT_ACCEPT_EULA", raising=False)
    with pytest.raises(RuntimeError, match="EULA"):
        with open_episode({"task_name": "BananaInBowlTask", "seed": 0}):
            pytest.fail("opened without acceptance")
    monkeypatch.setenv("OMNI_KIT_ACCEPT_EULA", "Y")
    require_isaac_eula()


def test_release_scene_closes_all_resources_on_teardown_error(monkeypatch):
    calls = []
    rt = RoboLabEpisodeRuntime.__new__(RoboLabEpisodeRuntime)
    rt._scene = SimpleNamespace(close=lambda: calls.append("close"))
    rt._scratch = SimpleNamespace(cleanup=lambda: calls.append("scratch"))

    def end_episode(env):
        calls.append("end")
        raise RuntimeError("native cleanup failed")

    monkeypatch.setitem(
        sys.modules,
        "robolab.core.environments.runtime",
        SimpleNamespace(end_episode=end_episode),
    )
    monkeypatch.setitem(
        sys.modules,
        "robolab.core.world.world_state",
        SimpleNamespace(clear_world_cache=lambda: calls.append("world")),
    )
    with pytest.raises(RuntimeError, match="native cleanup failed"):
        rt._release_scene()
    rt._release_scene()
    assert calls == ["end", "close", "world", "scratch"]
