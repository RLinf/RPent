# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for RoboDojo XPolicyLab official episode deployment wrapper."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from robots.robodojo.xpolicylab.deploy import eval_one_episode

from .conftest import make_episode_observation


@pytest.mark.parametrize(
    "failure",
    [
        None,
        "native_success_at_limit",
        "native_failure_at_limit",
        "planner",
        "rpc",
        "physx",
    ],
)
def test_official_finish_score_and_infrastructure_separation(tmp_path, failure):
    class Reward:
        def get_score(self):
            return [25.0]

    class PhysXFatalError(Exception):
        pass

    fault = PhysXFatalError("native PhysX failure")
    scene_path = tmp_path / "stack_blocks_7.json"
    scene_path.write_text("{}")

    class Env:
        task_name = "stack_blocks"
        eval_seed = 1
        env_seeds = [7]
        success_nums = 2
        fail_nums = 3
        save_dir = tmp_path
        seed_manager = SimpleNamespace(
            eval_seed=1, seed_info={7: {"scene_layout": str(scene_path)}}
        )
        current_env_seed_map = {0: 7}
        scene_manager = SimpleNamespace(
            layout_manager=SimpleNamespace(saved_layouts=[{}])
        )
        step_lim = 100
        at_limit = failure in {"native_success_at_limit", "native_failure_at_limit"}
        take_action_cnt = [step_lim if at_limit else 0]
        success = [failure != "native_failure_at_limit"]
        reward_manager = Reward()
        closed = False

        def is_episode_end(self):
            return self.at_limit or not self.success[0]

        def get_obs(self):
            if failure == "physx":
                raise fault
            return make_episode_observation()

        def get_score(self):
            raise AssertionError(
                "Scoring rules were already registered before the episode"
            )

        def close(self):
            self.closed = True

    class Client:
        closed = False
        aborted = False

        def call(self, func_name, **kw):
            if func_name == "get_action":
                if failure == "rpc":
                    raise ConnectionError("connection lost")
                return []
            if func_name == "abort":
                self.aborted = True
            if func_name == "episode_report":
                return {
                    "status": "failed" if failure == "planner" else "completed",
                    "timeout_s": 4800,
                    "error": "planner failed" if failure == "planner" else None,
                }
            if func_name == "update_obs":
                if env.at_limit:
                    status = kw["obs"]["episode_status"]
                    assert (
                        status["truncated"] and status["terminated"] is env.success[0]
                    )
                episode = kw["obs"]["rpent_episode"]
                assert episode["task"] == "stack_blocks"
                assert (episode["seed"], episode["layout"]) == (1, 7)
                assert (layout_dir / episode["attempt"]).is_dir()

        def close(self):
            self.closed = True

    env, client = Env(), Client()
    layout_dir = tmp_path / "rpent/layout_7"
    if failure == "physx":
        with pytest.raises(PhysXFatalError) as exc:
            eval_one_episode(env, client)
        assert exc.value is fault
        assert not client.aborted and not env.closed and not client.closed
        (output,) = layout_dir.iterdir()
        assert not (output / "infrastructure-error.json").exists()
    elif failure in {"planner", "rpc"}:
        with pytest.raises(SystemExit) as exc:
            eval_one_episode(env, client)
        assert exc.value.code == 2
        assert client.aborted and env.closed and client.closed
        (output,) = layout_dir.iterdir()
        assert not (output / "native-result.json").exists()
        assert (output / "infrastructure-error.json").exists()
    else:
        eval_one_episode(env, client)
        selected = json.loads((layout_dir / "record_5.json").read_text())
        output = layout_dir / selected["attempt"]
        result = json.loads((output / "native-result.json").read_text())
        success = failure == "native_success_at_limit"
        assert result["success"] is success
        assert result["score"] == (100 if success else 25)
        assert result["layout"] == 7
