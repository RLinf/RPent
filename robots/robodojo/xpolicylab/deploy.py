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

"""Execute RPent actions inside RoboDojo's official evaluation loop."""

from __future__ import annotations

import hashlib
import json
import time
from contextlib import suppress
from pathlib import Path
from tempfile import mkdtemp
from typing import Any

from rpent.evaluation import write_json_atomic


class PolicyFailure(RuntimeError):
    """The planner or its transport failed without a native task verdict."""


def _policy_call(client: Any, method: str, **kwargs: Any) -> Any:
    try:
        return client.call(func_name=method, **kwargs)
    except Exception as exc:
        raise PolicyFailure(f"{method}: {type(exc).__name__}: {exc}") from exc


def _episode_status(env: Any, ended: bool) -> dict[str, Any]:
    step, limit = int(env.take_action_cnt[0]), int(env.step_lim)
    truncated = ended and step >= limit
    success = bool(env.success[0]) if ended else None
    return {
        "step": step,
        "step_limit": limit,
        "terminated": ended and (bool(success) or not truncated),
        "truncated": truncated,
        **({"success": success} if ended else {}),
    }


def _loaded_scene(env: Any, seed: int, layout: int) -> dict[str, str]:
    manager = env.seed_manager
    if manager.eval_seed != seed or env.current_env_seed_map.get(0) != layout:
        raise RuntimeError(f"Expected native seed {seed}, layout {layout}")
    scene = Path(manager.seed_info[layout]["scene_layout"])
    scene_bytes = scene.read_bytes()
    if env.scene_manager.layout_manager.saved_layouts[0] != json.loads(scene_bytes):
        raise RuntimeError(
            f"Loaded scene differs from the official layout file {scene}"
        )
    return {"file": scene.name, "sha256": hashlib.sha256(scene_bytes).hexdigest()}


def eval_one_episode(TASK_ENV: Any, model_client: Any) -> None:
    """Exchange one episode with the official environment after its reset."""
    env = TASK_ENV
    context = {
        "task": env.task_name,
        "seed": int(env.eval_seed),
        "layout": int(env.env_seeds[0]),
    }
    scene = _loaded_scene(env, context["seed"], context["layout"])
    layout_dir = Path(env.save_dir) / "rpent" / f"layout_{context['layout']}"
    layout_dir.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d-%H:%M:%S")
    output = Path(mkdtemp(prefix=f"{timestamp}_", dir=layout_dir))
    context = {**context, "attempt": output.name}

    def feedback(ended: bool) -> str:
        obs = env.get_obs()
        obs["rpent_episode"] = context
        obs["episode_status"] = _episode_status(env, ended)
        _policy_call(model_client, "update_obs", obs=obs)
        return obs["instruction"]

    try:
        ended = env.is_episode_end()
        instruction = feedback(ended)
        report = _policy_call(model_client, "episode_report")
        deadline = time.monotonic() + report["timeout_s"] + 60
        with (output / "actions.jsonl").open("w") as log:
            while True:
                if time.monotonic() > deadline:
                    raise PolicyFailure("RPent episode wall-clock limit exceeded")
                actions = _policy_call(model_client, "get_action")
                if not actions:
                    report = _policy_call(model_client, "episode_report")
                    if report["status"] in {"completed", "failed"}:
                        break
                    continue
                if len(actions) != 1:
                    raise PolicyFailure(
                        "RPent requires one acknowledged action at a time"
                    )
                action = actions[0]
                if action.get("_rpent_capture") is True:
                    feedback(ended)
                    continue
                if ended:
                    raise PolicyFailure(
                        "Motion requested after the official episode ended"
                    )
                before = int(env.take_action_cnt[0])
                env.take_action(action)
                ended = env.is_episode_end()
                after = int(env.take_action_cnt[0])
                if after != before + 1:
                    raise RuntimeError("Official action counter did not advance by one")
                log.write(
                    json.dumps(
                        {
                            "step_before": before,
                            "step_after": after,
                            "action": {
                                key: [float(x) for x in val]
                                for key, val in action.items()
                            },
                        }
                    )
                    + "\n"
                )
                log.flush()
                feedback(ended)
        write_json_atomic(output / "planner-report.json", report)
        if report["status"] != "completed":
            raise PolicyFailure(report.get("error") or "Planner did not finish")
        if not ended:
            # Preserve the evaluator's final check when the planner finishes early.
            env.success[0] = False
            env.is_episode_end()
        score = 0.0
        if hasattr(env, "get_score"):
            score = float(env.reward_manager.get_score()[0])
        success = bool(env.success[0])
        if success:
            score = 100.0
        write_json_atomic(
            output / "native-result.json",
            {
                **context,
                "scene": scene,
                "instruction": instruction,
                "success": success,
                "score": score,
                "step": int(env.take_action_cnt[0]),
                "step_limit": int(env.step_lim),
            },
        )
        # In single-env evaluation the official writer uses this index on return.
        record = env.success_nums + env.fail_nums
        write_json_atomic(layout_dir / f"record_{record}.json", context)
    except PolicyFailure as exc:
        write_json_atomic(
            output / "infrastructure-error.json", {"error": str(exc), **context}
        )
        with suppress(Exception):
            model_client.call(func_name="abort")
        with suppress(Exception):
            model_client.close()
        with suppress(Exception):
            env.close()
        # Keep failed infrastructure out of the official task denominator.
        raise SystemExit(2) from exc
