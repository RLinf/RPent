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

"""Unit tests for cross-benchmark hybrid working-memory compaction."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

from PIL import Image

from rpent.stateless.contracts import StatelessLimits, TurnImage
from rpent.stateless.feedback_layout import FULL_FEEDBACK_LAYOUT, restore_full_feedback
from rpent.stateless.history import build_fitted_turn_context
from rpent.stateless.working_memory import (
    VISUAL_DIFF_SYSTEM_PROMPT,
    WorkingMemoryManager,
    estimate_window_chars,
    robot_appears_holding,
    sanitize_visual_diff_text,
    summarize_epoch_facts,
)


def _png_bytes(color: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color).save(buf, format="PNG")
    return buf.getvalue()


def _cell(idx: int, calls: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "cell_id": f"cell_{idx:03d}",
        "cell": idx,
        "planner_turn": idx,
        "code": f"robo.move_pose(target={{'query': 'item {idx}'}})",
        "exception": None,
        "interrupted": False,
        "timed_out": False,
        "namespace_reset": False,
        "stop_reason": "cell_complete",
        "primitive_call_count": len(calls),
        "elapsed_s": 0.1,
        "calls": calls,
    }


def test_robot_appears_holding_covers_pad_parallel_and_revolute() -> None:
    # Bilateral pad contact
    assert robot_appears_holding(
        {
            "robot": {
                "contact": {
                    "available": True,
                    "contacts": {
                        "left": [{"token": "tok1"}],
                        "right": [{"token": "tok1"}],
                    },
                }
            }
        }
    )
    # Parallel jaw width fallback when pad sensor unavailable
    assert robot_appears_holding(
        {
            "robot": {
                "contact": {"available": False},
                "gripper_target_m": [0.0, 0.0],
                "gripper_qpos_m": [0.02, 0.02],
            }
        }
    )
    # Revolute gripper fallback (e.g. Robotiq 2F-85)
    assert robot_appears_holding(
        {
            "robot": {
                "contact": {"available": False},
                "gripper_qpos_m": [],
                "gripper_joint_positions_rad": [0.16],
            }
        }
    )
    assert not robot_appears_holding(
        {
            "robot": {
                "contact": {"available": False},
                "gripper_qpos_m": [],
                "gripper_joint_positions_rad": [0.0],
            }
        }
    )
    assert not robot_appears_holding(
        {
            "robot": {
                "contact": {"available": False},
                "gripper_qpos_m": [],
                "gripper_joint_positions_rad": [0.785],
            }
        }
    )


def test_summarize_epoch_facts_supports_rpent_call_records() -> None:
    records = [
        _cell(
            1,
            [
                {
                    "tool": "move_pose",
                    "arguments": {"target": {"query": "red mug"}, "gripper": "hold"},
                    "result": {
                        "result": {"status": "completed"},
                        "state": {
                            "robot": {
                                "eef_position_world_m": [0.1, 0.0, 0.80],
                                "contact": {
                                    "available": True,
                                    "contacts": {
                                        "left": [{"token": "t1"}],
                                        "right": [{"token": "t1"}],
                                    },
                                },
                            }
                        },
                    },
                },
                {
                    "tool": "move_delta",
                    "arguments": {"dxyz": [0.0, 0.0, 0.12], "gripper": "hold"},
                    "result": {
                        "result": {"status": "completed"},
                        "state": {
                            "robot": {
                                "eef_position_world_m": [0.1, 0.0, 0.92],
                                "contact": {
                                    "available": True,
                                    "contacts": {
                                        "left": [{"token": "t1"}],
                                        "right": [{"token": "t1"}],
                                    },
                                },
                            }
                        },
                    },
                },
                {
                    "tool": "set_gripper",
                    "arguments": {"gripper": -1.0, "steps": 10},
                    "result": {
                        "result": {"status": "completed"},
                        "state": {
                            "robot": {
                                "eef_position_world_m": [0.1, 0.0, 0.92],
                                "contact": {
                                    "available": True,
                                    "contacts": {"left": [], "right": []},
                                },
                            }
                        },
                    },
                },
            ],
        )
    ]
    summary, stats, digest = summarize_epoch_facts(
        records, epoch_index=0, start_cell=0, end_cell=1
    )
    assert summary["outcome"] == "moved_and_released_without_completion"
    assert summary["targets_tried"] == ["red mug"]
    assert stats["successful_transports"] == 1
    assert stats["moved_and_released"] == 1
    assert "OBJECTIVE PHYSICAL LEDGER" in digest


def test_working_memory_defer_when_holding_and_hybrid_compaction(
    tmp_path: Path, monkeypatch
) -> None:
    wm = WorkingMemoryManager(
        benchmark="vlabench",
        task="Put the pumpkin in the blue bin.",
        mode="v19_hybrid",
        soft_cells=2,
        hard_cells=3,
        output_dir=tmp_path,
    )
    monkeypatch.setattr(
        "rpent.stateless.working_memory.request_visual_diff_compaction",
        lambda **_kw: (
            "BEFORE_VS_AFTER: Pumpkin lifted slightly.\n"
            "EXCLUDED_CANDIDATES: Left edge grasp slipped.\n"
            "UNTRIED_IN_SCENE: Center stem grasp.",
            None,
        ),
    )
    imgs = [
        TurnImage(
            label="Current camera: agentview",
            png_bytes=_png_bytes((20, 40, 60)),
            meta={"camera": "agentview"},
        )
    ]
    wm.maybe_capture_epoch_start(imgs)

    records = [_cell(1, []), _cell(2, [])]
    holding_state = {
        "robot": {
            "contact": {"available": False},
            "gripper_qpos_m": [],
            "gripper_joint_positions_rad": [0.15],
        }
    }
    # Soft threshold hit at 2 cells, but deferred while holding.
    assert not wm.maybe_compact(
        cell_records=records, obs_state=holding_state, turn_images=imgs
    )
    assert wm.epoch == 0 and wm.anchor == 0

    # Hard threshold at 3 cells compacts even if still holding.
    records.append(_cell(3, []))
    assert wm.maybe_compact(
        cell_records=records,
        obs_state=holding_state,
        turn_images=imgs,
        base_url="http://127.0.0.1:8000/v1",
        api_key="EMPTY",
        model="Qwen3.8-27B",
    )
    assert wm.epoch == 1 and wm.anchor == 3
    payload = wm.prior_attempts_payload()
    assert payload is not None
    assert len(payload["epochs"]) == 1
    assert "BEFORE_VS_AFTER:" in payload["visual_diff_summary"]
    assert (tmp_path / "compactions" / "epoch_01.json").is_file()

    # build_fitted_turn_context preserves lossless full_feedback layout with prior_attempts.
    ctx, rendered, _ = build_fitted_turn_context(
        state={"robot": {}, "observation_id": "obs_3"},
        limits=StatelessLimits(max_cells=60),
        namespace_epoch=1,
        cell_records=records,
        target_input_tokens=300_000,
        full_feedback_layout=FULL_FEEDBACK_LAYOUT,
        min_omitted_cells=wm.anchor,
        prior_attempts=payload,
        working_memory_anchor=wm.anchor,
    )
    assert ctx["prior_attempts"] == payload
    assert "compacted_history" not in ctx
    assert ctx["session_history"] == []
    restored = restore_full_feedback(rendered)
    assert restored["prior_attempts"] == payload


def test_estimate_window_chars_ignores_huge_raw_state_blobs() -> None:
    huge = _cell(1, [])
    huge["state"] = {"blob": "x" * 200_000}
    assert estimate_window_chars([huge]) < 2000


def test_visual_diff_prompt_guards_destination_containers_and_sanitizer() -> None:
    assert "NEVER exclude the task's required target container/destination" in VISUAL_DIFF_SYSTEM_PROMPT
    assert "NEVER exclude any object whose appearance or label matches the specific target" in VISUAL_DIFF_SYSTEM_PROMPT
    assert sanitize_visual_diff_text("```python\nrobo.move_pose()\n```") is None
    cleaned = sanitize_visual_diff_text(
        "BEFORE_VS_AFTER: Mug moved left.\n"
        "NEW_HYPOTHESIS: Try right side.\n"
        "EXCLUDED_CANDIDATES: Blue mug.\n"
        "UNTRIED_IN_SCENE: Red mug."
    )
    assert cleaned is not None
    assert "NEW_HYPOTHESIS" not in cleaned
    assert "BEFORE_VS_AFTER:" in cleaned
    assert json.dumps({"s": cleaned})


def test_unilateral_high_force_pad_contact_defers_holding_compaction() -> None:
    thin_card_state = {
        "robot": {
            "contact": {
                "available": True,
                "contacts": {
                    "left": [],
                    "right": [{"token": "card_tok", "normal_force_n": 2.9}],
                },
            }
        }
    }
    assert robot_appears_holding(thin_card_state)
    noise_only_state = {
        "robot": {
            "contact": {
                "available": True,
                "contacts": {
                    "left": [],
                    "right": [{"token": "card_tok", "normal_force_n": 0.2}],
                },
            }
        }
    }
    assert not robot_appears_holding(noise_only_state)


def test_visual_diff_compaction_retries_once_on_timeout(monkeypatch) -> None:
    from rpent.stateless import working_memory as wm_mod

    calls = {"n": 0, "timeouts": []}

    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "content": (
                                    "BEFORE_VS_AFTER: Card shifted slightly.\n"
                                    "EXCLUDED_CANDIDATES: None.\n"
                                    "UNTRIED_IN_SCENE: Ace of hearts on table."
                                )
                            }
                        }
                    ]
                }
            ).encode()

    def _fake_urlopen(req, timeout=None):
        calls["n"] += 1
        calls["timeouts"].append(timeout)
        if calls["n"] == 1:
            raise TimeoutError("timed out")
        return _FakeResp()

    monkeypatch.setattr(wm_mod, "urlopen", _fake_urlopen)
    text, err = wm_mod.request_visual_diff_compaction(
        base_url="http://127.0.0.1:8000/v1",
        api_key="EMPTY",
        model="Qwen3.8-27B",
        task="Pick ace of hearts",
        benchmark="vlabench",
        epoch_digest="digest",
    )
    assert err is None
    assert text is not None and "BEFORE_VS_AFTER:" in text
    assert calls["n"] == 2
    assert calls["timeouts"] == [90.0, 90.0]
