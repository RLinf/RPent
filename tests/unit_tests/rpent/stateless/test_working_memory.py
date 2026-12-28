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

"""Unit tests for opt-in working-memory compaction in stateless code policy."""

from __future__ import annotations

import argparse
import io
import json
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image
from pydantic_ai.messages import ModelResponse, TextPart

from rpent.cli.stateless import add_stateless_cli_args, validate_stateless_args
from rpent.stateless.backends import ApiStatelessBackend
from rpent.stateless.contracts import StatelessLimits, TurnImage
from rpent.stateless.feedback_layout import FULL_FEEDBACK_LAYOUT, restore_full_feedback
from rpent.stateless.history import build_fitted_turn_context
from rpent.stateless.loop import StatelessCodeLoop
from rpent.stateless.working_memory import (
    VISUAL_DIFF_SYSTEM_PROMPT,
    WorkingMemoryManager,
    estimate_window_chars,
    resolve_working_memory_mode,
    resolve_working_memory_thresholds,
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
    assert robot_appears_holding(
        {
            "robot": {
                "contact": {"available": False},
                "gripper_target_m": [0.0, 0.0],
                "gripper_qpos_m": [0.02, -0.02],
            }
        }
    )
    assert robot_appears_holding(
        {
            "robot": {
                "contact": {"available": False},
                "gripper_qpos_m": [],
                "gripper_joint_positions_rad": [0.16],
            }
        }
    )
    assert robot_appears_holding(
        {
            "robot": {
                "contact": {"available": False},
                "native_gripper_target": 0.0,
                "gripper_qpos_m": [0.02, 0.02],
            }
        }
    )
    assert not robot_appears_holding(
        {
            "robot": {
                "contact": {"available": False},
                "native_gripper_target": 1.0,
                "gripper_qpos_m": [0.04, 0.04],
            }
        }
    )
    assert not robot_appears_holding(
        {
            "robot": {
                "contact": {"available": False},
                "native_gripper_target": 0.0,
                "gripper_qpos_m": [0.001, 0.001],
            }
        }
    )
    assert robot_appears_holding(
        {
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
    )
    assert not robot_appears_holding(
        {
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
    )


def test_summarize_epoch_facts_transport_and_bimanual_arm_selection() -> None:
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
        records, epoch_index=1, start_cell=0, end_cell=1
    )
    assert summary["outcome"] == "moved_and_released_without_completion"
    assert summary["cells"] == [1, 1]
    assert summary["targets_tried"] == ["red mug"]
    assert stats["successful_transports"] == 1
    assert stats["moved_and_released"] == 1
    assert "OBJECTIVE PHYSICAL LEDGER" in digest

    bimanual = [
        _cell(
            1,
            [
                {
                    "tool": "move_pose",
                    "arguments": {"arm": "right", "target": {"query": "cup"}},
                    "result": {
                        "result": {"status": "completed"},
                        "state": {
                            "robot": {
                                "arms": {
                                    "left": {
                                        "eef_position_world_m": [0.0, 0.0, 0.5],
                                        "gripper_qpos_m": [0.04, -0.04],
                                    },
                                    "right": {
                                        "eef_position_world_m": [0.9, 0.8, 0.7],
                                        "gripper_qpos_m": [0.03, -0.03],
                                    },
                                }
                            }
                        },
                    },
                }
            ],
        )
    ]
    _, _, bi_digest = summarize_epoch_facts(
        bimanual, epoch_index=1, start_cell=0, end_cell=1
    )
    assert "eef=[0.90,0.80,0.70]" in bi_digest
    assert "q=0.030" in bi_digest


def test_working_memory_defer_holding_hybrid_compaction_and_cancel(
    tmp_path: Path,
) -> None:
    seen_user_texts: list[str] = []

    def _summarizer(**kwargs: Any) -> tuple[str | None, str | None]:
        seen_user_texts.append(kwargs["user_text"])
        if len(seen_user_texts) == 1:
            return (
                "BEFORE_VS_AFTER: Pumpkin lifted slightly.\n"
                "EXCLUDED_CANDIDATES: Left edge grasp slipped.\n"
                "UNTRIED_IN_SCENE: Center stem grasp.",
                None,
            )
        return None, "simulated_failure"

    wm = WorkingMemoryManager(
        benchmark="vlabench",
        task="Put the pumpkin in the blue bin.",
        mode="hybrid",
        soft_cells=2,
        hard_cells=3,
        output_dir=tmp_path,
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
        cell_records=records,
        obs_state=holding_state,
        turn_images=imgs,
        summarizer=_summarizer,
    )
    assert wm.epoch == 0 and wm.anchor == 0

    # Pre-set stop_event aborts cleanly without mutating state or writing audit files.
    stop_ev = threading.Event()
    stop_ev.set()
    records.append(_cell(3, []))
    assert not wm.maybe_compact(
        cell_records=records,
        obs_state=holding_state,
        turn_images=imgs,
        summarizer=_summarizer,
        stop_event=stop_ev,
    )
    assert wm.epoch == 0 and wm.anchor == 0
    assert not (tmp_path / "compactions").exists()

    # Hard threshold at 3 cells compacts even while holding.
    assert wm.maybe_compact(
        cell_records=records,
        obs_state=holding_state,
        turn_images=imgs,
        summarizer=_summarizer,
    )
    assert wm.epoch == 1 and wm.anchor == 3
    assert "Cumulative prior epochs:" not in seen_user_texts[0]
    audit1 = json.loads((tmp_path / "compactions" / "epoch_01.json").read_text())
    assert audit1["epoch"] == audit1["epoch_summary"]["epoch"] == 1
    assert audit1["compacted_cells"] == [1, 3]
    payload = wm.prior_attempts_payload()
    assert payload is not None
    assert "BEFORE_VS_AFTER:" in payload["visual_diff_summary"]

    # Lossless full_feedback layout round-trips prior_attempts cleanly.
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
    assert restore_full_feedback(rendered)["prior_attempts"] == payload

    # Second compaction receives prior epochs and clears stale visual summary on error.
    idle = {"robot": {"contact": {"available": False}}}
    records.extend([_cell(4, []), _cell(5, [])])
    assert wm.maybe_compact(
        cell_records=records,
        obs_state=idle,
        turn_images=imgs,
        summarizer=_summarizer,
    )
    assert "Cumulative prior epochs:" in seen_user_texts[1]
    assert wm.visual_diff_summary is None
    audit2 = json.loads((tmp_path / "compactions" / "epoch_02.json").read_text())
    assert audit2["epoch"] == 2
    assert audit2["compacted_cells"] == [4, 5]


def test_sanitizer_and_window_char_estimator() -> None:
    assert (
        "NEVER exclude the task's required target container/destination"
        in VISUAL_DIFF_SYSTEM_PROMPT
    )
    assert sanitize_visual_diff_text("<think>internal reasoning never closed") is None
    assert sanitize_visual_diff_text("```python\nrobo.move_pose()\n```") is None
    cleaned = sanitize_visual_diff_text(
        "<think>ok</think>\nBEFORE_VS_AFTER: Mug moved left.\n"
        "NEW_HYPOTHESIS: Try right side.\n"
        "EXCLUDED_CANDIDATES: Blue mug.\n"
        "UNTRIED_IN_SCENE: Red mug."
    )
    assert cleaned is not None
    assert "NEW_HYPOTHESIS" not in cleaned
    assert "BEFORE_VS_AFTER:" in cleaned

    huge = _cell(1, [])
    huge["state"] = {"blob": "x" * 200_000}
    assert estimate_window_chars([huge]) < 2000


def test_api_backend_summarize_visual_diff_timeout_headers_and_cancel() -> None:
    recorded_settings: list[dict[str, Any]] = []

    class _FakeModel:
        model_name = "openai-chat:gpt-5-mini"

        async def request(self, messages, model_settings, request_params):
            recorded_settings.append(dict(model_settings))
            return ModelResponse(
                parts=[
                    TextPart(
                        content=(
                            "BEFORE_VS_AFTER: Cup moved.\n"
                            "EXCLUDED_CANDIDATES: None.\n"
                            "UNTRIED_IN_SCENE: Right bowl."
                        )
                    )
                ]
            )

    backend = ApiStatelessBackend(
        model=_FakeModel(),
        timeout_s=20.0,
        inference_context=SimpleNamespace(planner=None, supports_session_control=True),
    )
    backend._session_id = "sess_abc"
    try:
        # Zero or negative timeout immediately returns timeout without calling model.
        txt0, err0 = backend.summarize_visual_diff(
            system_prompt="sys", user_text="usr", timeout_s=0.0
        )
        assert txt0 is None and err0 == "timeout"
        assert len(recorded_settings) == 0

        # Valid call caps timeout by self.timeout_s, forwards session header, and avoids forcing temperature.
        txt, err = backend.summarize_visual_diff(
            system_prompt="sys",
            user_text="usr",
            before_png_bytes=_png_bytes((1, 2, 3)),
            after_png_bytes=_png_bytes((4, 5, 6)),
            timeout_s=45.0,
        )
        assert err is None and txt is not None and "BEFORE_VS_AFTER:" in txt
        assert len(recorded_settings) == 1
        assert recorded_settings[0]["timeout"] == 20.0
        assert "temperature" not in recorded_settings[0]
        assert (
            recorded_settings[0]["extra_headers"]["X-RUAInfer-Session-Id"] == "sess_abc"
        )

        # Cancelled backend returns cancelled immediately.
        backend.cancel()
        txt_c, err_c = backend.summarize_visual_diff(
            system_prompt="sys", user_text="usr", timeout_s=10.0
        )
        assert txt_c is None and err_c == "cancelled"
    finally:
        backend.close()


def test_precedence_cli_env_validation_and_history_compaction_range(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert resolve_working_memory_mode(explicit_mode="off") == "off"
    assert resolve_working_memory_mode(explicit_mode="deterministic") == "deterministic"
    assert resolve_working_memory_mode(explicit_mode="hybrid") == "hybrid"
    with pytest.raises(ValueError, match="Unknown working_memory_mode"):
        resolve_working_memory_mode(explicit_mode="v19_hybrid")

    # Precedence: CLI > env > RobotSpec defaults > built-in defaults.
    monkeypatch.setenv("RPENT_WORKING_MEMORY_SOFT_CELLS", "12")
    monkeypatch.setenv("RPENT_WORKING_MEMORY_HARD_CELLS", "16")
    assert resolve_working_memory_thresholds(
        soft_cells=None, hard_cells=None, default_soft_cells=20, default_hard_cells=28
    )[:2] == (12, 16)
    assert resolve_working_memory_thresholds(
        soft_cells=8, hard_cells=6, default_soft_cells=20, default_hard_cells=28
    )[:2] == (8, 8)

    monkeypatch.setenv("RPENT_WORKING_MEMORY_SOFT_CELLS", "0")
    with pytest.raises(ValueError, match="greater than 0"):
        resolve_working_memory_thresholds()
    monkeypatch.delenv("RPENT_WORKING_MEMORY_SOFT_CELLS", raising=False)
    monkeypatch.delenv("RPENT_WORKING_MEMORY_HARD_CELLS", raising=False)

    # CLI validation rejects RPENT_WORKING_MEMORY_MODE=hybrid on codex and rejects flags on non-stateless.
    parser = argparse.ArgumentParser()
    add_stateless_cli_args(parser)
    monkeypatch.setenv("RPENT_WORKING_MEMORY_MODE", "hybrid")
    ns_codex = parser.parse_args(["--stateless-backend", "codex"])
    ns_codex.planner = "stateless"
    ns_codex.policy_mode = "code"
    ns_codex.model = None
    ns_codex.base_url = None
    with pytest.raises(ValueError, match="requires --stateless-backend api"):
        validate_stateless_args(ns_codex)
    monkeypatch.delenv("RPENT_WORKING_MEMORY_MODE", raising=False)

    ns_api_planner = parser.parse_args(["--working-memory-mode", "deterministic"])
    ns_api_planner.planner = "api"
    with pytest.raises(ValueError, match="requires --planner stateless"):
        validate_stateless_args(ns_api_planner)

    # StatelessCodeLoop.__init__ rejects hybrid on a backend without summarize_visual_diff
    # and rejects unknown profile keys up front.
    fake_backend = SimpleNamespace(transport_name="codex")
    with pytest.raises(ValueError, match="summarize_visual_diff"):
        StatelessCodeLoop(
            backend=fake_backend, output_dir=tmp_path, working_memory_mode="hybrid"
        )
    with pytest.raises(ValueError, match="Unknown working_memory_profile keys"):
        StatelessCodeLoop(
            backend=fake_backend,
            output_dir=tmp_path,
            working_memory_mode="deterministic",
            working_memory_profile={"soft_cell": 10},
        )

    # Token-budget trimming past working_memory_anchor produces compacted_history strictly for cells > anchor.
    records = [_cell(i, []) for i in range(1, 7)]
    for rec in records:
        rec["code"] = f"x = '{rec['cell_id']}' + '" + ("a" * 3000) + "'"
    prior = {
        "epochs": [
            {"epoch": 1, "cells": [1, 2], "outcome": "no_movable_grasp_achieved"}
        ]
    }
    ctx, _, _ = build_fitted_turn_context(
        state={"robot": {}, "observation_id": "obs_6"},
        limits=StatelessLimits(max_cells=60),
        namespace_epoch=1,
        cell_records=records,
        target_input_tokens=1500,
        full_feedback_layout=FULL_FEEDBACK_LAYOUT,
        min_omitted_cells=2,
        prior_attempts=prior,
        working_memory_anchor=2,
    )
    assert ctx["prior_attempts"] == prior
    assert "compacted_history" in ctx
    ch = ctx["compacted_history"]
    assert ch["omitted_cell_range"][0] > 2
    recent_cells = {entry["cell"] for entry in ch.get("recent_omitted", [])}
    assert recent_cells.isdisjoint({1, 2})
    # Actual omitted count used for monotonic compaction_start_idx exceeds anchor.
    total_omitted = len(records) - len(ctx.get("session_history") or ())
    assert total_omitted > 2


def test_single_arm_telemetry_less_call_preserves_hold_and_no_images_skips_summarizer(
    tmp_path: Path,
) -> None:
    # 1) Single-arm grasp -> lift -> telemetry-less call -> release must preserve hold state.
    bilateral_robot = {
        "eef_position_world_m": [0.1, 0.2, 0.10],
        "contact": {
            "available": True,
            "contacts": {
                "left": [{"token": "obj_tok"}],
                "right": [{"token": "obj_tok"}],
            },
        },
    }
    lifted_robot = {
        **bilateral_robot,
        "eef_position_world_m": [0.1, 0.2, 0.25],
    }
    released_robot = {
        "eef_position_world_m": [0.1, 0.2, 0.25],
        "contact": {"available": True, "contacts": {"left": [], "right": []}},
    }
    records = [
        _cell(
            1,
            [
                {
                    "act": {"primitive": "set_gripper", "gripper": 1.0},
                    "result": {"result": {"robot": bilateral_robot, "status": "ok"}},
                },
                {
                    "act": {"primitive": "move_delta", "dxyz": [0.0, 0.0, 0.15]},
                    "result": {"result": {"robot": lifted_robot, "status": "ok"}},
                },
                # Receipt omitting robot telemetry (e.g., error or ground() call).
                {
                    "act": {"primitive": "ground", "query": "cup"},
                    "result": {"status": "localization_failed"},
                },
                {
                    "act": {"primitive": "set_gripper", "gripper": -1.0},
                    "result": {"result": {"robot": released_robot, "status": "ok"}},
                },
            ],
        )
    ]
    summary, stats, _digest = summarize_epoch_facts(
        records, epoch_index=1, start_cell=0, end_cell=1
    )
    assert stats["successful_transports"] == 1
    assert stats["moved_and_released"] == 1
    assert summary["outcome"] == "moved_and_released_without_completion"

    # 2) Hybrid compaction with no turn_images skips summarizer with visual_error="no_images".
    wm = WorkingMemoryManager(
        mode="hybrid",
        task="test no images",
        soft_cells=1,
        hard_cells=1,
        output_dir=tmp_path,
    )
    summarizer_calls = {"n": 0}

    def _forbid_summarizer(**_kw: Any) -> tuple[str | None, str | None]:
        summarizer_calls["n"] += 1
        return "BEFORE_VS_AFTER: hallucinated.", None

    compacted = wm.maybe_compact(
        cell_records=[_cell(1, [])],
        obs_state={"robot": {"contact": {"available": False}}},
        turn_images=[],
        summarizer=_forbid_summarizer,
    )
    assert compacted is True
    assert summarizer_calls["n"] == 0
    assert wm.visual_diff_summary is None
    audit = json.loads((tmp_path / "compactions" / "epoch_01.json").read_text())
    assert audit["visual_error"] == "no_images"

    # 3) ApiStatelessBackend.summarize_visual_diff returns no_images early when after_png_bytes is None or no_images=True.
    model_calls = {"n": 0}

    class _CountingModel:
        model_name = "openai-chat:gpt-5-mini"

        async def request(self, messages, model_settings, request_params):
            model_calls["n"] += 1
            return ModelResponse(parts=[TextPart(content="BEFORE_VS_AFTER: nope.")])

    backend_img = ApiStatelessBackend(model=_CountingModel(), timeout_s=20.0)
    backend_no_img = ApiStatelessBackend(
        model=_CountingModel(), timeout_s=20.0, no_images=True
    )
    try:
        assert backend_img.summarize_visual_diff(
            system_prompt="sys", user_text="usr", after_png_bytes=None, timeout_s=10.0
        ) == (None, "no_images")
        assert backend_no_img.summarize_visual_diff(
            system_prompt="sys",
            user_text="usr",
            after_png_bytes=_png_bytes((1, 2, 3)),
            timeout_s=10.0,
        ) == (None, "no_images")
        assert model_calls["n"] == 0
    finally:
        backend_img.close()
        backend_no_img.close()


def test_cancel_during_working_memory_compaction_sets_cancelled_stop_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rpent.code_policy.toolkit import CodePolicyTools
    from rpent.dashboard.events import NullDashboardEventSink
    from rpent.session import EnvState
    from rpent.tools import Toolkit, ToolResult, tool
    from rpent.utils import logging as logging_module

    logging_module.init_output_dir(tmp_path / "run_out")

    class _MinToolkit(Toolkit):
        def __init__(self, root: Path) -> None:
            super().__init__(
                dashboard_events=NullDashboardEventSink(),
                state=EnvState(root),
                memory=None,
            )
            self.add_tools((self.observe, self.data_state))

        @tool(readonly=True)
        def observe(self) -> ToolResult:
            return ToolResult(
                data={
                    "state": {
                        "robot": {"contact": {"available": False}},
                        "observation_id": "obs_1",
                    },
                    "images": [
                        {
                            "camera": "agentview",
                            "observation_id": "obs_1",
                            "width": 64,
                            "height": 64,
                        }
                    ],
                },
                images=[_png_bytes((10, 20, 30))],
            )

        @tool(readonly=True)
        def data_state(self) -> ToolResult:
            return ToolResult(
                data={
                    "robot": {"contact": {"available": False}},
                    "observation_id": "obs_1",
                }
            )

    class _NoSubmitBackend:
        transport_name = "api"
        model_name = "fake-model"

        def summarize_visual_diff(self, **_kw: Any) -> tuple[str | None, str | None]:
            return None, "cancelled"

        def submit_turn(self, **_kw: Any) -> Any:
            raise AssertionError("submit_turn must not run after compaction cancel")

        def cancel(self) -> None:
            return None

    def _cancel_on_compact(self: Any, **kw: Any) -> bool:
        ev = kw.get("stop_event")
        assert ev is not None
        ev.set()
        return False

    monkeypatch.setattr(WorkingMemoryManager, "maybe_compact", _cancel_on_compact)

    out_dir = tmp_path / "loop_cancel"
    loop = StatelessCodeLoop(
        backend=_NoSubmitBackend(),
        output_dir=out_dir,
        max_cells=5,
        working_memory_mode="hybrid",
        working_memory_soft_cells=1,
        working_memory_hard_cells=1,
    )
    tk = _MinToolkit(tmp_path / "state")
    code_tk = CodePolicyTools(tk, output_dir=tmp_path / "code_state")
    try:
        res = loop.solve(
            system_prompt="sys",
            user_message="task",
            toolkit=code_tk,
            max_turns=5,
        )
    finally:
        code_tk.close()
    assert res.stats["stop_reason"] == "cancelled"
    assert res.stats["turns_used"] == 0
    assert not (out_dir / "turn_0001.json").exists()
