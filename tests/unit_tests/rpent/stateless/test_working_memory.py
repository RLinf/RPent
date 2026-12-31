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
from collections.abc import Callable, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image
from pydantic_ai.messages import ModelResponse, TextPart

from rpent.cli.stateless import add_stateless_cli_args, validate_stateless_args
from rpent.code_policy.toolkit import CodePolicyTools
from rpent.dashboard.events import NullDashboardEventSink
from rpent.prompt.stateless_code import (
    WORKING_MEMORY_COMPACTION_GUIDANCE,
    append_working_memory_guidance,
)
from rpent.session import EnvState
from rpent.stateless.backends import ApiStatelessBackend
from rpent.stateless.contracts import BackendTurnResult, StatelessLimits, TurnImage
from rpent.stateless.feedback_layout import FULL_FEEDBACK_LAYOUT, restore_full_feedback
from rpent.stateless.history import build_fitted_turn_context
from rpent.stateless.loop import StatelessCodeLoop
from rpent.stateless.working_memory import (
    VISUAL_DIFF_SYSTEM_PROMPT,
    WorkingMemoryManager,
    WorkingMemoryProfile,
    classify_gripper_command,
    coerce_working_memory_profile,
    detect_manipulation_holding,
    estimate_window_tokens,
    prior_attempts_guidance,
    resolve_working_memory_config,
    resolve_working_memory_mode,
    sanitize_visual_diff_text,
    summarize_epoch_facts,
)
from rpent.tools import Toolkit, ToolResult, tool
from rpent.utils import logging as logging_module


def _png_bytes(color: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color).save(buf, format="PNG")
    return buf.getvalue()


def _cell(
    idx: int,
    calls: list[dict[str, Any]],
    *,
    exception: dict[str, Any] | None = None,
    observer_alerts: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "cell_id": f"cell_{idx:03d}",
        "cell": idx,
        "planner_turn": idx,
        "code": f"robo.move_pose(target={{'query': 'item {idx}'}})",
        "exception": exception,
        "interrupted": False,
        "timed_out": False,
        "namespace_reset": False,
        "stop_reason": "cell_complete",
        "primitive_call_count": len(calls),
        "elapsed_s": 0.1,
        "calls": calls,
    }
    if observer_alerts:
        rec["observer_alerts"] = observer_alerts
    return rec


def test_detect_manipulation_holding_tri_state_across_robot_schemas() -> None:
    # Confirmed holding: bilateral contact, strong unilateral contact, closed parallel-jaw on object.
    assert (
        detect_manipulation_holding(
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
        is True
    )
    assert (
        detect_manipulation_holding(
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
        is True
    )
    assert (
        detect_manipulation_holding(
            {
                "robot": {
                    "contact": {"available": False},
                    "gripper_target_m": [0.0, 0.0],
                    "gripper_qpos_m": [0.02, -0.02],
                }
            }
        )
        is True
    )
    assert (
        detect_manipulation_holding(
            {
                "robot": {
                    "contact": {"available": False},
                    "native_gripper_target": 0.0,
                    "gripper_qpos_m": [0.02, 0.02],
                }
            }
        )
        is True
    )

    # Confirmed NOT holding: open target, closed empty parallel-jaw, low contact with available=True, Franka open.
    assert (
        detect_manipulation_holding(
            {
                "robot": {
                    "contact": {"available": False},
                    "native_gripper_target": 1.0,
                    "gripper_qpos_m": [0.04, 0.04],
                }
            }
        )
        is False
    )
    assert (
        detect_manipulation_holding(
            {
                "robot": {
                    "contact": {"available": False},
                    "native_gripper_target": 0.0,
                    "gripper_qpos_m": [0.001, 0.001],
                }
            }
        )
        is False
    )
    assert (
        detect_manipulation_holding(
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
        is False
    )
    assert detect_manipulation_holding({"robot": {"gripper_open": True}}) is False

    # Unknown (None): RoboPaint (gripper_available=False), RoboColiseum (contact unavailable + custom joint),
    # Franka closed without contact/width, or missing robot telemetry.
    assert (
        detect_manipulation_holding(
            {"robot": {"gripper_available": False, "tool": "flat"}}
        )
        is None
    )
    assert (
        detect_manipulation_holding(
            {
                "robot": {
                    "arms": {
                        "left": {
                            "gripper_joint_rad": 0.3,
                            "contact": {"available": False},
                        },
                        "right": {
                            "gripper_joint_rad": 0.2,
                            "contact": {"available": False},
                        },
                    }
                }
            }
        )
        is None
    )
    assert detect_manipulation_holding({"robot": {"gripper_open": False}}) is None
    assert detect_manipulation_holding({"robot": {}}) is None


def test_classify_gripper_command_handles_continuous_floats_and_franka_args() -> None:
    assert classify_gripper_command({"gripper": 1.0}) == "close"
    assert classify_gripper_command({"gripper": 0.8}) == "close"
    assert classify_gripper_command({"gripper": 0.15}) == "close"
    assert classify_gripper_command({"gripper": -1.0}) == "open"
    assert classify_gripper_command({"gripper": -0.8}) == "open"
    assert classify_gripper_command({"gripper": 0.0}) is None
    assert classify_gripper_command({"gripper": "hold"}) is None
    assert classify_gripper_command({"gripper": "close"}) == "close"
    assert classify_gripper_command({"gripper": "open"}) == "open"
    # Franka set_gripper(open=bool, mode="open"|"close")
    assert classify_gripper_command({"open": True}) == "open"
    assert classify_gripper_command({"open": False}) == "close"
    assert classify_gripper_command({"mode": "close"}) == "close"
    assert classify_gripper_command({"mode": "open"}) == "open"
    assert classify_gripper_command({"xyz": [0.1, 0.2, 0.3]}) is None


def test_summarize_epoch_facts_partial_float_franka_and_non_grasping_robots() -> None:
    # 1) Partial float gripper commands (0.8 / -0.8) count as close and release-after-transport.
    held_robot = {
        "eef_position_world_m": [0.1, 0.0, 0.80],
        "contact": {
            "available": True,
            "contacts": {"left": [{"token": "t1"}], "right": [{"token": "t1"}]},
        },
    }
    lifted_robot = {**held_robot, "eef_position_world_m": [0.1, 0.0, 0.92]}
    released_robot = {
        "eef_position_world_m": [0.1, 0.0, 0.92],
        "contact": {"available": True, "contacts": {"left": [], "right": []}},
    }
    records = [
        _cell(
            1,
            [
                {
                    "tool": "set_gripper",
                    "arguments": {"gripper": 0.8, "steps": 10},
                    "result": {
                        "result": {"status": "completed"},
                        "state": {"robot": held_robot},
                    },
                },
                {
                    "tool": "move_delta",
                    "arguments": {"dxyz": [0.0, 0.0, 0.12], "gripper": "hold"},
                    "result": {
                        "result": {"status": "completed"},
                        "state": {"robot": lifted_robot},
                    },
                },
                {
                    "tool": "set_gripper",
                    "arguments": {"gripper": -0.8, "steps": 10},
                    "result": {
                        "result": {"status": "completed"},
                        "state": {"robot": released_robot},
                    },
                },
            ],
        )
    ]
    summary, stats, digest = summarize_epoch_facts(
        records, epoch_index=1, start_cell=0, end_cell=1
    )
    assert summary["outcome"] == "moved_and_released_without_completion"
    assert summary["stats"]["close_attempts"] == 1
    assert summary["stats"]["transports"] == 1
    assert summary["stats"]["releases"] == 1
    assert stats["close_attempts"] == 1
    assert stats["moved_and_released"] == 1
    assert "OBJECTIVE PHYSICAL LEDGER" in digest

    # 2) Franka open/mode calls increment close_attempts and avoid false no_movable_grasp_achieved
    # when grasp telemetry is unknown while closed.
    franka_records = [
        _cell(
            1,
            [
                {
                    "tool": "set_gripper",
                    "arguments": {"mode": "close"},
                    "result": {
                        "result": {"status": "completed"},
                        "state": {
                            "robot": {
                                "eef_position_world_m": [0.3, 0.0, 0.2],
                                "gripper_open": False,
                            }
                        },
                    },
                },
                {
                    "tool": "set_gripper",
                    "arguments": {"open": True},
                    "result": {
                        "result": {"status": "completed"},
                        "state": {
                            "robot": {
                                "eef_position_world_m": [0.3, 0.0, 0.3],
                                "gripper_open": True,
                            }
                        },
                    },
                },
            ],
        )
    ]
    franka_summary, franka_stats, _ = summarize_epoch_facts(
        franka_records, epoch_index=1, start_cell=0, end_cell=1
    )
    assert franka_stats["close_attempts"] == 1
    assert franka_stats["open_attempts"] == 1
    assert franka_stats["grasp_telemetry_available"] is False
    assert franka_summary["outcome"] == "actions_attempted_without_completion"
    assert franka_summary["stats"]["close_attempts"] == 1
    assert "grasp_acts" not in franka_summary["stats"]
    assert (
        "Prior attempts executed actions without reaching a completion signal."
        in prior_attempts_guidance([franka_summary])
    )

    # 3) Non-grasping robot (RoboPaint: gripper_available=False) gets neutral outcome and guidance.
    paint_records = [
        _cell(
            1,
            [
                {
                    "tool": "stroke",
                    "arguments": {"query": "sky"},
                    "result": {
                        "result": {"status": "completed"},
                        "state": {
                            "robot": {
                                "eef_position_world_m": [0.4, 0.0, 0.1],
                                "gripper_available": False,
                            }
                        },
                    },
                }
            ],
        )
    ]
    paint_summary, paint_stats, _ = summarize_epoch_facts(
        paint_records, epoch_index=1, start_cell=0, end_cell=1
    )
    assert paint_summary["outcome"] == "actions_attempted_without_completion"
    assert paint_stats["grasp_telemetry_available"] is False
    assert "close_attempts" not in paint_summary["stats"]
    guidance = prior_attempts_guidance([paint_summary])
    assert "grasp" not in guidance.lower()
    assert "re-read the instruction" in guidance


def test_working_memory_profile_hooks_tail_retention_and_unified_compaction(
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

    # Custom robot profile supplies a revolute-gripper holding detector and retains 1 tail cell.
    def _revolute_detector(state: dict[str, Any]) -> bool | None:
        jpos = (state.get("robot") or {}).get("gripper_joint_positions_rad")
        if not isinstance(jpos, list) or not jpos:
            return None
        return any(0.04 <= float(v) <= 0.72 for v in jpos)

    profile = WorkingMemoryProfile(
        soft_cells=2,
        hard_cells=3,
        keep_recent_cells=1,
        compaction_hint="Preserve active strokes.",
        holding_detector=_revolute_detector,
    )
    cfg = resolve_working_memory_config(mode="hybrid", profile=profile)
    wm = WorkingMemoryManager(
        config=cfg,
        benchmark="demo_arm",
        task="Put the pumpkin in the blue bin.",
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

    records = [
        _cell(
            1,
            [{"tool": "move_pose", "arguments": {"target": {"query": "pumpkin"}}}],
            exception={"type": "RuntimeError", "message": "ik timeout"},
            observer_alerts=[{"summary": "arm drifted near table"}],
        ),
        _cell(2, []),
    ]
    holding_state = {"robot": {"gripper_joint_positions_rad": [0.15]}}
    # Soft threshold hit at 2 cells, deferred while custom detector confirms holding.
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

    # Hard threshold at 3 cells compacts cells [1, 2] and retains 1 recent tail cell (cell 3).
    assert wm.maybe_compact(
        cell_records=records,
        obs_state=holding_state,
        turn_images=imgs,
        summarizer=_summarizer,
    )
    assert wm.epoch == 1 and wm.anchor == 2
    assert "Cumulative prior epochs:" not in seen_user_texts[0]
    audit1 = json.loads((tmp_path / "compactions" / "epoch_01.json").read_text())
    assert audit1["epoch"] == audit1["epoch_summary"]["epoch"] == 1
    assert audit1["compacted_cells"] == [1, 2]
    assert audit1["retained_tail_cells"] == 1
    assert audit1["holding_state"] is True
    payload = wm.summary_payload()
    assert payload is not None
    assert "BEFORE_VS_AFTER:" in payload["visual_diff_summary"]

    # Unified compacted_history preserves omitted exceptions/observer alerts AND embeds working_memory.
    ctx, rendered, _ = build_fitted_turn_context(
        state={"robot": {}, "observation_id": "obs_3"},
        limits=StatelessLimits(max_cells=60),
        namespace_epoch=1,
        cell_records=records,
        target_input_tokens=300_000,
        full_feedback_layout=FULL_FEEDBACK_LAYOUT,
        min_omitted_cells=wm.anchor,
        working_memory_summary=payload,
    )
    assert "prior_attempts" not in ctx
    assert "compacted_history" in ctx
    ch = ctx["compacted_history"]
    assert ch["working_memory"] == payload
    assert ch["omitted_cells"] == 2
    assert ch["omitted_observer_alerts"] == 1
    assert ch["recent_omitted"][0]["exception"] == "RuntimeError"
    assert ch["recent_omitted"][0]["alerts"] == ["arm drifted near table"]
    assert [c["cell"] for c in ctx["session_history"]] == [3]
    restored = restore_full_feedback(rendered)
    assert restored["compacted_history"]["working_memory"] == payload
    assert restored["compacted_history"]["recent_omitted"][0]["exception"] == (
        "RuntimeError"
    )

    # Second compaction clears stale visual summary on summarizer failure.
    idle = {"robot": {"gripper_joint_positions_rad": [0.0]}}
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
    assert audit2["compacted_cells"] == [3, 4]


def test_sanitizer_prompt_guidance_and_window_token_estimator() -> None:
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
    assert estimate_window_tokens([huge]) < 2000

    # Prompt guidance helper appends idempotently without changing off-mode prompts.
    augmented = append_working_memory_guidance("Base prompt")
    assert WORKING_MEMORY_COMPACTION_GUIDANCE in augmented
    assert "compacted_history.working_memory" in augmented
    assert append_working_memory_guidance(augmented) == augmented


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
        txt0, err0 = backend.summarize_visual_diff(
            system_prompt="sys", user_text="usr", timeout_s=0.0
        )
        assert txt0 is None and err0 == "timeout"
        assert len(recorded_settings) == 0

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

        backend.cancel()
        txt_c, err_c = backend.summarize_visual_diff(
            system_prompt="sys", user_text="usr", timeout_s=10.0
        )
        assert txt_c is None and err_c == "cancelled"
    finally:
        backend.close()


def test_config_precedence_cli_validation_and_typed_profile_boundaries(
    tmp_path: Path,
) -> None:
    assert resolve_working_memory_mode(explicit_mode="off") == "off"
    assert resolve_working_memory_mode(explicit_mode="deterministic") == "deterministic"
    assert resolve_working_memory_mode(explicit_mode="hybrid") == "hybrid"
    with pytest.raises(ValueError, match="Unknown working_memory_mode"):
        resolve_working_memory_mode(explicit_mode="v19_hybrid")

    # Precedence: CLI > WorkingMemoryProfile > built-in defaults (no env vars).
    prof = WorkingMemoryProfile(soft_cells=20, hard_cells=28, keep_recent_cells=3)
    cfg_prof = resolve_working_memory_config(mode="deterministic", profile=prof)
    assert (cfg_prof.soft_cells, cfg_prof.hard_cells, cfg_prof.keep_recent_cells) == (
        20,
        28,
        3,
    )
    cfg_cli = resolve_working_memory_config(
        mode="deterministic", soft_cells=8, hard_cells=6, profile=prof
    )
    assert (cfg_cli.soft_cells, cfg_cli.hard_cells, cfg_cli.keep_recent_cells) == (
        8,
        8,
        3,
    )

    # Boundary rejects non-mapping profile objects rather than coercing to {}.
    with pytest.raises(TypeError, match="WorkingMemoryProfile, mapping, or None"):
        coerce_working_memory_profile(["not", "a", "profile"])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Unknown working_memory_profile keys"):
        coerce_working_memory_profile({"soft_cell": 10})

    # CLI validation rejects hybrid on codex and rejects flags on non-stateless planners.
    parser = argparse.ArgumentParser()
    add_stateless_cli_args(parser)
    ns_codex = parser.parse_args(
        ["--stateless-backend", "codex", "--working-memory-mode", "hybrid"]
    )
    ns_codex.planner = "stateless"
    ns_codex.policy_mode = "code"
    ns_codex.model = None
    ns_codex.base_url = None
    with pytest.raises(ValueError, match="requires --stateless-backend api"):
        validate_stateless_args(ns_codex)

    ns_api_planner = parser.parse_args(["--working-memory-mode", "deterministic"])
    ns_api_planner.planner = "api"
    with pytest.raises(ValueError, match="requires --planner stateless"):
        validate_stateless_args(ns_api_planner)

    # StatelessCodeLoop.__init__ rejects hybrid without VisualDiffSummarizerBackend and bad profiles.
    fake_backend = SimpleNamespace(transport_name="codex")
    with pytest.raises(ValueError, match="summarize_visual_diff"):
        StatelessCodeLoop(
            backend=fake_backend, output_dir=tmp_path, working_memory_mode="hybrid"
        )
    with pytest.raises(TypeError, match="WorkingMemoryProfile"):
        StatelessCodeLoop(
            backend=fake_backend,
            output_dir=tmp_path,
            working_memory_mode="deterministic",
            working_memory_profile="invalid",  # type: ignore[arg-type]
        )


def test_single_arm_telemetry_less_call_preserves_hold_and_no_images_skips_summarizer(
    tmp_path: Path,
) -> None:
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

    wm = WorkingMemoryManager(
        mode="hybrid",
        task="test no images",
        soft_cells=1,
        hard_cells=1,
        keep_recent_cells=0,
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


class _SolveToolkit(Toolkit):
    """Minimal offline robot toolkit for multi-turn StatelessCodeLoop.solve() tests."""

    def __init__(
        self, root: Path, *, on_observe: Callable[[int], None] | None = None
    ) -> None:
        super().__init__(
            dashboard_events=NullDashboardEventSink(),
            state=EnvState(root),
            memory=None,
        )
        self.step = 0
        self.obs_idx = 0
        self._on_observe = on_observe
        self.add_tools((self.observe, self.move_pose, self.data_state))
        self.add_tool(self.finish, replace=True)

    @tool(readonly=True)
    def observe(self) -> ToolResult:
        self.obs_idx += 1
        if self._on_observe is not None:
            self._on_observe(self.obs_idx)
        return ToolResult(
            data={
                "state": {
                    "task": "Pick the mug",
                    "step": self.step,
                    "observation_id": f"obs_{self.obs_idx}",
                    "robot": {
                        "eef_position_world_m": [0.1, 0.0, 0.4 + 0.02 * self.step],
                        "contact": {
                            "available": True,
                            "contacts": {"left": [], "right": []},
                        },
                    },
                },
                "images": [
                    {
                        "camera": "agentview",
                        "observation_id": f"obs_{self.obs_idx}",
                        "width": 64,
                        "height": 64,
                    }
                ],
            },
            images=[_png_bytes((10 * self.obs_idx % 255, 40, 80))],
        )

    @tool
    def move_pose(self, target: dict[str, str]) -> ToolResult:
        self.step += 1
        return ToolResult(
            data={
                "result": {"status": "completed", "target": target},
                "state": {
                    "step": self.step,
                    "robot": {
                        "eef_position_world_m": [0.1, 0.0, 0.4 + 0.02 * self.step],
                        "contact": {
                            "available": True,
                            "contacts": {"left": [], "right": []},
                        },
                    },
                },
            }
        )

    @tool(readonly=True)
    def data_state(self) -> ToolResult:
        return ToolResult(data={"step": self.step})

    @tool
    def finish(self, status: str, summary: str) -> ToolResult:
        return ToolResult(
            data={
                "result": {"status": "completed", "summary": summary},
                "state": {"step": self.step},
                "_finish": True,
                "status": status,
                "summary": summary,
                "stop_reason": "finish_requested",
            }
        )

    def get_env_state(
        self, *, command: Any, result: Any, elapsed_s: float
    ) -> ToolResult:
        _ = (command, elapsed_s)
        return ToolResult(data=result)


def _bind_inprocess_executor(
    policy: CodePolicyTools,
    monkeypatch: pytest.MonkeyPatch,
    handler: Callable[[str, int], dict[str, Any]],
) -> None:
    cell_counter = 0

    def fake_execute(code: str, *, timeout_s: float) -> dict[str, Any]:
        nonlocal cell_counter
        cell_counter += 1
        extra = handler(code, cell_counter)
        return {
            "stdout": "",
            "stderr": "",
            "exception": None,
            "interrupted": False,
            "timed_out": False,
            "namespace_reset": False,
            "cell": cell_counter,
            "source_file": f"cell_{cell_counter:06d}.py",
            "elapsed_s": 0.05,
            **extra,
        }

    monkeypatch.setattr(policy._session, "execute", fake_execute)


class _MultiTurnHybridBackend:
    transport_name = "api"
    model_name = "fake-vlm"

    def __init__(
        self,
        turns: Sequence[BackendTurnResult],
        visual_reply: tuple[str | None, str | None] = (
            "BEFORE_VS_AFTER: Arm moved upward.\n"
            "EXCLUDED_CANDIDATES: Left coaster.\n"
            "UNTRIED_IN_SCENE: Right mug handle.",
            None,
        ),
    ) -> None:
        self._turns = list(turns)
        self._visual_reply = visual_reply
        self.calls: list[dict[str, Any]] = []
        self.visual_calls: list[dict[str, Any]] = []
        self.closed = False

    def submit_turn(
        self,
        *,
        turn: int,
        next_cell_index: int,
        system_prompt: str,
        user_text: str,
        images: Sequence[TurnImage],
        timeout_s: float | None = None,
    ) -> BackendTurnResult:
        self.calls.append(
            {
                "turn": turn,
                "next_cell_index": next_cell_index,
                "system_prompt": system_prompt,
                "user_text": user_text,
                "context": json.loads(user_text),
                "images": list(images),
                "timeout_s": timeout_s,
            }
        )
        return self._turns.pop(0)

    def summarize_visual_diff(self, **kwargs: Any) -> tuple[str | None, str | None]:
        self.visual_calls.append(dict(kwargs))
        return self._visual_reply

    def cancel(self) -> None:
        return None

    def close(self) -> None:
        self.closed = True


def test_stateless_loop_solve_epoch0_parity_and_multi_turn_compaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(logging_module, "_output_dir", tmp_path)

    def _run_loop(
        run_name: str,
        *,
        mode: str,
        soft_cells: int | None = None,
        hard_cells: int | None = None,
        profile: WorkingMemoryProfile | None = None,
        wall_timeout_s: float | None = None,
        min_attempt_budget_s: float | None = None,
    ) -> tuple[Any, _MultiTurnHybridBackend, Path]:
        out_dir = tmp_path / run_name
        robot = _SolveToolkit(out_dir / "robot")
        policy = CodePolicyTools(
            robot,
            output_dir=out_dir / "code",
            timeout_s=60.0,
            max_calls=8,
            exclude_tools=("observe",),
            finish_any_tool=True,
        )

        def _exec(code: str, cell_num: int) -> dict[str, Any]:
            if cell_num == 1:
                policy._dispatch("move_pose", {"target": {"query": "red mug"}})
                return {"exception": {"type": "ValueError", "message": "bad pose"}}
            if cell_num < 4:
                policy._dispatch("move_pose", {"target": {"query": f"mug {cell_num}"}})
                return {}
            policy._dispatch("finish", {"status": "success", "summary": "done"})
            return {}

        _bind_inprocess_executor(policy, monkeypatch, _exec)
        turns = [
            BackendTurnResult(code=f"cell_{i}()", status="completed")
            for i in range(1, 5)
        ]
        backend = _MultiTurnHybridBackend(turns)
        loop = StatelessCodeLoop(
            backend=backend,
            output_dir=out_dir,
            max_cells=5,
            wall_timeout_s=wall_timeout_s,
            min_attempt_budget_s=min_attempt_budget_s,
            working_memory_mode=mode,
            working_memory_soft_cells=soft_cells,
            working_memory_hard_cells=hard_cells,
            working_memory_profile=profile,
        )
        try:
            res = loop.solve(
                system_prompt="Base stateless prompt",
                user_message="Pick the mug",
                toolkit=policy,
                max_turns=5,
            )
        finally:
            policy.close()
        return res, backend, out_dir

    # 1) Epoch-0 parity: before compaction fires, turn 1 & 2 user_text match off mode byte-for-byte;
    # off mode does not modify system_prompt.
    res_off, back_off, _ = _run_loop("off_run", mode="off")
    res_det, back_det, det_dir = _run_loop(
        "det_run",
        mode="deterministic",
        soft_cells=2,
        hard_cells=2,
        profile=WorkingMemoryProfile(keep_recent_cells=1),
    )
    assert (
        res_off.stats["stop_reason"] == "finish_requested" and back_off.closed is True
    )
    assert (
        res_det.stats["stop_reason"] == "finish_requested" and back_det.closed is True
    )
    assert back_off.calls[0]["system_prompt"] == "Base stateless prompt"
    assert WORKING_MEMORY_COMPACTION_GUIDANCE in back_det.calls[0]["system_prompt"]
    assert back_det.calls[0]["user_text"] == back_off.calls[0]["user_text"]
    assert back_det.calls[1]["user_text"] == back_off.calls[1]["user_text"]
    assert "compacted_history" not in back_det.calls[1]["context"]

    # Turn 3 triggers real deterministic compaction (cells [1, 1] compacted, cell 2 retained as tail).
    ctx_turn3 = back_det.calls[2]["context"]
    assert "compacted_history" in ctx_turn3
    ch3 = ctx_turn3["compacted_history"]
    assert ch3["omitted_cells"] == 1
    assert ch3["recent_omitted"][0]["exception"] == "ValueError"
    assert ch3["working_memory"]["epochs"][0]["cells"] == [1, 1]
    assert ch3["working_memory"]["epochs"][0]["targets_tried"] == ["red mug"]
    assert ch3["working_memory"]["epochs"][0]["stats"]["acts"] == 1
    assert [c["cell"] for c in ctx_turn3["session_history"]] == [2]
    assert (det_dir / "stateless" / "compactions" / "epoch_01.json").is_file()

    # 2) Multi-turn hybrid compaction injects visual_diff_summary and writes audit JSON.
    res_hyb, back_hyb, hyb_dir = _run_loop(
        "hyb_run",
        mode="hybrid",
        soft_cells=2,
        hard_cells=2,
        profile=WorkingMemoryProfile(keep_recent_cells=1),
    )
    assert (
        res_hyb.stats["stop_reason"] == "finish_requested" and back_hyb.closed is True
    )
    assert len(back_hyb.visual_calls) >= 1
    wm_hyb = back_hyb.calls[2]["context"]["compacted_history"]["working_memory"]
    assert "BEFORE_VS_AFTER:" in wm_hyb["visual_diff_summary"]
    audit = json.loads(
        (hyb_dir / "stateless" / "compactions" / "epoch_01.json").read_text()
    )
    assert audit["mode"] == "hybrid" and audit["visual_error"] is None
    assert "OBJECTIVE PHYSICAL LEDGER" in audit["digest_text"]

    # 3) Wall-budget clamping skips visual-diff model call when remaining wall budget is below floor.
    out_wall = tmp_path / "wall_clamp"
    wall_budget = {"remaining": 50.0}

    def _drop_budget_on_turn2(obs_idx: int) -> None:
        if obs_idx >= 2:
            wall_budget["remaining"] = 5.0

    robot_w = _SolveToolkit(out_wall / "robot", on_observe=_drop_budget_on_turn2)
    policy_w = CodePolicyTools(
        robot_w,
        output_dir=out_wall / "code",
        timeout_s=60.0,
        max_calls=8,
        exclude_tools=("observe",),
        finish_any_tool=True,
    )
    _bind_inprocess_executor(
        policy_w,
        monkeypatch,
        lambda _code, idx: (
            policy_w._dispatch("move_pose", {"target": {"query": "mug"}}) or {}
            if idx == 1
            else (
                policy_w._dispatch("finish", {"status": "success", "summary": "done"})
                or {}
            )
        ),
    )
    back_w = _MultiTurnHybridBackend(
        [
            BackendTurnResult(code="c1()", status="completed"),
            BackendTurnResult(code="c2()", status="completed"),
        ]
    )
    loop_w = StatelessCodeLoop(
        backend=back_w,
        output_dir=out_wall,
        max_cells=4,
        wall_timeout_s=100.0,
        min_attempt_budget_s=10.0,
        working_memory_mode="hybrid",
        working_memory_soft_cells=1,
        working_memory_hard_cells=1,
        working_memory_profile=WorkingMemoryProfile(keep_recent_cells=0),
    )
    monkeypatch.setattr(
        loop_w, "_remaining_wall_s", lambda _s: wall_budget["remaining"]
    )
    try:
        res_w = loop_w.solve(
            system_prompt="Base",
            user_message="Pick the mug",
            toolkit=policy_w,
            max_turns=4,
        )
    finally:
        policy_w.close()
    assert res_w.stats["stop_reason"] == "wall_budget_exhausted"
    assert len(back_w.visual_calls) == 0
    wall_audit = json.loads(
        (out_wall / "stateless" / "compactions" / "epoch_01.json").read_text()
    )
    assert wall_audit["visual_error"] == "wall_budget_exhausted"


def test_cancel_during_working_memory_compaction_sets_cancelled_stop_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    logging_module.init_output_dir(tmp_path / "run_out")

    class _NoSubmitBackend:
        transport_name = "api"
        model_name = "fake-model"

        def __init__(self) -> None:
            self.closed = False

        def summarize_visual_diff(self, **_kw: Any) -> tuple[str | None, str | None]:
            return None, "cancelled"

        def submit_turn(self, **_kw: Any) -> Any:
            raise AssertionError("submit_turn must not run after compaction cancel")

        def cancel(self) -> None:
            return None

        def close(self) -> None:
            self.closed = True

    def _cancel_on_compact(self: Any, **kw: Any) -> bool:
        ev = kw.get("stop_event")
        assert ev is not None
        ev.set()
        return False

    monkeypatch.setattr(WorkingMemoryManager, "maybe_compact", _cancel_on_compact)

    out_dir = tmp_path / "loop_cancel"
    backend = _NoSubmitBackend()
    loop = StatelessCodeLoop(
        backend=backend,
        output_dir=out_dir,
        max_cells=5,
        working_memory_mode="hybrid",
        working_memory_soft_cells=1,
        working_memory_hard_cells=1,
    )
    tk = _SolveToolkit(tmp_path / "state")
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
    assert res.stop_info["cleanup_complete"] is True
    assert backend.closed is True
    assert not (out_dir / "turn_0001.json").exists()
