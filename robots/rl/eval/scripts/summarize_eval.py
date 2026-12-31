#!/usr/bin/env python3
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

"""Summarize RPent Tier-1 / Tier-2 evaluation runs directly from lossless trajectory.json files.

Design invariants:
- Tool, action-chunk, and thinking/tool-call token statistics are ALWAYS computed from
  lossless ``full_messages`` (NEVER from ``chains`` or ``compacted_messages``) to avoid
  double-counting across compaction chains or dropping pre-compaction turns.
- Every efficiency, compaction, tool-ratio, and action-chunk metric is reported for BOTH
  ``all`` episodes and ``success_only`` episodes.
- Supports single-model summarization or multi-model side-by-side comparison tables
  (JSON + Markdown) across LIBERO-PRO, RoboTwin 2.0, RoboLab-120, RoboDojo, and RoboUniverse.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

# Official RoboDojo 5 capability dimensions (42 official tasks; 12 Generalization tasks pair X + X_random = 54 settings).
ROBODOJO_DIMENSIONS: dict[str, tuple[str, ...]] = {
    "Generalization": (
        "stack_bowls",
        "push_T",
        "pack_objects_into_box",
        "fold_clothes",
        "hang_mugs",
        "sweep_blocks",
        "pour_liquid_into_cup",
        "make_toast",
        "arrange_largest_number",
        "sort_nesting_dolls_by_size",
        "store_laptop_and_headphones",
        "stack_blocks",
    ),
    "Precision": (
        "fasten_screws",
        "plug_in_charger",
        "insert_tubes",
        "pour_balls_into_vase",
        "play_Xylophone",
        "deposit_coin",
        "insert_key",
        "build_tower",
    ),
    "Long-Horizon": (
        "put_bottles_into_dustbin",
        "fill_pen_holder",
        "classify_objects",
        "play_tic_tac_toe",
        "fill_egg_holder",
        "organize_table",
        "make_kong",
        "play_stacking_toy",
    ),
    "Memory": (
        "cover_blocks",
        "match_and_pick_from_conveyor",
        "swap_blocks",
        "swap_T",
        "press_by_number",
        "imitate_sorting_sequence",
    ),
    "Open": (
        "align_blocks",
        "general_pickup",
        "stack_blocks_by_language",
        "solve_equation",
        "classify_objects_by_language",
        "pick_from_conveyor_by_image",
        "store_tools_in_toolbox",
        "pour_by_language",
    ),
}

LIBERO_BASE_SUITES = frozenset(
    {"libero_spatial", "libero_object", "libero_goal", "libero_10"}
)

BENCHMARK_DIR = Path(__file__).resolve().parents[1] / "benchmarks" / "tier1"
CORE_BENCHMARKS = ("libero", "liberopro", "robolab", "robotwin")

READONLY_MEASURE_TOOLS = frozenset({"segment", "back_project"})


def _parse_libero_suite(suite: str) -> tuple[str, str]:
    if suite in LIBERO_BASE_SUITES:
        return suite, "base"
    for suffix in ("_task", "_swap", "_lan", "_object"):
        if suite.endswith(suffix):
            return suite[: -len(suffix)], suffix[1:]
    return suite, "base"


def _load_benchmark_manifest(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        qid = str(item["query_id"])
        ans = (
            json.loads(item["answer"])
            if isinstance(item.get("answer"), str)
            else dict(item)
        )
        rows[qid] = {"query_id": qid, "prompt": item.get("prompt", ""), **ans}
    return rows


def _render_qwen3_tool_call_xml(tool_calls: list[dict[str, Any]]) -> str:
    """Render OpenAI tool_calls into Qwen3.8 chat_template XML format for exact token counting."""
    blocks: list[str] = []
    for tc in tool_calls:
        fn = tc.get("function") if isinstance(tc, dict) else None
        if not isinstance(fn, dict):
            continue
        name = str(fn.get("name") or "")
        raw_args = fn.get("arguments")
        if isinstance(raw_args, str):
            try:
                args_obj = json.loads(raw_args)
            except json.JSONDecodeError:
                args_obj = raw_args
        else:
            args_obj = raw_args
        lines = [f"<tool_call>\n<function={name}>"]
        if isinstance(args_obj, dict):
            for k, v in args_obj.items():
                val_str = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
                lines.append(f"<parameter={k}>\n{val_str}\n</parameter>")
        elif args_obj is not None and str(args_obj).strip():
            lines.append(str(args_obj))
        lines.append("</function>\n</tool_call>")
        blocks.append("\n".join(lines))
    return "\n".join(blocks)


def _extract_content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for blk in content:
            if isinstance(blk, dict) and blk.get("type") == "text":
                parts.append(str(blk.get("text") or ""))
        return "\n".join(parts)
    return ""


def _parse_args_dict(raw_args: Any) -> dict[str, Any] | None:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        try:
            obj = json.loads(raw_args)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            return None
    return None


def _classify_failure(outcome: dict[str, Any]) -> str:
    if outcome.get("success"):
        return "success"
    ek = outcome.get("error_kind")
    tr = outcome.get("termination_reason") or "unknown"
    nv = outcome.get("native_verdict")
    if ek:
        return f"error:{ek}"
    if tr == "request_limit":
        return f"turn_limit(verdict={nv})" if nv else "turn_limit"
    if tr == "planner_completed":
        return f"planner_early_stop(verdict={nv or 'failure'})"
    if tr == "environment_step_limit":
        return "env_step_limit"
    return str(tr)


class TokenSplitter:
    """Offline Qwen3.8 tokenizer wrapper splitting assistant turns into thinking vs tool-call tokens."""

    def __init__(self, tokenizer_path: Path | None) -> None:
        self.tokenizer_path = tokenizer_path
        self._tok = None
        if tokenizer_path is not None and tokenizer_path.exists():
            from transformers import AutoTokenizer

            self._tok = AutoTokenizer.from_pretrained(
                str(tokenizer_path), trust_remote_code=True, local_files_only=True
            )

    @property
    def enabled(self) -> bool:
        return self._tok is not None

    def count_text(self, text: str) -> int:
        if not text or self._tok is None:
            return 0
        return len(self._tok.encode(text, add_special_tokens=False))


def _parse_episode(
    traj_path: Path,
    manifest_meta: dict[str, Any] | None,
    splitter: TokenSplitter,
) -> dict[str, Any]:
    data = json.loads(traj_path.read_text(encoding="utf-8"))
    outcome = data.get("outcome") or {}
    usage = data.get("usage") or {}
    full_messages: list[dict[str, Any]] = data.get("full_messages") or []
    task = outcome.get("task") or {}
    if manifest_meta:
        merged_task = {**manifest_meta, **task}
    else:
        merged_task = dict(task)

    # Identify assistant turns from lossless full_messages
    assistant_msgs = [m for m in full_messages if m.get("role") == "assistant"]
    # Also identify which tool_call_ids received validation/protocol error replies or retry feedback
    # A turn followed immediately by a user retry message (without tool role responses) is an invalid turn.
    invalid_turn_indices: set[int] = set()
    asst_idx = -1
    for idx, msg in enumerate(full_messages):
        role = msg.get("role")
        if role == "assistant":
            asst_idx += 1
            calls = msg.get("tool_calls") or []
            if not calls:
                invalid_turn_indices.add(asst_idx)
            elif (
                idx + 1 < len(full_messages)
                and full_messages[idx + 1].get("role") == "user"
            ):
                # Tool calls rejected by validate_or_retry_batch -> retry feedback injected as user msg
                invalid_turn_indices.add(asst_idx)

    turn_cats: Counter[str] = Counter()
    parallel_measure_turns = 0
    tool_call_counts: Counter[str] = Counter()
    exec_action_lens: list[int] = []
    turn_action_counts: list[int] = []

    thinking_toks = 0
    tool_call_toks = 0
    content_other_toks = 0

    for t_i, msg in enumerate(assistant_msgs):
        calls = msg.get("tool_calls") or []
        rc = msg.get("reasoning_content")
        content_txt = _extract_content_text(msg.get("content"))

        # Offline thinking vs tool_call token split
        if splitter.enabled:
            if isinstance(rc, str) and rc.strip():
                thinking_toks += splitter.count_text(
                    f"<think>\n{rc.strip()}\n</think>\n\n"
                )
            if calls:
                xml_str = _render_qwen3_tool_call_xml(calls)
                tool_call_toks += splitter.count_text(xml_str)
            if content_txt.strip():
                # Plain text outside <think> and <tool_call>
                content_other_toks += splitter.count_text(content_txt.strip())

        # Turn-level tool categorization & tool-call counting
        if t_i in invalid_turn_indices or not calls:
            turn_cats["invalid_or_no_tool"] += 1
            turn_action_counts.append(0)
            continue

        names: list[str] = []
        turn_actions = 0
        for tc in calls:
            fn = tc.get("function") if isinstance(tc, dict) else None
            name = str(fn.get("name") or "") if isinstance(fn, dict) else ""
            names.append(name)
            tool_call_counts[name] += 1
            if name == "execute_actions":
                args_d = _parse_args_dict(
                    fn.get("arguments") if isinstance(fn, dict) else None
                )
                if args_d is not None and isinstance(args_d.get("actions"), list):
                    n_act = len(args_d["actions"])
                    exec_action_lens.append(n_act)
                    turn_actions += n_act

        name_set = set(names)
        if name_set == {"view_env"}:
            turn_cats["view_env"] += 1
        elif name_set <= READONLY_MEASURE_TOOLS:
            turn_cats["measure_seg_bp"] += 1
            if len(names) >= 2:
                parallel_measure_turns += 1
        elif "execute_actions" in name_set:
            turn_cats["execute_actions"] += 1
        else:
            turn_cats["other"] += 1
        turn_action_counts.append(turn_actions)

    turns = int(outcome.get("turns") or len(assistant_msgs))
    comp_tokens = int(usage.get("completion_tokens") or 0)
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    cached_tokens = int(usage.get("cached_tokens") or 0)
    compactions = int(
        outcome.get("compaction_count") or len(data.get("compaction_events") or [])
    )
    progress = outcome.get("progress_score")
    raw_reward = outcome.get("reward")
    env_tag = str(data.get("environment") or outcome.get("environment") or "").lower()
    if env_tag == "robopaint":
        if (
            isinstance(raw_reward, (int, float))
            and not isinstance(raw_reward, bool)
            and math.isfinite(raw_reward)
        ):
            progress_f: float | None = float(raw_reward)
        elif (
            isinstance(progress, (int, float))
            and not isinstance(progress, bool)
            and math.isfinite(progress)
        ):
            progress_f = float(progress)
        else:
            progress_f = 0.0
    elif (
        isinstance(progress, (int, float))
        and not isinstance(progress, bool)
        and math.isfinite(progress)
    ):
        progress_f = float(progress)
    elif (
        isinstance(raw_reward, (int, float))
        and not isinstance(raw_reward, bool)
        and math.isfinite(raw_reward)
    ):
        progress_f = float(raw_reward)
    else:
        progress_f = 1.0 if outcome.get("success") else 0.0

    return {
        "episode_key": data.get("episode_key")
        or outcome.get("episode_key")
        or traj_path.parent.name,
        "query_id": data.get("query_id") or outcome.get("query_id"),
        "environment": data.get("environment") or outcome.get("environment"),
        "task": merged_task,
        "success": bool(outcome.get("success")),
        "progress_score": progress_f,
        "turns": turns,
        "assistant_turns_full": len(assistant_msgs),
        "elapsed_s": float(outcome.get("elapsed_s") or 0.0),
        "termination_reason": outcome.get("termination_reason"),
        "error_kind": outcome.get("error_kind"),
        "failure_class": _classify_failure(outcome),
        "compaction_count": compactions,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": comp_tokens,
        "cached_tokens": cached_tokens,
        "thinking_tokens": thinking_toks if splitter.enabled else None,
        "tool_call_tokens": tool_call_toks if splitter.enabled else None,
        "content_other_tokens": content_other_toks if splitter.enabled else None,
        "turn_cats": dict(turn_cats),
        "parallel_measure_turns": parallel_measure_turns,
        "tool_call_counts": dict(tool_call_counts),
        "exec_action_lens": exec_action_lens,
        "turn_action_counts": turn_action_counts,
    }


def _safe_mean(vals: list[float]) -> float | None:
    return round(sum(vals) / len(vals), 3) if vals else None


def _safe_pct(num: float, den: float) -> float:
    return round(100.0 * num / den, 2) if den > 0 else 0.0


def _aggregate_efficiency(eps: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(eps)
    if n == 0:
        return {"count": 0}

    turns_list = [e["turns"] for e in eps]
    total_turns = sum(turns_list)
    elapsed_list = [e["elapsed_s"] for e in eps]
    prompt_list = [e["prompt_tokens"] for e in eps]
    comp_list = [e["completion_tokens"] for e in eps]
    cached_list = [e["cached_tokens"] for e in eps]
    per_ep_turn_toks = [e["completion_tokens"] / max(e["turns"], 1) for e in eps]

    compaction_list = [e["compaction_count"] for e in eps]
    compacted_eps = sum(1 for c in compaction_list if c >= 1)

    has_tok_split = all(e["thinking_tokens"] is not None for e in eps)
    if has_tok_split:
        think_list = [int(e["thinking_tokens"]) for e in eps]
        tc_list = [int(e["tool_call_tokens"]) for e in eps]
        other_list = [int(e["content_other_tokens"]) for e in eps]
        sum_think = sum(think_list)
        sum_tc = sum(tc_list)
        sum_other = sum(other_list)
        sum_split = sum_think + sum_tc + sum_other
    else:
        think_list = tc_list = other_list = []
        sum_think = sum_tc = sum_other = sum_split = 0

    # Turn-level tool mix (from full_messages)
    total_asst_turns = sum(e["assistant_turns_full"] for e in eps)
    turn_cats: Counter[str] = Counter()
    total_parallel_measure_turns = 0
    tool_calls: Counter[str] = Counter()
    all_exec_lens: list[int] = []
    all_turn_act_counts: list[int] = []

    for e in eps:
        turn_cats.update(e["turn_cats"])
        total_parallel_measure_turns += e["parallel_measure_turns"]
        tool_calls.update(e["tool_call_counts"])
        all_exec_lens.extend(e["exec_action_lens"])
        all_turn_act_counts.extend(e["turn_action_counts"])

    total_tool_calls = sum(tool_calls.values())
    measure_turns = turn_cats.get("measure_seg_bp", 0)
    exec_calls = len(all_exec_lens)
    exec_len_dist = Counter(all_exec_lens)

    t_act_0 = sum(1 for x in all_turn_act_counts if x == 0)
    t_act_1 = sum(1 for x in all_turn_act_counts if x == 1)
    t_act_gt1 = sum(1 for x in all_turn_act_counts if x > 1)
    n_t_act = len(all_turn_act_counts)

    return {
        "count": n,
        "turns": {
            "avg_turns": round(sum(turns_list) / n, 2),
            "median_turns": round(float(statistics.median(turns_list)), 2),
            "total_turns": total_turns,
            "avg_elapsed_s": round(sum(elapsed_list) / n, 2),
        },
        "tokens": {
            "avg_completion_tokens": round(sum(comp_list) / n, 1),
            "avg_turn_tokens_macro": round(sum(per_ep_turn_toks) / n, 1),
            "avg_turn_tokens_micro": round(sum(comp_list) / max(total_turns, 1), 1),
            "avg_prompt_tokens": round(sum(prompt_list) / n, 1),
            "avg_cached_tokens": round(sum(cached_list) / n, 1),
            "cache_hit_pct": _safe_pct(sum(cached_list), sum(prompt_list)),
            "total_completion_tokens": sum(comp_list),
            "total_prompt_tokens": sum(prompt_list),
            "total_cached_tokens": sum(cached_list),
            "avg_thinking_tokens": round(sum_think / n, 1) if has_tok_split else None,
            "avg_tool_call_tokens": round(sum_tc / n, 1) if has_tok_split else None,
            "avg_content_other_tokens": round(sum_other / n, 1)
            if has_tok_split
            else None,
            "thinking_token_share_pct": _safe_pct(sum_think, sum_split)
            if has_tok_split
            else None,
            "tool_call_token_share_pct": _safe_pct(sum_tc, sum_split)
            if has_tok_split
            else None,
        },
        "compaction": {
            "avg_compactions": round(sum(compaction_list) / n, 3),
            "trigger_rate_pct": _safe_pct(compacted_eps, n),
            "triggered_episodes": compacted_eps,
            "max_compactions": max(compaction_list),
        },
        "tool_turns": {
            "total_assistant_turns": total_asst_turns,
            "view_env_pct": _safe_pct(turn_cats.get("view_env", 0), total_asst_turns),
            "measure_seg_bp_pct": _safe_pct(measure_turns, total_asst_turns),
            "parallel_measure_of_all_turns_pct": _safe_pct(
                total_parallel_measure_turns, total_asst_turns
            ),
            "parallel_measure_of_measure_turns_pct": _safe_pct(
                total_parallel_measure_turns, measure_turns
            ),
            "execute_actions_pct": _safe_pct(
                turn_cats.get("execute_actions", 0), total_asst_turns
            ),
            "invalid_or_no_tool_pct": _safe_pct(
                turn_cats.get("invalid_or_no_tool", 0), total_asst_turns
            ),
            "other_pct": _safe_pct(turn_cats.get("other", 0), total_asst_turns),
            "counts": dict(sorted(turn_cats.items())),
            "parallel_measure_turns": total_parallel_measure_turns,
        },
        "tool_calls": {
            "total_calls": total_tool_calls,
            "avg_calls_per_turn": round(total_tool_calls / max(total_asst_turns, 1), 3),
            "share_pct": {
                k: _safe_pct(v, total_tool_calls) for k, v in sorted(tool_calls.items())
            },
            "counts": dict(sorted(tool_calls.items())),
        },
        "action_chunks": {
            "execute_actions_calls": exec_calls,
            "avg_actions_per_exec_call": round(sum(all_exec_lens) / exec_calls, 3)
            if exec_calls
            else 0.0,
            "exec_len_dist_pct": {
                "1": _safe_pct(exec_len_dist.get(1, 0), exec_calls),
                "2": _safe_pct(exec_len_dist.get(2, 0), exec_calls),
                "3": _safe_pct(exec_len_dist.get(3, 0), exec_calls),
                "4": _safe_pct(exec_len_dist.get(4, 0), exec_calls),
                "gt4": _safe_pct(
                    sum(v for k, v in exec_len_dist.items() if k > 4), exec_calls
                ),
            },
            "exec_len_counts": {str(k): v for k, v in sorted(exec_len_dist.items())},
            "all_turns_avg_actions": round(
                sum(all_turn_act_counts) / max(n_t_act, 1), 3
            ),
            "all_turns_actions_eq0_pct": _safe_pct(t_act_0, n_t_act),
            "all_turns_actions_eq1_pct": _safe_pct(t_act_1, n_t_act),
            "all_turns_actions_gt1_pct": _safe_pct(t_act_gt1, n_t_act),
        },
    }


def _bucket_sr(
    eps: list[dict[str, Any]],
    expected: int | None = None,
    *,
    include_score: bool = False,
) -> dict[str, Any]:
    n = len(eps)
    succ = sum(1 for e in eps if e["success"])
    out: dict[str, Any] = {
        "expected": expected if expected is not None else n,
        "completed": n,
        "success": succ,
        "sr_pct": _safe_pct(succ, n),
    }
    if include_score:
        scores = [float(e["progress_score"] or 0.0) * 100.0 for e in eps]
        out["score_0_100"] = round(sum(scores) / n, 2) if n else 0.0
    return out


def _env_specific_breakdown(
    env_name: str,
    eps: list[dict[str, Any]],
    manifest: dict[str, dict[str, Any]] | None,
) -> dict[str, Any]:
    if env_name == "libero":
        by_suite: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for e in eps:
            suite = str(e["task"].get("suite") or "unknown")
            by_suite[suite].append(e)
        return {
            "by_suite": {
                s: _bucket_sr(by_suite.get(s, []))
                for s in ("libero_spatial", "libero_object", "libero_goal", "libero_10")
            },
        }

    if env_name == "liberopro":
        by_pert: dict[str, list[dict[str, Any]]] = defaultdict(list)
        by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
        by_suite: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for e in eps:
            suite = str(e["task"].get("suite") or "")
            fam, pert = _parse_libero_suite(suite)
            by_pert[pert].append(e)
            by_fam[fam].append(e)
            by_suite[suite].append(e)

        std_eps = by_pert.get("base", [])
        pro_eps = [e for p, lst in by_pert.items() if p != "base" for e in lst]
        pro_4 = {
            p: _bucket_sr(by_pert.get(p, [])) for p in ("task", "swap", "lan", "object")
        }
        out: dict[str, Any] = {
            "pro_4perturbations": _bucket_sr(pro_eps),
            "pro_by_perturbation": pro_4,
            "by_suite_family": {
                fam: _bucket_sr(by_fam.get(fam, []))
                for fam in (
                    "libero_spatial",
                    "libero_object",
                    "libero_goal",
                    "libero_10",
                )
            },
            "by_suite": {s: _bucket_sr(lst) for s, lst in sorted(by_suite.items())},
        }
        if std_eps:
            out["standard_4suites"] = _bucket_sr(std_eps)
            out["standard_by_suite"] = {
                s: _bucket_sr(by_suite.get(s, []))
                for s in ("libero_spatial", "libero_object", "libero_goal", "libero_10")
            }
            out["libero_10_ood_standard"] = _bucket_sr(by_suite.get("libero_10", []))
            out["libero_10_ood_all_5suites"] = _bucket_sr(by_fam.get("libero_10", []))
        return out

    if env_name == "robolab":
        by_diff: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for e in eps:
            diff = str(e["task"].get("difficulty") or "unknown").lower()
            by_diff[diff].append(e)
        return {
            "official_score_0_100": _bucket_sr(eps, include_score=True)["score_0_100"],
            "by_difficulty": {
                d: _bucket_sr(by_diff.get(d, []), include_score=True)
                for d in ("simple", "moderate", "complex")
            },
        }

    if env_name == "robodojo":
        # Micro average across all 54 settings (270 eps) + official 5-dimension macro average
        by_setting: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for e in eps:
            by_setting[str(e["task"].get("task_name") or "")].append(e)

        dim_summary: dict[str, Any] = {}
        all_42_srs: list[float] = []
        all_42_scores: list[float] = []
        for dim, base_tasks in ROBODOJO_DIMENSIONS.items():
            task_srs: list[float] = []
            task_scores: list[float] = []
            dim_eps: list[dict[str, Any]] = []
            for base in base_tasks:
                t_eps = list(by_setting.get(base, []))
                if dim == "Generalization":
                    t_eps.extend(by_setting.get(f"{base}_random", []))
                dim_eps.extend(t_eps)
                if t_eps:
                    t_sr = 100.0 * sum(1 for x in t_eps if x["success"]) / len(t_eps)
                    t_sc = (
                        100.0
                        * sum(float(x["progress_score"] or 0.0) for x in t_eps)
                        / len(t_eps)
                    )
                    task_srs.append(t_sr)
                    task_scores.append(t_sc)
                    all_42_srs.append(t_sr)
                    all_42_scores.append(t_sc)
            dim_summary[dim] = {
                "num_official_tasks": len(base_tasks),
                "completed_episodes": len(dim_eps),
                "sr_pct": round(sum(task_srs) / len(task_srs), 2) if task_srs else 0.0,
                "score_0_100": round(sum(task_scores) / len(task_scores), 2)
                if task_scores
                else 0.0,
            }
        # Generalization base vs random split
        gen_base = [
            e
            for t in ROBODOJO_DIMENSIONS["Generalization"]
            for e in by_setting.get(t, [])
        ]
        gen_rand = [
            e
            for t in ROBODOJO_DIMENSIONS["Generalization"]
            for e in by_setting.get(f"{t}_random", [])
        ]
        macro_5dim_sr = round(
            sum(v["sr_pct"] for v in dim_summary.values()) / len(dim_summary), 2
        )
        macro_5dim_score = round(
            sum(v["score_0_100"] for v in dim_summary.values()) / len(dim_summary), 2
        )
        return {
            "micro_all_54settings": _bucket_sr(eps, include_score=True),
            "official_5dim_macro_sr_pct": macro_5dim_sr,
            "official_5dim_macro_score_0_100": macro_5dim_score,
            "official_42task_unweighted_sr_pct": round(
                sum(all_42_srs) / len(all_42_srs), 2
            )
            if all_42_srs
            else 0.0,
            "official_42task_unweighted_score_0_100": round(
                sum(all_42_scores) / len(all_42_scores), 2
            )
            if all_42_scores
            else 0.0,
            "by_dimension": dim_summary,
            "generalization_base_vs_random": {
                "base": _bucket_sr(gen_base, include_score=True),
                "random": _bucket_sr(gen_rand, include_score=True),
            },
        }

    if env_name == "robouniverse":
        by_robot: dict[str, list[dict[str, Any]]] = defaultdict(list)
        by_skill: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for e in eps:
            rob = str(e["task"].get("robot") or "unknown")
            cat = str(e["task"].get("original_category_id") or "unknown")
            by_robot[rob].append(e)
            by_skill[f"{rob}::{cat}"].append(e)
        return {
            "franka_single_arm": _bucket_sr(by_robot.get("franka", [])),
            "agilex_dual_arm": _bucket_sr(by_robot.get("agilex", [])),
            "by_skill_family": {k: _bucket_sr(v) for k, v in sorted(by_skill.items())},
        }

    if env_name == "robotwin":
        by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for e in eps:
            by_task[str(e["task"].get("task_name") or "unknown")].append(e)
        solved_tasks = sum(
            1 for lst in by_task.values() if any(x["success"] for x in lst)
        )
        return {
            "num_tasks_seen": len(by_task),
            "tasks_with_any_success": solved_tasks,
            "by_task": {k: _bucket_sr(v) for k, v in sorted(by_task.items())},
        }

    if env_name == "metaworld":
        by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
        by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for e in eps:
            split = str(e["task"].get("split") or "unknown")
            tname = str(e["task"].get("task_name") or "unknown")
            by_split[split].append(e)
            by_task[tname].append(e)
        task_srs = [
            100.0 * sum(1 for x in lst if x["success"]) / len(lst)
            for lst in by_task.values()
            if lst
        ]
        solved_tasks = sum(
            1 for lst in by_task.values() if any(x["success"] for x in lst)
        )
        return {
            "mt50_macro_sr_pct": round(sum(task_srs) / len(task_srs), 2)
            if task_srs
            else 0.0,
            "num_tasks_seen": len(by_task),
            "tasks_with_any_success": solved_tasks,
            "ml45_id_unseen_seed": _bucket_sr(by_split.get("ml45_id_unseen_seed", [])),
            "ml45_ood_unseen_task": _bucket_sr(
                by_split.get("ml45_ood_unseen_task", [])
            ),
            "by_task": {k: _bucket_sr(v) for k, v in sorted(by_task.items())},
        }

    if env_name == "maniskill":
        by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
        by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for e in eps:
            tname = str(e["task"].get("task_name") or "unknown")
            arm = str(
                e["task"].get("arm_mode")
                or ("dual" if tname.startswith("TwoRobot") else "single")
            )
            by_arm[arm].append(e)
            by_task[tname].append(e)
        solved_tasks = sum(
            1 for lst in by_task.values() if any(x["success"] for x in lst)
        )
        return {
            "num_tasks_seen": len(by_task),
            "tasks_with_any_success": solved_tasks,
            "single_arm": _bucket_sr(by_arm.get("single", [])),
            "dual_arm": _bucket_sr(by_arm.get("dual", [])),
            "by_task": {k: _bucket_sr(v) for k, v in sorted(by_task.items())},
        }

    if env_name == "robopaint":
        by_stage: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for e in eps:
            st = e["task"].get("stage")
            st_key = f"stage{int(st)}" if st is not None else "unknown"
            by_stage[st_key].append(e)
        submitted = sum(
            1
            for e in eps
            if e.get("termination_reason") in {"submit_painting", "success"}
        )
        return {
            "mean_score_0_100": _bucket_sr(eps, include_score=True)["score_0_100"],
            "pass_rate_ge_0_5_pct": _bucket_sr(eps)["sr_pct"],
            "submitted_episodes": submitted,
            "by_stage": {
                st: _bucket_sr(by_stage.get(st, []), include_score=True)
                for st in ("stage1", "stage2", "stage3")
            },
        }

    return {}


def summarize_env_run(
    env_name: str,
    run_dir: Path,
    benchmark_jsonl: Path | None,
    splitter: TokenSplitter,
) -> dict[str, Any]:
    manifest = (
        _load_benchmark_manifest(benchmark_jsonl)
        if benchmark_jsonl and benchmark_jsonl.is_file()
        else None
    )
    ep_root = run_dir / "episodes"
    eps: list[dict[str, Any]] = []
    if ep_root.is_dir():
        for traj_p in sorted(ep_root.glob("*/trajectory.json")):
            try:
                raw = json.loads(traj_p.read_text(encoding="utf-8"))
                qid = raw.get("query_id") or (raw.get("outcome") or {}).get("query_id")
                m_meta = manifest.get(str(qid)) if (manifest and qid) else None
                if manifest is not None and m_meta is None:
                    continue
                eps.append(_parse_episode(traj_p, m_meta, splitter))
            except Exception as exc:
                print(f"[WARN] Skipping corrupt trajectory {traj_p}: {exc}")

    expected = len(manifest) if manifest is not None else len(eps)
    succ_eps = [e for e in eps if e["success"]]
    fail_attrib = Counter(e["failure_class"] for e in eps)
    term_attrib = Counter(str(e["termination_reason"] or "unknown") for e in eps)
    err_attrib = Counter(str(e["error_kind"]) for e in eps if e["error_kind"])

    infra_err_file = run_dir / "infra_errors.jsonl"
    infra_err_count = (
        sum(
            1
            for line in infra_err_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
        if infra_err_file.is_file()
        else 0
    )

    include_score = env_name in {"robolab", "robodojo", "robopaint"}
    overall = _bucket_sr(eps, expected=expected, include_score=include_score)
    if (
        benchmark_jsonl is not None
        and manifest
        and benchmark_jsonl.resolve() == BENCHMARK_DIR / BENCHMARK_FILES[env_name]
    ):
        # Preserve the full run's statistics even when the excluded RoboTwin case completes.
        specs = json.loads((BENCHMARK_DIR / "manifest.json").read_text())["benchmarks"]
        spec = specs[env_name]
        valid = manifest.keys() - set(spec.get("known_upstream_invalid", []))
        expected_valid = spec.get("valid_count", spec["count"])
        if len(valid) != expected_valid:
            raise ValueError(
                f"{env_name}: expected {expected_valid} valid benchmark IDs, found {len(valid)}"
            )
        matched = [e for e in eps if e["query_id"] in valid]
        counts = Counter(e["query_id"] for e in matched)
        missing = valid - counts.keys()
        duplicates = [qid for qid, n in counts.items() if n > 1]
        if missing:
            overall["missing_query_ids"] = sorted(missing)
        if duplicates:
            overall["duplicate_query_ids"] = sorted(duplicates)
        if env_name in CORE_BENCHMARKS and not missing and not duplicates:
            overall["paper_sr_pct"] = (
                100 * sum(e["success"] for e in matched) / len(valid)
            )
    return {
        "env": env_name,
        "run_dir": str(run_dir),
        "overall": overall,
        "breakdown": _env_specific_breakdown(env_name, eps, manifest),
        "efficiency_all": _aggregate_efficiency(eps),
        "efficiency_success_only": _aggregate_efficiency(succ_eps),
        "attribution": {
            "by_failure_class": dict(
                sorted(fail_attrib.items(), key=lambda kv: (-kv[1], kv[0]))
            ),
            "by_termination_reason": dict(
                sorted(term_attrib.items(), key=lambda kv: (-kv[1], kv[0]))
            ),
            "by_error_kind": dict(
                sorted(err_attrib.items(), key=lambda kv: (-kv[1], kv[0]))
            ),
            "infra_error_retries_logged": infra_err_count,
        },
    }


BENCHMARK_FILES = {
    "libero": "libero_200.jsonl",
    "liberopro": "liberopro_780.jsonl",
    "robolab": "robolab_240.jsonl",
    "robodojo": "robodojo_270.jsonl",
    "robouniverse": "robouniverse_200.jsonl",
    "robotwin": "robotwin_250.jsonl",
    "metaworld": "metaworld_275.jsonl",
    "maniskill": "maniskill_220.jsonl",
    "robopaint": "robopaint_30.jsonl",
}

ENV_ORDER = (
    "libero",
    "liberopro",
    "robolab",
    "robodojo",
    "robouniverse",
    "robotwin",
    "metaworld",
    "maniskill",
    "robopaint",
)


def _fmt(val: Any, suffix: str = "", digits: int = 2) -> str:
    if val is None:
        return "—"
    if isinstance(val, float):
        return f"{val:.{digits}f}{suffix}"
    return f"{val}{suffix}"


def render_markdown(
    models_report: dict[str, dict[str, Any]], model_tags: list[str]
) -> str:
    lines: list[str] = ["# Simulation Evaluation Summary\n"]

    # Table 1: Headline Success Rate Comparison
    lines.append("## 1. Headline Success Rate & Official Scores\n")
    hdr = (
        ["Benchmark", "Metric"]
        + model_tags
        + (["Delta (Last - First)"] if len(model_tags) >= 2 else [])
    )
    lines.append("| " + " | ".join(hdr) + " |")
    lines.append("|" + "|".join(["---"] * len(hdr)) + "|")

    def add_row(
        bench: str, metric: str, getter, suffix: str = "%", digits: int = 2
    ) -> None:
        vals = [getter(models_report[m]) for m in model_tags]
        cells = [bench, metric] + [_fmt(v, suffix, digits) for v in vals]
        if len(model_tags) >= 2:
            if isinstance(vals[0], (int, float)) and isinstance(vals[-1], (int, float)):
                d = vals[-1] - vals[0]
                cells.append(f"{d:+.2f}{' pp' if suffix == '%' else ''}")
            else:
                cells.append("—")
        lines.append("| " + " | ".join(cells) + " |")

    def _g(rep: dict[str, Any], *keys: str):
        cur: Any = rep
        for k in keys:
            if not isinstance(cur, dict) or k not in cur:
                return None
            cur = cur[k]
        return cur

    if any("four_benchmark_mean_pct" in rep for rep in models_report.values()):
        add_row(
            "Quick Start",
            "Four-benchmark mean",
            lambda r: r.get("four_benchmark_mean_pct"),
            digits=1,
        )

    # 1. LIBERO (200)
    add_row(
        "LIBERO (200, ID)",
        "Overall SR (4 Suites)",
        lambda r: _g(r, "libero", "overall", "sr_pct"),
    )
    for s in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
        add_row(
            "LIBERO",
            f"  - {s}",
            lambda r, s=s: _g(r, "libero", "breakdown", "by_suite", s, "sr_pct"),
        )
    # 2. LIBERO-PRO (780)
    add_row(
        "LIBERO-PRO (780, OOD)",
        "Overall Pro SR (4-Perturb)",
        lambda r: _g(r, "liberopro", "overall", "sr_pct"),
    )
    for p in ("task", "swap", "lan", "object"):
        add_row(
            "LIBERO-PRO",
            f"  - Pro: {p}",
            lambda r, p=p: _g(
                r, "liberopro", "breakdown", "pro_by_perturbation", p, "sr_pct"
            ),
        )
    # 3. RoboLab-120 (240)
    add_row(
        "RoboLab-120 (240)",
        "Overall SR",
        lambda r: _g(r, "robolab", "overall", "sr_pct"),
    )
    add_row(
        "RoboLab-120 (240)",
        "Official Score (0-100)",
        lambda r: _g(r, "robolab", "overall", "score_0_100"),
        suffix="",
    )
    for d in ("simple", "moderate", "complex"):
        add_row(
            "RoboLab-120",
            f"  - {d.capitalize()} SR",
            lambda r, d=d: _g(r, "robolab", "breakdown", "by_difficulty", d, "sr_pct"),
        )
    # 4. RoboDojo (270)
    add_row(
        "RoboDojo (270, l=20..24)",
        "Micro SR (54 settings)",
        lambda r: _g(r, "robodojo", "overall", "sr_pct"),
    )
    add_row(
        "RoboDojo (270, l=20..24)",
        "5-Dim Macro SR",
        lambda r: _g(r, "robodojo", "breakdown", "official_5dim_macro_sr_pct"),
    )
    add_row(
        "RoboDojo (270, l=20..24)",
        "5-Dim Macro Score (0-100)",
        lambda r: _g(r, "robodojo", "breakdown", "official_5dim_macro_score_0_100"),
        suffix="",
    )
    for dim in ROBODOJO_DIMENSIONS:
        add_row(
            "RoboDojo",
            f"  - {dim} SR",
            lambda r, dim=dim: _g(
                r, "robodojo", "breakdown", "by_dimension", dim, "sr_pct"
            ),
        )
    # 5. RoboUniverse (200)
    add_row(
        "RoboUniverse (200, OOD)",
        "Overall SR",
        lambda r: _g(r, "robouniverse", "overall", "sr_pct"),
    )
    add_row(
        "RoboUniverse",
        "  - Franka Single-Arm (100)",
        lambda r: _g(r, "robouniverse", "breakdown", "franka_single_arm", "sr_pct"),
    )
    add_row(
        "RoboUniverse",
        "  - AgileX Dual-Arm (100)",
        lambda r: _g(r, "robouniverse", "breakdown", "agilex_dual_arm", "sr_pct"),
    )
    # 6. RoboTwin 2.0 (250)
    add_row(
        "RoboTwin 2.0 (250)",
        "Overall SR (249 valid)",
        lambda r: _g(r, "robotwin", "overall", "sr_pct"),
    )
    # 7. MetaWorld MT50 (275)
    add_row(
        "MetaWorld MT50 (275)",
        "MT50 Macro SR (50 tasks)",
        lambda r: _g(r, "metaworld", "breakdown", "mt50_macro_sr_pct"),
    )
    add_row(
        "MetaWorld MT50",
        "  - ML45-ID Unseen Seed (225)",
        lambda r: _g(r, "metaworld", "breakdown", "ml45_id_unseen_seed", "sr_pct"),
    )
    add_row(
        "MetaWorld MT50",
        "  - ML45-OOD Unseen Tasks (50)",
        lambda r: _g(r, "metaworld", "breakdown", "ml45_ood_unseen_task", "sr_pct"),
    )
    # 8. ManiSkill (220)
    add_row(
        "ManiSkill (220)",
        "Overall SR (22 tasks)",
        lambda r: _g(r, "maniskill", "overall", "sr_pct"),
    )
    add_row(
        "ManiSkill",
        "  - Single-Arm (200)",
        lambda r: _g(r, "maniskill", "breakdown", "single_arm", "sr_pct"),
    )
    add_row(
        "ManiSkill",
        "  - Dual-Arm (20)",
        lambda r: _g(r, "maniskill", "breakdown", "dual_arm", "sr_pct"),
    )
    # 9. RoboPaint OOD (30)
    add_row(
        "RoboPaint OOD (30)",
        "Mean Visual Score (0-100)",
        lambda r: _g(r, "robopaint", "overall", "score_0_100"),
        suffix="",
    )
    add_row(
        "RoboPaint OOD (30)",
        "Pass Rate (>=0.5)",
        lambda r: _g(r, "robopaint", "overall", "sr_pct"),
    )
    for st in ("stage1", "stage2", "stage3"):
        add_row(
            "RoboPaint OOD",
            f"  - {st.capitalize()} Score (0-100)",
            lambda r, st=st: _g(
                r, "robopaint", "breakdown", "by_stage", st, "score_0_100"
            ),
            suffix="",
        )
        add_row(
            "RoboPaint OOD",
            f"  - {st.capitalize()} Pass Rate",
            lambda r, st=st: _g(r, "robopaint", "breakdown", "by_stage", st, "sr_pct"),
        )

    # Table 2: Efficiency, Tokens & Compaction (All vs Success-Only)
    lines.append("\n## 2. Turn, Token & Compaction Efficiency (All / Success-Only)\n")
    lines.append(
        "| Model | Env | Completed | Avg Turns (All/Succ) | Comp Toks (All/Succ) | "
        "Think / Tool Toks (All) | Turn Toks (All/Succ) | Prompt / Cache% (All) | Compactions Avg / Trig% / Max (All) |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for m in model_tags:
        for env in ENV_ORDER:
            blk = models_report[m].get(env)
            if not blk or blk["overall"]["completed"] == 0:
                continue
            ea = blk["efficiency_all"]
            es = blk["efficiency_success_only"]
            t_all = ea["turns"]["avg_turns"]
            t_suc = es["turns"]["avg_turns"] if es.get("count") else None
            c_all = ea["tokens"]["avg_completion_tokens"]
            c_suc = es["tokens"]["avg_completion_tokens"] if es.get("count") else None
            th_all = ea["tokens"]["avg_thinking_tokens"]
            tc_all = ea["tokens"]["avg_tool_call_tokens"]
            tt_all = ea["tokens"]["avg_turn_tokens_micro"]
            tt_suc = es["tokens"]["avg_turn_tokens_micro"] if es.get("count") else None
            pr_all = ea["tokens"]["avg_prompt_tokens"]
            ch_all = ea["tokens"]["cache_hit_pct"]
            cmp = ea["compaction"]
            lines.append(
                f"| {m} | {env} | {blk['overall']['completed']}/{blk['overall']['expected']} | "
                f"{_fmt(t_all)} / {_fmt(t_suc)} | {_fmt(c_all, '', 0)} / {_fmt(c_suc, '', 0)} | "
                f"{_fmt(th_all, '', 0)} / {_fmt(tc_all, '', 0)} | {_fmt(tt_all, '', 0)} / {_fmt(tt_suc, '', 0)} | "
                f"{_fmt(pr_all, '', 0)} / {_fmt(ch_all, '%', 1)} | "
                f"{cmp['avg_compactions']:.2f} / {cmp['trigger_rate_pct']:.1f}% / {cmp['max_compactions']} |"
            )

    # Table 3: Tool Call Mix & Action Chunk Granularity (PyRUA-Coder Table 1 style) — Both All & Success-Only
    for split_key, split_label in (
        ("efficiency_all", "All Episodes"),
        ("efficiency_success_only", "Success-Only Episodes"),
    ):
        lines.append(
            f"\n## 3. Tool Call Ratios & Action Chunk Granularity ({split_label}, Lossless `full_messages`)\n"
        )
        lines.append(
            "| Model | Env | N | Turn: view / meas(par%) / exec / inv | Call: view / seg / bp / exec | "
            "Exec Avg Act (1/2/3/4%) | All-Turn Act=0 / =1 / >1% (Avg) |"
        )
        lines.append("|---|---|---|---|---|---|---|")
        for m in model_tags:
            for env in ENV_ORDER:
                blk = models_report[m].get(env)
                if not blk or blk["overall"]["completed"] == 0:
                    continue
                eff = blk[split_key]
                if not eff.get("count"):
                    continue
                tt = eff["tool_turns"]
                tc = eff["tool_calls"]["share_pct"]
                ac = eff["action_chunks"]
                d = ac["exec_len_dist_pct"]
                lines.append(
                    f"| {m} | {env} | {eff['count']} | "
                    f"{tt['view_env_pct']:.1f}% / {tt['measure_seg_bp_pct']:.1f}%({tt['parallel_measure_of_measure_turns_pct']:.1f}%) / "
                    f"{tt['execute_actions_pct']:.1f}% / {tt['invalid_or_no_tool_pct']:.1f}% | "
                    f"{tc.get('view_env', 0.0):.1f}% / {tc.get('segment', 0.0):.1f}% / {tc.get('back_project', 0.0):.1f}% / {tc.get('execute_actions', 0.0):.1f}% | "
                    f"{ac['avg_actions_per_exec_call']:.2f} ({d['1']:.0f}/{d['2']:.0f}/{d['3']:.0f}/{d['4']:.0f}%) | "
                    f"{ac['all_turns_actions_eq0_pct']:.1f}% / {ac['all_turns_actions_eq1_pct']:.1f}% / {ac['all_turns_actions_gt1_pct']:.1f}% ({ac['all_turns_avg_actions']:.2f}) |"
                )

    # Table 4: Failure Attribution
    lines.append("\n## 4. Failure Attribution (`termination_reason` / `error_kind`)\n")
    lines.append("| Model | Env | Completed | Infra Retries | Breakdown |")
    lines.append("|---|---|---|---|---|")
    for m in model_tags:
        for env in ENV_ORDER:
            blk = models_report[m].get(env)
            if not blk or blk["overall"]["completed"] == 0:
                continue
            attr = blk["attribution"]
            top_items = ", ".join(
                f"{k}={v}" for k, v in list(attr["by_failure_class"].items())[:6]
            )
            lines.append(
                f"| {m} | {env} | {blk['overall']['completed']}/{blk['overall']['expected']} | "
                f"{attr['infra_error_retries_logged']} | {top_items} |"
            )

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs",
        nargs="+",
        required=True,
        help="One or more model runs as '<model_tag>=<run_root_dir>' (each containing <env>/episodes/*/trajectory.json)",
    )
    parser.add_argument(
        "--benchmarks-dir",
        type=Path,
        default=BENCHMARK_DIR,
        help="Directory containing Tier-1 benchmark JSONLs",
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=(
            Path(os.environ["RPENT_EVAL_TOKENIZER"])
            if os.environ.get("RPENT_EVAL_TOKENIZER")
            else None
        ),
        help="Optional Qwen3.8 HF tokenizer directory for offline thinking vs tool_call token split",
    )
    parser.add_argument(
        "--envs",
        nargs="+",
        default=list(ENV_ORDER),
        choices=ENV_ORDER,
        help="Subset of environments to summarize",
    )
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-md", type=Path, default=None)
    args = parser.parse_args()

    splitter = TokenSplitter(
        args.tokenizer if args.tokenizer and args.tokenizer.exists() else None
    )
    if not splitter.enabled:
        print(
            f"[WARN] Tokenizer not found at {args.tokenizer}; skipping offline thinking/tool_call split."
        )

    models_report: dict[str, dict[str, Any]] = {}
    model_tags: list[str] = []
    for spec in args.runs:
        if "=" not in spec:
            raise ValueError(f"Expected <model_tag>=<run_root_dir>, got {spec!r}")
        tag, path_str = spec.split("=", 1)
        run_root = Path(path_str)
        model_tags.append(tag)
        models_report[tag] = {}
        for env in args.envs:
            env_dir = run_root / env
            if not env_dir.is_dir():
                continue
            bench_jsonl = args.benchmarks_dir / BENCHMARK_FILES[env]
            models_report[tag][env] = summarize_env_run(
                env, env_dir, bench_jsonl, splitter
            )
        report = models_report[tag]
        if all(
            name in report and "paper_sr_pct" in report[name]["overall"]
            for name in CORE_BENCHMARKS
        ):
            report["four_benchmark_mean_pct"] = statistics.mean(
                report[name]["overall"]["paper_sr_pct"] for name in CORE_BENCHMARKS
            )

    md_text = render_markdown(models_report, model_tags)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps(models_report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md_text, encoding="utf-8")
    print(md_text)


if __name__ == "__main__":
    main()
