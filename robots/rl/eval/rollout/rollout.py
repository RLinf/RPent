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

"""Run standalone episodes against a simulator and an OpenAI-compatible model.

Resume skips completed episodes. Infrastructure failures leave the episode
available for a fresh attempt, without retrying simulator actions in place.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from robots.rl.eval.rollout.schedule import (
    _atomic_write_json,
    _load_completed_episodes,
    _save_episode_atomic,
    build_episode_schedule,
    parse_shard_spec,
)
from robots.rl.llm_client import (
    CompactionTokenCounter,
    ContextLengthExceededError,
    EndpointPool,
    ProviderMode,
    _post_llm_with_retry,
    detect_provider,
    parse_model_urls,
    split_inline_thinking,
)
from robots.rl.protocol.conversation import (
    CompactionConfig,
    EpisodeConversation,
    estimate_logical_tokens,
)
from robots.rl.protocol.sim_client import SimPoolClient, SimPoolClientError
from robots.rl.protocol.validation import classify_empty_tool_calls
from rpent.utils.logging import get_logger

logger = get_logger("rl_rollout")


class InfraEpisodeError(RuntimeError):
    """Typed infrastructure failure that aborts the episode without saving it."""

    def __init__(self, message: str, *, kind: str) -> None:
        super().__init__(message)
        self.kind = kind


def _finite_reward(value: Any) -> float | None:
    """Return ``value`` as a finite float, or ``None`` when it is not a real score."""
    if (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    ):
        return float(value)
    return None


def _terminal_envelope(executed: dict[str, Any]) -> dict[str, Any]:
    """Extract the optional continuous-score envelope of a simulator receipt.

    Environments that report no envelope fields add no keys, so binary-success
    outcomes keep their existing shape. A malformed ``reward`` is a protocol
    violation rather than a silently dropped score.
    """
    envelope: dict[str, Any] = {}
    if "reward" in executed:
        reward_value = executed["reward"]
        reward = _finite_reward(reward_value)
        if reward is None:
            raise InfraEpisodeError(
                f"Expected a finite reward from the simulator, found {reward_value!r}",
                kind="tool_protocol",
            )
        envelope["reward"] = reward
    components = executed.get("reward_components")
    if isinstance(components, dict) and components:
        envelope["reward_components"] = components
    canvas_sha256 = executed.get("canvas_sha256")
    if isinstance(canvas_sha256, str) and canvas_sha256:
        envelope["canvas_sha256"] = canvas_sha256
    reason = executed.get("termination_reason")
    if isinstance(reason, str) and reason:
        envelope["termination_reason"] = reason
    return envelope


def _normalize_tool_calls_for_turn(
    raw_tool_calls: Sequence[dict[str, Any]], turn_idx: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Normalize tool calls to deterministic ``call_{turn_idx}_{idx}`` IDs (RLinf parity)."""
    wire_calls: list[dict[str, Any]] = []
    parsed_calls: list[dict[str, Any]] = []
    for idx, tc in enumerate(raw_tool_calls):
        cid = f"call_{turn_idx}_{idx}"
        fn = tc.get("function") if isinstance(tc, dict) else None
        if not isinstance(fn, dict):
            name = ""
            arguments: Any = ""
        else:
            name = str(fn.get("name") or "")
            arguments = fn.get("arguments", "")
        wire_calls.append(
            {
                "id": cid,
                "type": "function",
                "function": {"name": name, "arguments": arguments},
            }
        )
        parsed_calls.append({"id": cid, "name": name, "arguments": arguments})
    return wire_calls, parsed_calls


async def _collect_native_verdict(
    sim_client: SimPoolClient, sim_url: str, sid: str
) -> tuple[str, int, bool]:
    """Read the native verdict, grading the current state if it is still active."""
    try:
        return await sim_client.finalize_episode(sim_url, sid)
    except SimPoolClientError as exc:
        raise InfraEpisodeError(str(exc), kind=exc.kind) from exc


async def run_episode(
    *,
    model_url: str,
    model_name: str,
    sim_url: str,
    task: dict[str, Any],
    max_turns: int | None = None,
    recover_incomplete_decisions: bool = False,
    max_tokens: int = 8192,
    context_window: int = 131072,
    max_episode_steps: int = 25000,
    temperature: float = 0.6,
    top_p: float = 0.90,
    top_k: int = 20,
    seed: int | None = None,
    thinking: bool = True,
    reasoning_effort: str | None = None,
    compaction: CompactionConfig | None = None,
    token_counter: CompactionTokenCounter | None = None,
    image_size: int | None = None,
    max_actions_per_call: int = 4,
    max_parallel_read_calls: int = 1,
    max_output_retries: int = 1,
    include_jaw_mm: bool = True,
    record_artifacts: bool = False,
    output_dir: Path | None = None,
    request_timeout_s: float = 600.0,
    api_key: str | None = None,
    provider: ProviderMode = "auto",
    max_llm_retries: int = 8,
    max_infra_retries: int = 3,
    save_trajectory: bool = True,
    episode_key: str | None = None,
    query_id: str | None = None,
    pass_idx: int = 0,
    client: httpx.AsyncClient | None = None,
    endpoint_pool: EndpointPool | None = None,
    active_url_holder: list[str] | None = None,
) -> tuple[dict[str, Any], str]:
    """Run one standalone Harness v2 episode aligned 1-to-1 with RLinf.

    Returns ``(outcome_dict, final_model_url)`` and updates ``active_url_holder[0]``
    upon any mid-episode failover so callers always release the active endpoint
    slot cleanly, even on exceptions.

    When ``recover_incomplete_decisions`` is enabled, one truncated reply and one
    unfinished final reply can be retried within ``max_turns``.

    A receipt that reports ``reward``, plus optional ``reward_components``,
    ``canvas_sha256``, and ``termination_reason``, contributes those values to
    ``outcome``; an episode that received no score reports none.
    """
    started = time.perf_counter()
    resolved_provider = detect_provider(
        provider,
        model_name=model_name,
        model_urls=[model_url],
        api_key=api_key,
    )
    llm_headers: dict[str, str] = {"Content-Type": "application/json"}
    if api_key:
        llm_headers["Authorization"] = f"Bearer {api_key}"

    owns_client = client is None
    if client is None:
        client = httpx.AsyncClient(
            timeout=request_timeout_s,
            trust_env=False,
            limits=httpx.Limits(keepalive_expiry=30.0),
        )
    sim_client = SimPoolClient(client)

    active_model_url = model_url.rstrip("/")
    url_holder = (
        active_url_holder if active_url_holder is not None else [active_model_url]
    )
    url_holder[0] = active_model_url

    try:
        try:
            opened, initial_images = await sim_client.open_session(
                sim_url,
                task,
                max_episode_steps=max_episode_steps,
                image_size=image_size,
                max_actions_per_call=max_actions_per_call,
                max_parallel_read_calls=max_parallel_read_calls,
                reasoning=thinking,
                include_jaw_mm=include_jaw_mm,
                record_artifacts=record_artifacts,
                output_dir=(
                    str(output_dir) if (record_artifacts and output_dir) else None
                ),
                max_infra_retries=max_infra_retries,
                open_timeout_s=max(float(request_timeout_s), 1800.0),
            )
        except SimPoolClientError as exc:
            raise InfraEpisodeError(str(exc), kind="env_setup") from exc

        sid = opened["session_id"]
        conv = EpisodeConversation(
            system_prompt=opened["system_prompt"],
            user_message=opened["user_message"],
            initial_observation_text=opened["initial_observation"],
            tools=opened["tools"],
            environment=opened["environment"],
            compaction=compaction,
            max_output_retries=max_output_retries,
            max_parallel_read_calls=max_parallel_read_calls,
            initial_images=initial_images,
            initial_image_cameras=opened.get("image_cameras") or (),
        )
        done = bool(opened["done"])
        success = bool(opened["success"])
        truncated = bool(opened["truncated"])
        progress_score = opened.get("progress_score")
        if max_turns is None:
            from robots.rl.envs.registry import default_max_turns

            max_turns = default_max_turns(conv.environment)
        if success:
            reason = "success"
        elif truncated:
            reason = "environment_step_limit"
        elif done:
            reason = "terminated"
        else:
            reason = "planner_completed"
        error_kind: str | None = None
        error_msg: str | None = None
        turns = 0
        recovery_turns: dict[str, int] = {}
        terminal_fields: dict[str, Any] = {}
        finalize_on_exit = opened.get("finalize_on_exit") is True
        confirm_finish = finalize_on_exit and task.get("confirm_finish") is True
        no_tool_corrections = 0
        native_verdict: str | None = None
        native_steps: int | None = None
        usage_totals = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cached_tokens": 0,
        }
        last_turn_tokens: int | None = None
        last_msg_count = len(conv.messages)

        async def _measure_prompt_tokens() -> int | None:
            if token_counter is not None:
                return await asyncio.to_thread(token_counter.count_prompt_tokens, conv)
            if last_turn_tokens is not None:
                delta_msgs = conv.messages[last_msg_count:]
                return last_turn_tokens + estimate_logical_tokens(delta_msgs)
            return None

        try:
            while not done and turns < max_turns:
                # Stage 1: Proactive compaction aligned with RLinf token trigger.
                est_current_tokens = await _measure_prompt_tokens()
                if conv.maybe_compact(current_tokens=est_current_tokens):
                    last_turn_tokens = None

                # Stage 2: Exact RLinf budget guard (seq_limit - prompt_len >= max_tokens).
                # Allows at most 1 forced compaction (force=True); never clamps max_tokens.
                resp_json: dict[str, Any] | None = None
                for overflow_attempt in range(2):
                    prompt_tokens = await _measure_prompt_tokens()
                    if prompt_tokens is None and token_counter is None:
                        prompt_tokens = conv.estimate_tokens()
                    if (
                        prompt_tokens is not None
                        and context_window - prompt_tokens < max_tokens
                    ):
                        if overflow_attempt == 0 and conv.maybe_compact(
                            current_tokens=max(prompt_tokens, context_window),
                            force=True,
                        ):
                            last_turn_tokens = None
                            continue
                        error_kind = "context_length_exceeded"
                        reason = "context_length_exceeded"
                        error_msg = (
                            f"Prompt tokens ({prompt_tokens}) leave less than "
                            f"max_tokens={max_tokens} in context_window={context_window}"
                        )
                        resp_json = None
                        break

                    payload: dict[str, Any] = {
                        "model": model_name,
                        "messages": conv.wire_messages(inline_base64=True),
                        "tools": conv.tools,
                        "parallel_tool_calls": bool(max_parallel_read_calls > 1),
                        "max_tokens": max_tokens,
                        "temperature": temperature,
                        "top_p": top_p,
                    }
                    if seed is not None:
                        payload["seed"] = int(seed)
                    if resolved_provider == "sglang":
                        payload["top_k"] = top_k
                        chat_kwargs: dict[str, Any] = {
                            "enable_thinking": thinking,
                            "preserve_thinking": True,
                        }
                        if reasoning_effort is not None:
                            chat_kwargs["reasoning_effort"] = reasoning_effort
                        payload["chat_template_kwargs"] = chat_kwargs
                    try:
                        resp_json, active_model_url = await _post_llm_with_retry(
                            client,
                            model_url=active_model_url,
                            endpoint_pool=endpoint_pool,
                            payload=payload,
                            headers=llm_headers,
                            max_retries=max_llm_retries,
                            active_url_holder=url_holder,
                        )
                        break
                    except ContextLengthExceededError as ctx_exc:
                        forced_tokens = max(
                            ctx_exc.input_tokens or context_window,
                            context_window,
                        )
                        if overflow_attempt == 0 and conv.maybe_compact(
                            current_tokens=forced_tokens,
                            force=True,
                        ):
                            last_turn_tokens = None
                            logger.info(
                                "Context length exceeded on %s (in=%s max=%s); "
                                "forced 1 compaction and retrying turn %d",
                                episode_key or sid,
                                ctx_exc.input_tokens,
                                ctx_exc.max_context_tokens,
                                turns + 1,
                            )
                            continue
                        error_kind = "context_length_exceeded"
                        reason = "context_length_exceeded"
                        error_msg = str(ctx_exc)
                        resp_json = None
                        break

                if resp_json is None:
                    break

                usage = resp_json.get("usage") or {}
                prompt_toks = int(usage.get("prompt_tokens") or 0)
                comp_toks = int(usage.get("completion_tokens") or 0)
                usage_totals["prompt_tokens"] += prompt_toks
                usage_totals["completion_tokens"] += comp_toks
                prompt_details = usage.get("prompt_tokens_details") or {}
                cached_toks = int(
                    prompt_details.get("cached_tokens")
                    or usage.get("prompt_cache_hit_tokens")
                    or 0
                )
                usage_totals["cached_tokens"] += cached_toks
                if prompt_toks > 0:
                    last_turn_tokens = prompt_toks + comp_toks
                    last_msg_count = len(conv.messages) + 1

                turn_idx = turns  # 0-based, matching RLinf agent_loop.py
                choice = resp_json["choices"][0]
                turns += 1
                msg = choice["message"]
                finish = choice.get("finish_reason")
                raw_tool_calls = msg.get("tool_calls") or []
                wire_tool_calls, parsed_calls = _normalize_tool_calls_for_turn(
                    raw_tool_calls, turn_idx
                )
                clean_content, clean_reasoning = split_inline_thinking(
                    msg.get("content"), msg.get("reasoning_content")
                )
                recovery = None
                if finish == "length":
                    recovery = "response_truncated"
                elif not parsed_calls and (
                    finish == "stop"
                    or (
                        confirm_finish
                        and finish in {None, "tool_calls", "function_call"}
                    )
                ):
                    recovery = "planner_completed"
                recover_for_finish = confirm_finish and recovery == "planner_completed"
                if (
                    (recover_incomplete_decisions or recover_for_finish)
                    and recovery is not None
                    and recovery not in recovery_turns
                    and turns < max_turns
                    and not msg.get("refusal")
                ):
                    recovery_turns[recovery] = turns
                    if recovery == "response_truncated":
                        feedback = (
                            "Your response reached the output limit. The robot stayed in place. "
                            "Use the latest observation and choose one short tool call."
                        )
                    else:
                        conv.append_assistant(
                            content=clean_content,
                            reasoning_content=clean_reasoning
                            if recover_for_finish
                            else None,
                        )
                        if recover_for_finish:
                            no_tool_corrections += 1
                            feedback = "Call one of the available tools for your next decision."
                        else:
                            feedback = (
                                "The native task is still unfinished. Check the last observed result "
                                "and choose one feasible next tool action. If recovery is infeasible, "
                                "you may end the episode."
                            )
                    conv.output_retries += 1
                    conv.append_retry_feedback(feedback)
                    last_turn_tokens = None
                    continue

                conv.append_assistant(
                    content=clean_content,
                    reasoning_content=clean_reasoning,
                    tool_calls=wire_tool_calls or None,
                )
                if finish == "length":
                    error_kind, reason = "response_truncated", "response_truncated"
                    error_msg = "Token limit reached before completing response"
                    break
                if finish not in {None, "stop", "tool_calls", "function_call"}:
                    error_kind, reason = str(finish), str(finish)
                    error_msg = f"Abnormal finish_reason={finish!r}"
                    break
                if not parsed_calls:
                    reason = "planner_completed"
                    break

                malformed_openai_call: str | None = None
                for call in parsed_calls:
                    if not str(call.get("name") or "").strip():
                        malformed_openai_call = "empty_tool_name"
                        break
                    raw_a = call.get("arguments")
                    if isinstance(raw_a, str):
                        try:
                            json.loads(raw_a)
                        except json.JSONDecodeError:
                            malformed_openai_call = "invalid_arguments_json"
                            break
                if malformed_openai_call is not None:
                    _, _, fb_msg = classify_empty_tool_calls(
                        "",
                        thinking_enabled=False,
                        parse_diag=malformed_openai_call,
                    )
                    err_kind, err_msg, _, should_retry = (
                        conv.record_protocol_error_or_retry(
                            "tool_syntax_malformed", fb_msg
                        )
                    )
                    if should_retry:
                        last_turn_tokens = None
                        continue
                    error_kind, error_msg, reason = err_kind, err_msg, err_kind
                    break

                err_kind, err_msg, args_list, should_retry = (
                    conv.validate_or_retry_batch(parsed_calls)
                )
                if err_kind is not None or args_list is None:
                    if should_retry:
                        last_turn_tokens = None
                        continue
                    error_kind, error_msg, reason = (
                        err_kind,
                        err_msg,
                        err_kind or "tool_arguments",
                    )
                    break

                # Never retry non-idempotent /execute mid-episode (matches RLinf):
                # any failure aborts cleanly as InfraEpisodeError so --resume retries.
                try:
                    batch_results = await sim_client.execute_batch(
                        sim_url,
                        sid,
                        [
                            (c["name"], a)
                            for c, a in zip(parsed_calls, args_list, strict=True)
                        ],
                    )
                except SimPoolClientError as exc:
                    names = ",".join(c["name"] for c in parsed_calls)
                    raise InfraEpisodeError(
                        f"Tool {names} transport error on {sim_url}: {exc}",
                        kind="tool_transport",
                    ) from exc

                stop_after_batch = False
                for call, (executed, images) in zip(
                    parsed_calls, batch_results, strict=True
                ):
                    if executed.get("infrastructure_error"):
                        raise InfraEpisodeError(
                            str(executed["infrastructure_error"]),
                            kind="tool_transport",
                        )
                    conv.append_tool_result(
                        tool_name=call["name"],
                        tool_call_id=call["id"],
                        text=executed["text"],
                        images=images,
                    )
                    success = bool(executed["success"])
                    truncated = bool(executed["truncated"])
                    done = bool(executed["done"])
                    if "progress_score" in executed:
                        progress_score = executed.get("progress_score")
                    terminal_fields = _terminal_envelope(executed)
                    if finalize_on_exit and done:
                        if call["name"] == "finish":
                            reason = "model_finish"
                        elif success and not truncated:
                            try:
                                body = json.loads(executed.get("text") or "{}")
                            except ValueError:
                                body = {}
                            rep_steps = body.get("env_steps")
                            if rep_steps is None and isinstance(
                                body.get("final_state"), dict
                            ):
                                rep_steps = body["final_state"].get("env_steps")
                            reason = (
                                "success"
                                if isinstance(rep_steps, int)
                                and rep_steps < max_episode_steps
                                else "environment_step_limit"
                            )
                        else:
                            reason = "environment_step_limit"
                        stop_after_batch = True
                        break
                    if done:
                        break
                if stop_after_batch:
                    break
            else:
                if not done and turns >= max_turns:
                    reason = "request_limit"
                elif success:
                    reason = "success"
                elif truncated:
                    reason = "environment_step_limit"
                elif done:
                    reason = "terminated"
            if finalize_on_exit:
                native_verdict, native_steps, truncated = await _collect_native_verdict(
                    sim_client, sim_url, sid
                )
                success = native_verdict == "success"
        finally:
            try:
                await sim_client.close_session(sim_url, sid)
            except Exception:
                pass
    finally:
        if owns_client:
            await client.aclose()

    if turns == 0:
        raise InfraEpisodeError(
            f"Episode {episode_key or sid} ended with 0 sampled turns ({reason})",
            kind="env_setup",
        )

    termination_reason = reason
    if success and not (finalize_on_exit and error_kind is not None):
        termination_reason = "success"

    chains = conv.export_chains()
    outcome = {
        "episode_key": episode_key,
        "query_id": query_id,
        "pass_idx": pass_idx,
        "environment": conv.environment,
        "task": task,
        "init_state_id": opened.get("init_state_id"),
        "success": success,
        "truncated": truncated,
        "progress_score": progress_score,
        "turns": turns,
        "num_chains": len(chains),
        "termination_reason": termination_reason,
        "error_kind": error_kind,
        "error": error_msg,
        "compaction_count": len(conv.compaction_events),
        "num_images": len(conv.all_images_by_id()),
        "elapsed_s": round(time.perf_counter() - started, 2),
    }
    if native_verdict is not None:
        outcome.update(
            native_verdict=native_verdict,
            env_steps=native_steps,
            no_tool_corrections=no_tool_corrections,
            planner_stop_reason=reason,
        )
    # A simulator-reported terminal envelope decides its own reason and score.
    outcome.update(terminal_fields)

    if recover_incomplete_decisions:
        outcome["recovery_turns"] = recovery_turns

    if output_dir is not None:
        if save_trajectory:
            rollout_config = {
                "max_turns": max_turns,
                "recover_incomplete_decisions": recover_incomplete_decisions,
                "max_tokens": max_tokens,
                "context_window": context_window,
                "max_episode_steps": max_episode_steps,
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k if resolved_provider == "sglang" else None,
                "seed": seed,
                "thinking": thinking,
                "reasoning_effort": reasoning_effort,
                "compaction_tokenizer": (
                    str(token_counter.tokenizer_path)
                    if token_counter is not None
                    else None
                ),
                "image_size": image_size,
                "max_actions_per_call": max_actions_per_call,
                "max_parallel_read_calls": max_parallel_read_calls,
                "max_output_retries": max_output_retries,
                "include_jaw_mm": include_jaw_mm,
                "compaction": (
                    {
                        "strategy": compaction.strategy,
                        "max_messages": compaction.max_messages,
                        "max_tokens": compaction.max_tokens,
                        "context_window": compaction.context_window,
                        "keep_messages": compaction.keep_messages,
                        "keep_recent_images": compaction.keep_recent_images,
                        "keep_recent_thinking": compaction.keep_recent_thinking,
                        "preserve_opening_images": compaction.preserve_opening_images,
                    }
                    if compaction is not None
                    else None
                ),
            }
            _save_episode_atomic(
                ep_dir=output_dir,
                episode_key=episode_key or output_dir.name,
                query_id=query_id or (episode_key or output_dir.name),
                pass_idx=pass_idx,
                conv=conv,
                outcome=outcome,
                model_name=model_name,
                provider=resolved_provider,
                model_url=active_model_url,
                rollout_config=rollout_config,
                usage_totals=usage_totals,
            )
        else:
            _atomic_write_json(output_dir / "outcome.json", outcome)

    return outcome, active_model_url


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-url",
        default=None,
        help="OpenAI-compatible /v1 URL (comma-separated for multi-replica routing)",
    )
    parser.add_argument(
        "--model-urls-file",
        type=Path,
        default=None,
        help="Optional newline-delimited file of /v1 URLs for sticky load balancing",
    )
    parser.add_argument("--model-name", default="policy")
    parser.add_argument(
        "--provider",
        choices=("auto", "sglang", "openai"),
        default="auto",
        help="API dialect: sglang (adds top_k/chat_template_kwargs), openai, or auto",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Optional Bearer API key (prefer --api-key-env to avoid shell history)",
    )
    parser.add_argument(
        "--api-key-env",
        default="OPENAI_API_KEY",
        help="Environment variable holding optional Bearer API key",
    )
    parser.add_argument("--sim-url", required=True, help="SimPoolServer HTTP base URL")
    parser.add_argument("--tasks-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--target-count",
        type=int,
        default=None,
        help="Total trajectories to collect (cycles passes r0, r1... if > shard rows)",
    )
    parser.add_argument(
        "--shard",
        default=None,
        help="Optional intra-task shard '<index>/<total>' (e.g. 0/2 vs 1/2 across teachers)",
    )
    parser.add_argument(
        "--interleave-tasks",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Round-robin across tasks so every task is covered evenly (default: true)",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip episodes already saved in output_dir/episodes/*",
    )
    parser.add_argument(
        "--save-trajectory",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save trajectory.json, compaction snapshots and PNGs for each episode",
    )
    parser.add_argument("--pass-offset", type=int, default=0)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument(
        "--max-turns",
        type=int,
        default=None,
        help="Override per-environment turn budget (default: 100 across all environments)",
    )
    parser.add_argument(
        "--recover-incomplete-decisions",
        action="store_true",
        help="Retry one truncated reply and one premature final reply within the turn budget.",
    )
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument(
        "--context-window",
        type=int,
        default=131072,
        help="Hard context limit matching SGLang --context-length (default: 131072)",
    )
    parser.add_argument(
        "--max-episode-steps",
        type=int,
        default=25000,
        help="Simulator step limit passed to /sessions/open (default: 25000)",
    )
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.90)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional sampling seed forwarded to OpenAI/SGLang API (default: None)",
    )
    parser.add_argument(
        "--thinking",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable reasoning/thinking mode (default: true)",
    )
    parser.add_argument(
        "--reasoning-effort",
        choices=("xhigh", "medium", "low"),
        default=None,
        help="Optional reasoning_effort override for Qwen3.8 SGLang (default: model default)",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=None,
        help="Override per-environment default VLM display size (default: env-specific)",
    )
    parser.add_argument("--max-actions-per-call", type=int, default=4)
    parser.add_argument(
        "--max-parallel-read-calls",
        type=int,
        default=1,
        help="Maximum concurrent Tier-2 readonly (segment/back_project) calls per turn (1 disables parallelism)",
    )
    parser.add_argument(
        "--max-output-retries",
        type=int,
        default=1,
        help="Per-turn protocol validation retry budget matching RLinf (default: 1)",
    )
    parser.add_argument(
        "--include-jaw-mm",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Expose measured physical gripper jaw_mm (mm) in robot state feedback",
    )
    parser.add_argument(
        "--context-management",
        choices=("base", "dynamic"),
        default="dynamic",
        help="History compaction strategy: dynamic (RL-aligned default) or base",
    )
    parser.add_argument(
        "--compaction-max-tokens",
        type=int,
        default=None,
        help="Token trigger for history compaction (default: 115000 for dynamic under 128K context)",
    )
    parser.add_argument("--keep-messages", type=int, default=10)
    parser.add_argument("--keep-recent-images", type=int, default=4)
    parser.add_argument("--keep-recent-thinking", type=int, default=4)
    parser.add_argument(
        "--preserve-opening-images",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Preserve step-0 opening images during dynamic compaction (default: true)",
    )
    parser.add_argument(
        "--compaction-tokenizer",
        type=Path,
        default=None,
        help="Optional HF tokenizer dir (e.g. Qwen3.5-4B) for exact Qwen token compaction counting",
    )
    parser.add_argument("--request-timeout-s", type=float, default=900.0)
    parser.add_argument("--max-llm-retries", type=int, default=8)
    parser.add_argument("--max-infra-retries", type=int, default=3)
    parser.add_argument("--record-artifacts", action="store_true")
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    model_urls = parse_model_urls(args.model_url, args.model_urls_file)
    api_key = args.api_key or (
        os.environ.get(args.api_key_env) if args.api_key_env else None
    )
    resolved_provider = detect_provider(
        args.provider,
        model_name=args.model_name,
        model_urls=model_urls,
        api_key=api_key,
    )
    shard_idx, num_shards = parse_shard_spec(args.shard)

    rows = [
        json.loads(line)
        for line in args.tasks_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    schedule = build_episode_schedule(
        rows,
        interleave_tasks=args.interleave_tasks,
        shard_index=shard_idx,
        num_shards=num_shards,
        target_count=args.target_count,
        limit=args.limit,
        pass_offset=args.pass_offset,
    )

    compaction_max_tokens = args.compaction_max_tokens
    compaction_max_messages: int | None = 80
    if args.context_management == "dynamic":
        compaction_max_messages = None
        if compaction_max_tokens is None:
            compaction_max_tokens = 115000
    compaction = CompactionConfig(
        strategy=args.context_management,
        max_messages=compaction_max_messages,
        keep_messages=args.keep_messages,
        context_window=args.context_window,
        max_tokens=compaction_max_tokens,
        keep_recent_images=args.keep_recent_images,
        keep_recent_thinking=args.keep_recent_thinking,
        preserve_opening_images=args.preserve_opening_images,
    )

    token_counter = (
        CompactionTokenCounter(args.compaction_tokenizer)
        if args.compaction_tokenizer is not None
        else None
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    completed = (
        _load_completed_episodes(args.output_dir, save_trajectory=args.save_trajectory)
        if args.resume
        else {}
    )
    pending = [item for item in schedule if item["episode_key"] not in completed]

    logger.info(
        "Rollout starting: model=%s provider=%s endpoints=%d sim=%s concurrency=%d "
        "scheduled=%d resumed=%d pending=%d shard=%d/%d compaction=%s(max_tok=%s,ctx=%d,tok_counter=%s)",
        args.model_name,
        resolved_provider,
        len(model_urls),
        args.sim_url,
        args.concurrency,
        len(schedule),
        len(schedule) - len(pending),
        len(pending),
        shard_idx,
        num_shards,
        compaction.strategy,
        compaction.token_trigger,
        args.context_window,
        bool(token_counter),
    )

    pool = EndpointPool(model_urls)
    manifest_path = args.output_dir / "manifest.jsonl"
    infra_err_path = args.output_dir / "infra_errors.jsonl"
    write_lock = asyncio.Lock()
    sem = asyncio.Semaphore(args.concurrency)
    resumed_rewards: list[float] = []
    for item in schedule:
        record = completed.get(item["episode_key"]) or {}
        reward = _finite_reward(record.get("reward"))
        if reward is not None:
            resumed_rewards.append(reward)
    stats = {
        "done": len(schedule) - len(pending),
        "solved": sum(
            1
            for item in schedule
            if item["episode_key"] in completed
            and completed[item["episode_key"]].get("success")
        ),
        "rewarded": len(resumed_rewards),
        "reward_sum": sum(resumed_rewards),
        "infra_errors": 0,
        "turns_sum": 0,
        "new_done": 0,
        "started_at": time.perf_counter(),
    }

    async def _run_all() -> list[dict[str, Any]]:
        limits = httpx.Limits(
            max_connections=max(64, args.concurrency * 4),
            max_keepalive_connections=max(32, args.concurrency * 2),
            keepalive_expiry=30.0,
        )
        async with httpx.AsyncClient(
            timeout=args.request_timeout_s,
            trust_env=False,
            limits=limits,
        ) as client:

            async def _one(item: dict[str, Any]) -> dict[str, Any] | None:
                ep_key = item["episode_key"]
                ep_dir = args.output_dir / "episodes" / ep_key
                async with sem:
                    chosen_url = pool.acquire()
                    url_holder = [chosen_url]
                    try:
                        outcome, final_url = await run_episode(
                            model_url=chosen_url,
                            model_name=args.model_name,
                            sim_url=args.sim_url,
                            task=item["task"],
                            max_turns=args.max_turns,
                            recover_incomplete_decisions=args.recover_incomplete_decisions,
                            max_tokens=args.max_tokens,
                            context_window=args.context_window,
                            max_episode_steps=args.max_episode_steps,
                            temperature=args.temperature,
                            top_p=args.top_p,
                            top_k=args.top_k,
                            seed=args.seed,
                            thinking=args.thinking,
                            reasoning_effort=args.reasoning_effort,
                            compaction=compaction,
                            token_counter=token_counter,
                            image_size=args.image_size,
                            max_actions_per_call=args.max_actions_per_call,
                            max_parallel_read_calls=args.max_parallel_read_calls,
                            max_output_retries=args.max_output_retries,
                            include_jaw_mm=args.include_jaw_mm,
                            record_artifacts=args.record_artifacts,
                            output_dir=ep_dir,
                            request_timeout_s=args.request_timeout_s,
                            api_key=api_key,
                            provider=resolved_provider,
                            max_llm_retries=args.max_llm_retries,
                            max_infra_retries=args.max_infra_retries,
                            save_trajectory=args.save_trajectory,
                            episode_key=ep_key,
                            query_id=item["query_id"],
                            pass_idx=item["pass_idx"],
                            client=client,
                            endpoint_pool=pool,
                            active_url_holder=url_holder,
                        )
                        url_holder[0] = final_url
                    except Exception as exc:
                        err_rec = {
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                            "episode_key": ep_key,
                            "query_id": item["query_id"],
                            "endpoint": url_holder[0],
                            "error_type": type(exc).__name__,
                            "error_kind": getattr(exc, "kind", None),
                            "error": str(exc),
                        }
                        async with write_lock:
                            stats["infra_errors"] += 1
                            with infra_err_path.open("a", encoding="utf-8") as fh:
                                fh.write(json.dumps(err_rec, ensure_ascii=False) + "\n")
                        logger.error(
                            "Episode %s failed with infra error (%s: %s); skipped so --resume can retry",
                            ep_key,
                            type(exc).__name__,
                            exc,
                        )
                        return None
                    finally:
                        pool.release(url_holder[0])

                manifest_rec = {
                    "episode_key": ep_key,
                    "query_id": item["query_id"],
                    "pass_idx": item["pass_idx"],
                    "environment": outcome["environment"],
                    "success": bool(outcome["success"]),
                    "turns": int(outcome["turns"]),
                    "num_chains": int(outcome.get("num_chains", 1)),
                    "compaction_count": int(outcome.get("compaction_count", 0)),
                    "termination_reason": outcome["termination_reason"],
                    "error_kind": outcome["error_kind"],
                    "elapsed_s": outcome["elapsed_s"],
                    "trajectory_path": (
                        f"episodes/{ep_key}/trajectory.json"
                        if args.save_trajectory
                        else None
                    ),
                }
                if "reward" in outcome:
                    manifest_rec["reward"] = outcome["reward"]
                if "canvas_sha256" in outcome:
                    manifest_rec["canvas_sha256"] = outcome["canvas_sha256"]
                async with write_lock:
                    with manifest_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(manifest_rec, ensure_ascii=False) + "\n")
                    completed[ep_key] = manifest_rec
                    stats["done"] += 1
                    stats["new_done"] += 1
                    stats["turns_sum"] += int(outcome["turns"])
                    if outcome["success"]:
                        stats["solved"] += 1
                    if "reward" in outcome:
                        stats["rewarded"] += 1
                        stats["reward_sum"] += outcome["reward"]
                    if stats["new_done"] % 10 == 0 or stats["done"] == len(schedule):
                        elapsed = max(1e-6, time.perf_counter() - stats["started_at"])
                        rate_hr = 3600.0 * stats["new_done"] / elapsed
                        logger.info(
                            "Progress %d/%d (solved=%d %.1f%%, avg_turns=%.1f, "
                            "throughput=%.1f ep/hr, infra_errors=%d)",
                            stats["done"],
                            len(schedule),
                            stats["solved"],
                            100.0 * stats["solved"] / max(stats["done"], 1),
                            stats["turns_sum"] / max(stats["new_done"], 1),
                            rate_hr,
                            stats["infra_errors"],
                        )
                return outcome

            raw_results = await asyncio.gather(*(_one(item) for item in pending))
            return [r for r in raw_results if r is not None]

    new_results = asyncio.run(_run_all())
    all_records = [
        completed[item["episode_key"]]
        for item in schedule
        if item["episode_key"] in completed
    ]
    solved = sum(bool(r.get("success")) for r in all_records)
    summary = {
        "model_name": args.model_name,
        "provider": resolved_provider,
        "scheduled": len(schedule),
        "episodes_completed": len(all_records),
        "episodes_new": len(new_results),
        "infra_errors": stats["infra_errors"],
        "solved": solved,
        "success_rate": solved / max(len(all_records), 1),
        "results": all_records,
    }
    if stats["rewarded"] > 0:
        summary["rewarded_episodes"] = stats["rewarded"]
        summary["mean_reward"] = stats["reward_sum"] / stats["rewarded"]
    _atomic_write_json(args.output_dir / "summary.json", summary)
    logger.info(
        "Rollout complete: %d/%d completed (%d solved, %.1f%%, %d infra errors)",
        len(all_records),
        len(schedule),
        solved,
        100.0 * summary["success_rate"],
        stats["infra_errors"],
    )
