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

"""Shared vision-language inference and operator control for real robot episodes."""

from __future__ import annotations

import json
import queue
import re
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx

from robots.rl.envs.registry import default_max_turns
from robots.rl.llm_client import (
    ContextLengthExceededError,
    _normalize_tool_calls_for_turn,
    _parse_context_length_error,
    detect_provider,
    split_inline_thinking,
)
from robots.rl.protocol.conversation import (
    CompactionConfig,
    EpisodeConversation,
    estimate_logical_tokens,
)
from robots.rl.protocol.validation import classify_empty_tool_calls
from robots.rl.toolkit import RLToolkit, openai_tool_schemas, render_prompts
from rpent.utils.logging import get_logger

if TYPE_CHECKING:
    from components.models.sam3.client import Sam3Client

logger = get_logger("real_robot_runner")

_VLM_RETRY_DELAYS_S = (0.5, 1.0)
_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_FUNCTION_RE = re.compile(r"\s*<function=([^<>\s]+)>(.*?)</function>\s*", re.DOTALL)
_PARAM_RE = re.compile(r"\s*<parameter=([^<>\s]+)>(.*?)</parameter>", re.DOTALL)


def _coerce_qwen35_arg(value: str, schema: dict[str, Any]) -> Any:
    """Mirror RLinf ``Qwen35ToolCallParser._argument`` without permissive coercion."""
    value = value.removeprefix("\n").removesuffix("\n")
    types = schema.get("type", [])
    if isinstance(types, str):
        types = [types]
    for key in ("anyOf", "oneOf"):
        for branch in schema.get(key, []):
            kind = branch.get("type")
            if isinstance(kind, str):
                types = [*types, kind]
    if "null" in types and value in {"null", "None"}:
        return None
    if not types or "string" in types:
        return value
    if "boolean" in types and value.lower() in {"true", "false"}:
        return value.lower() == "true"
    try:
        parsed = json.loads(value)
        json.dumps(parsed, allow_nan=False)
        return parsed
    except ValueError:
        return value


def parse_inline_tool_calls(
    response_text: str | None,
    *,
    tools: list[dict[str, Any]] | None = None,
) -> tuple[str, list[dict[str, Any]], str | None]:
    """Parse raw SGLang ``<tool_call>`` blocks when ``message.tool_calls`` is empty.

    Matches RLinf ``Qwen35ToolCallParser`` (``<function=NAME><parameter=K>V</parameter></function>``)
    byte-for-byte, and also accepts JSON ``<tool_call>{"name": ..., "arguments": ...}</tool_call>``.
    Returns ``(stripped_content, raw_openai_tool_calls, error_tag_or_None)``.
    """
    if not response_text:
        return "", [], None
    matches = list(_TOOL_CALL_RE.finditer(response_text))
    remainder = _TOOL_CALL_RE.sub("", response_text).strip()
    if "<tool_call>" in remainder or "</tool_call>" in remainder:
        return response_text, [], "unclosed_tool_call"
    if not matches:
        return response_text, [], None

    schemas = {
        t["function"]["name"]: t["function"].get("parameters", {})
        for t in (tools or [])
        if isinstance(t, dict)
        and t.get("type") == "function"
        and isinstance(t.get("function"), dict)
    }
    raw_calls: list[dict[str, Any]] = []
    for match in matches:
        inner = match.group(1)
        fn_match = _FUNCTION_RE.fullmatch(inner)
        if fn_match is not None:
            name, body = fn_match.groups()
            props = schemas.get(name, {}).get("properties", {})
            arguments: dict[str, Any] = {}
            pos = 0
            while body[pos:].strip():
                pm = _PARAM_RE.match(body, pos)
                if pm is None:
                    return response_text, [], "malformed_parameter_tag"
                k, v = pm.groups()
                if k in arguments:
                    return response_text, [], "duplicate_parameter"
                arguments[k] = _coerce_qwen35_arg(v, props.get(k, {}))
                pos = pm.end()
            raw_calls.append(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": json.dumps(arguments, ensure_ascii=False),
                    },
                }
            )
            continue

        # Fallback: JSON-formatted <tool_call>{"name": ..., "arguments": ...}</tool_call>
        try:
            parsed_json = json.loads(inner.strip())
            if not isinstance(parsed_json, dict) or "name" not in parsed_json:
                return response_text, [], "malformed_function_tag"
            fn_name = str(parsed_json["name"])
            fn_args = parsed_json.get("arguments", {})
            args_str = (
                fn_args
                if isinstance(fn_args, str)
                else json.dumps(fn_args, ensure_ascii=False)
            )
            raw_calls.append(
                {
                    "type": "function",
                    "function": {"name": fn_name, "arguments": args_str},
                }
            )
        except Exception:
            return response_text, [], "malformed_function_tag"

    return remainder, raw_calls, None


class _OperatorMonitor:
    """Non-blocking stdin listener allowing operator completion or abort at any turn."""

    def __init__(self, *, enabled: bool) -> None:
        self._enabled = enabled
        self._events: queue.Queue[str] = queue.Queue()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if not self._enabled or not sys.stdin.isatty():
            return
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                line = sys.stdin.readline()
            except Exception:
                return
            if not line:
                return
            cmd = line.strip().lower()
            if cmd in {"s", "success", "done", "ok"}:
                self._events.put("success")
                return
            if cmd in {"f", "fail", "q", "quit", "stop", "abort"}:
                self._events.put("fail")
                return

    def poll(self) -> str | None:
        try:
            return self._events.get_nowait()
        except queue.Empty:
            return None

    def stop(self) -> None:
        self._stop.set()


def build_sam3_client(
    endpoint: str | None, timeout_s: float = 30.0
) -> Sam3Client | None:
    """Create a segmentation client only when an endpoint is configured."""
    if not endpoint:
        return None
    from components.models.sam3.client import Sam3Client
    from rpent.utils.rpc import make_rpc_client

    return Sam3Client(make_rpc_client(endpoint), timeout_s=timeout_s)


def _call_vlm(
    client: httpx.Client,
    *,
    model_url: str,
    model_name: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    temperature: float,
    top_p: float,
    max_tokens: int,
    parallel_tool_calls: bool = True,
    thinking: bool = True,
    top_k: int = 20,
    seed: int | None = None,
    provider: str = "auto",
    api_key: str | None = None,
) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    resolved_provider = detect_provider(
        provider,  # type: ignore[arg-type]
        model_name=model_name,
        model_urls=[model_url],
        api_key=api_key,
    )
    payload: dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "tools": tools,
        "parallel_tool_calls": bool(parallel_tool_calls),
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
    }
    if seed is not None:
        payload["seed"] = int(seed)
    if resolved_provider == "sglang":
        payload["top_k"] = int(top_k)
        payload["chat_template_kwargs"] = {
            "enable_thinking": bool(thinking),
            "preserve_thinking": True,
        }
    # Only the model request can be replayed. Tool dispatch stays outside this loop.
    for attempt in range(len(_VLM_RETRY_DELAYS_S) + 1):
        try:
            resp = client.post(
                f"{model_url.rstrip('/')}/chat/completions",
                headers=headers,
                json=payload,
            )
            break
        except (httpx.RemoteProtocolError, httpx.NetworkError) as exc:
            if attempt == len(_VLM_RETRY_DELAYS_S):
                raise
            delay = _VLM_RETRY_DELAYS_S[attempt]
            logger.warning(
                "VLM request failed (%s: %s). Retrying inference only in %.1fs (%d/%d)",
                type(exc).__name__,
                exc,
                delay,
                attempt + 1,
                len(_VLM_RETRY_DELAYS_S),
            )
            time.sleep(delay)
    if resp.status_code == 400:
        ctx_err = _parse_context_length_error(resp.text)
        if ctx_err is not None:
            raise ctx_err
    resp.raise_for_status()
    return resp.json()


def run_toolkit_episode(
    toolkit: RLToolkit,
    inf: dict[str, Any],
    *,
    task: str,
    observe_only: bool = False,
    max_turns_override: int | None = None,
    output_dir: Path | None = None,
    api_key: str | None = None,
    close_env: bool = True,
    rollout_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one episode and close the toolkit. Set close_env=False for a caller-owned backend."""
    hw_env = toolkit._primitives.env
    vlm_error: httpx.HTTPError | None = None
    monitor = None
    loop_ready = False
    try:
        env_name = toolkit.environment
        raw_max_turns = (
            max_turns_override
            if max_turns_override is not None
            else inf.get("max_turns")
        )
        max_turns = (
            int(raw_max_turns)
            if raw_max_turns is not None
            else default_max_turns(env_name)
        )
        max_output_retries = int(inf.get("max_output_retries", 1))
        max_parallel_read_calls = int(inf.get("max_parallel_read_calls", 1))
        thinking_enabled = bool(inf.get("thinking", True))
        temperature = float(inf.get("temperature", 0.6))
        top_p = float(inf.get("top_p", 0.90))
        top_k = int(inf.get("top_k", 20))
        raw_seed = inf.get("seed", None)
        seed: int | None = None if raw_seed is None else int(raw_seed)
        provider_mode = str(inf.get("provider", "auto"))
        resolved_provider = detect_provider(
            provider_mode,  # type: ignore[arg-type]
            model_name=str(inf.get("model_name", "")),
            model_urls=[str(inf.get("model_url", ""))],
            api_key=api_key,
        )
        max_response_tokens = int(inf.get("max_tokens", 8192))
        context_window = int(inf.get("context_window", 131072))
        compaction_max_tokens = int(inf.get("compaction_max_tokens", 115000))
        keep_messages = int(inf.get("keep_messages", 10))
        keep_recent_images = int(inf.get("keep_recent_images", 4))
        keep_recent_thinking = int(inf.get("keep_recent_thinking", 4))
        preserve_opening_images = bool(inf.get("preserve_opening_images", True))
        compaction_cfg = CompactionConfig(
            strategy="dynamic",
            max_messages=None,
            context_window=context_window,
            max_tokens=compaction_max_tokens,
            keep_messages=keep_messages,
            keep_recent_images=keep_recent_images,
            keep_recent_thinking=keep_recent_thinking,
            preserve_opening_images=preserve_opening_images,
        )
        sys_prompt, usr_msg = render_prompts(
            toolkit.environment,
            reasoning=toolkit.reasoning,
            max_actions_per_call=toolkit.max_actions_per_call,
            max_parallel_read_calls=max_parallel_read_calls,
            include_jaw_mm=toolkit.include_jaw_mm,
        )
        tools = openai_tool_schemas(toolkit.list_tools())
        init_obs = toolkit.initial_observation()
        init_cameras = [str(item["camera"]) for item in init_obs.data.get("images", [])]
        conv = EpisodeConversation(
            system_prompt=sys_prompt,
            user_message=usr_msg,
            initial_observation_text=init_obs.to_text(),
            tools=tools,
            environment=toolkit.environment,
            max_output_retries=max_output_retries,
            max_parallel_read_calls=max_parallel_read_calls,
            initial_images=list(init_obs.images),
            initial_image_cameras=init_cameras,
            compaction=compaction_cfg,
        )

        confirm_active = (
            getattr(toolkit._primitives, "_confirm_move_fn", None) is not None
        )
        monitor = _OperatorMonitor(enabled=(not confirm_active and not observe_only))
        monitor.start()
        logger.info(
            f"[{env_name}] Started | task={task!r} | "
            f"max_turns={max_turns} | max_response_tokens={max_response_tokens} | "
            f"sampling=(T={temperature}, top_p={top_p}, top_k={top_k}, seed={seed}) | "
            f"confirm_before_move={confirm_active} | observe_only={observe_only}",
        )
        logger.info(
            f"[{env_name}] Initial state (cm): {json.dumps(init_obs.data.get('state'))}",
        )
        if not confirm_active and not observe_only:
            logger.info(
                f"[{env_name}] Operator controls: type 's' + Enter (success), "
                "'f' + Enter (fail/stop), or Ctrl+C (abort).",
            )

        started = time.perf_counter()
        stop_reason = (
            "observe_only" if (observe_only and max_turns <= 0) else "max_turns"
        )
        turns_run = 0
        usage_totals = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cached_tokens": 0,
        }
        last_turn_tokens: int | None = None
        last_msg_count = len(conv.messages)

        def _measure_prompt_tokens() -> int | None:
            if last_turn_tokens is not None:
                delta_msgs = conv.messages[last_msg_count:]
                return last_turn_tokens + estimate_logical_tokens(delta_msgs)
            return None

        loop_ready = True
        # Physical action batches can outlast the inference server's idle timeout.
        with httpx.Client(
            timeout=600.0,
            trust_env=False,
            limits=httpx.Limits(max_keepalive_connections=0),
        ) as client:
            for turn_idx in range(max_turns):
                ev = monitor.poll()
                if ev is not None:
                    toolkit._primitives.mark_operator_complete(
                        success=(ev == "success")
                    )
                    stop_reason = f"operator_{ev}"
                    break
                if toolkit._primitives.ended:
                    stop_reason = (
                        "operator_complete" if toolkit.solved() else "truncated"
                    )
                    break

                # Stage 1: Proactive compaction aligned with rollout.py / RLinf.
                est_current_tokens = _measure_prompt_tokens()
                if conv.maybe_compact(current_tokens=est_current_tokens):
                    last_turn_tokens = None

                # Stage 2: Hard context_window - prompt_tokens < max_response_tokens guard
                # with at most 1 forced compaction (never clamping max_tokens).
                resp: dict[str, Any] | None = None
                for overflow_attempt in range(2):
                    prompt_tokens_est = _measure_prompt_tokens()
                    if prompt_tokens_est is None:
                        prompt_tokens_est = conv.estimate_tokens()
                    if context_window - prompt_tokens_est < max_response_tokens:
                        if overflow_attempt == 0 and conv.maybe_compact(
                            current_tokens=max(prompt_tokens_est, context_window),
                            force=True,
                        ):
                            last_turn_tokens = None
                            continue
                        stop_reason = "context_length_exceeded"
                        resp = None
                        break

                    messages = conv.wire_messages(inline_base64=True)
                    try:
                        resp = _call_vlm(
                            client,
                            model_url=str(inf["model_url"]),
                            model_name=str(inf["model_name"]),
                            messages=messages,
                            tools=tools,
                            temperature=temperature,
                            top_p=top_p,
                            max_tokens=max_response_tokens,
                            parallel_tool_calls=bool(max_parallel_read_calls > 1),
                            thinking=thinking_enabled,
                            top_k=top_k,
                            seed=seed,
                            provider=provider_mode,
                            api_key=api_key,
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
                                "Context length exceeded on turn %d (in=%s max=%s); "
                                "forced 1 compaction and retrying",
                                turn_idx + 1,
                                ctx_exc.input_tokens,
                                ctx_exc.max_context_tokens,
                            )
                            continue
                        stop_reason = "context_length_exceeded"
                        resp = None
                        break
                    except httpx.HTTPError as exc:
                        vlm_error = exc
                        stop_reason = "vlm_error"
                        logger.exception(
                            "Inference failed on turn %d after %d environment steps",
                            turn_idx + 1,
                            toolkit._primitives.env_steps,
                        )
                        break

                if resp is None:
                    break

                usage = resp.get("usage") or {}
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

                turns_run += 1
                choice = resp["choices"][0]
                msg = choice["message"]
                finish_reason = choice.get("finish_reason")
                clean_content, reasoning = split_inline_thinking(
                    msg.get("content"), msg.get("reasoning_content")
                )
                raw_content = clean_content or ""
                raw_calls = list(msg.get("tool_calls") or [])
                inline_parse_err: str | None = None
                if not raw_calls and raw_content:
                    raw_content, raw_calls, inline_parse_err = parse_inline_tool_calls(
                        raw_content, tools=tools
                    )
                wire_calls, parsed_calls = _normalize_tool_calls_for_turn(
                    raw_calls, turn_idx
                )
                if reasoning:
                    preview = reasoning.replace("\n", " ")[:220]
                    logger.info(f"[Turn {turns_run} Think] {preview}...")

                conv.append_assistant(
                    content=raw_content,
                    reasoning_content=reasoning,
                    tool_calls=wire_calls or None,
                )
                if finish_reason == "length":
                    stop_reason = "response_truncated"
                    break
                if finish_reason not in {None, "stop", "tool_calls", "function_call"}:
                    stop_reason = str(finish_reason)
                    break

                if not parsed_calls:
                    if inline_parse_err is not None:
                        err_kind, _, err_msg = classify_empty_tool_calls(
                            raw_content,
                            thinking_enabled=False,
                            parse_diag=inline_parse_err,
                        )
                    else:
                        full_raw = str(msg.get("content") or "")
                        missing_think = bool(
                            thinking_enabled
                            and not reasoning
                            and "<think>" in full_raw
                            and "</think>" not in full_raw
                        )
                        err_kind, _, err_msg = classify_empty_tool_calls(
                            raw_content,
                            thinking_enabled=False,
                            parse_diag="missing_think_end" if missing_think else None,
                        )
                    if err_kind == "tool_syntax_malformed":
                        _, _, _, should_retry = conv.record_protocol_error_or_retry(
                            err_kind, err_msg
                        )
                        if should_retry:
                            last_turn_tokens = None
                            continue
                        stop_reason = err_kind
                        break
                    # Clean plain-text reply without tool calls: stop cleanly with
                    # planner_completed (100% aligned with harness-v2-rl RL & rollout.py).
                    if not observe_only and sys.stdin.isatty():
                        ev = monitor.poll() if monitor is not None else None
                        if ev is not None:
                            toolkit._primitives.mark_operator_complete(
                                success=(ev == "success")
                            )
                            stop_reason = f"operator_{ev}"
                            break
                        if confirm_active:
                            op = (
                                input(
                                    "[Operator] Planner completed ('s'=mark success, "
                                    "'f'/Enter=mark fail): "
                                )
                                .strip()
                                .lower()
                            )
                            if op in {"s", "success"}:
                                toolkit._primitives.mark_operator_complete(success=True)
                                stop_reason = "operator_success"
                                break
                            if op in {"f", "fail", "q", "quit"}:
                                toolkit._primitives.mark_operator_complete(
                                    success=False
                                )
                                stop_reason = "operator_fail"
                                break
                    stop_reason = "planner_completed"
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
                    err_kind, _, _, should_retry = conv.record_protocol_error_or_retry(
                        "tool_syntax_malformed", fb_msg
                    )
                    if should_retry:
                        last_turn_tokens = None
                        continue
                    stop_reason = err_kind
                    break

                err_kind, err_msg, args_list, should_retry = (
                    conv.validate_or_retry_batch(parsed_calls)
                )
                if err_kind is not None or args_list is None:
                    logger.info(
                        f"[Turn {turns_run} ProtocolRetry] kind={err_kind} msg={err_msg}",
                    )
                    if should_retry:
                        last_turn_tokens = None
                        continue
                    stop_reason = err_kind or "tool_arguments"
                    break

                if observe_only and any(
                    c["name"] == "execute_actions" for c in parsed_calls
                ):
                    logger.info(
                        f"[Turn {turns_run} ObserveOnly] Halting before physical motion: "
                        f"{json.dumps(parsed_calls, ensure_ascii=False)}",
                    )
                    stop_reason = "observe_only_before_action"
                    break

                if len(parsed_calls) > 1:
                    ev = monitor.poll()
                    if ev is not None:
                        toolkit._primitives.mark_operator_complete(
                            success=(ev == "success")
                        )
                        stop_reason = f"operator_{ev}"
                        break
                    for call, args in zip(parsed_calls, args_list, strict=True):
                        logger.info(
                            f"[Turn {turns_run}] tool={call['name']} args={json.dumps(args)}",
                        )
                    batch_results = toolkit.execute_readonly_batch(
                        [
                            (c["name"], a)
                            for c, a in zip(parsed_calls, args_list, strict=True)
                        ]
                    )
                    for call, tool_res in zip(parsed_calls, batch_results, strict=True):
                        logger.info(
                            f"[Turn {turns_run} Result] {call['name']} -> {tool_res.to_text()[:260]}",
                        )
                        conv.append_tool_result(
                            tool_call_id=call["id"],
                            tool_name=call["name"],
                            text=tool_res.to_text(),
                            images=list(tool_res.images),
                        )
                else:
                    call = parsed_calls[0]
                    args = args_list[0]
                    ev = monitor.poll()
                    if ev is not None:
                        toolkit._primitives.mark_operator_complete(
                            success=(ev == "success")
                        )
                        stop_reason = f"operator_{ev}"
                        break
                    logger.info(
                        f"[Turn {turns_run}] tool={call['name']} args={json.dumps(args)}",
                    )
                    tool_res = toolkit.execute_tool(call["name"], args)
                    logger.info(
                        f"[Turn {turns_run} Result] {call['name']} -> {tool_res.to_text()[:260]}",
                    )
                    conv.append_tool_result(
                        tool_call_id=call["id"],
                        tool_name=call["name"],
                        text=tool_res.to_text(),
                        images=list(tool_res.images),
                    )
                if toolkit.infrastructure_error is not None:
                    stop_reason = "infrastructure_error"
                    logger.error("Stopping episode: %s", toolkit.infrastructure_error)
                    break
                if toolkit._primitives.ended:
                    stop_reason = (
                        "operator_complete" if toolkit.solved() else "truncated"
                    )
                    break
                if stop_reason.startswith("operator_") or stop_reason.startswith(
                    "observe_only"
                ):
                    break
                if confirm_active and sys.stdin.isatty():
                    op = (
                        input(
                            "[Operator] Enter=continue, 's'=mark success & finish, "
                            "'f'=mark fail & finish: "
                        )
                        .strip()
                        .lower()
                    )
                    if op in {"s", "success"}:
                        toolkit._primitives.mark_operator_complete(success=True)
                        stop_reason = "operator_success"
                        break
                    if op in {"f", "fail", "q", "quit"}:
                        toolkit._primitives.mark_operator_complete(success=False)
                        stop_reason = "operator_fail"
                        break
    except KeyboardInterrupt:
        if not loop_ready:
            raise
        toolkit._primitives.mark_operator_complete(success=False)
        stop_reason = "keyboard_interrupt"
    finally:
        if monitor is not None:
            monitor.stop()
        # An artifact write failure must not mask the episode error or skip hardware cleanup.
        failed = vlm_error is not None or sys.exc_info()[0] is not None
        try:
            toolkit.close()
        except Exception:
            if not failed:
                raise
            logger.exception("Failed to close toolkit after episode error")
        finally:
            close_hw = getattr(hw_env, "close", None) if close_env else None
            if callable(close_hw):
                try:
                    close_hw()
                except Exception:
                    logger.exception("Failed to close hardware backend")

    rollout_config = {
        **(rollout_metadata or {}),
        "max_turns": max_turns,
        "max_tokens": max_response_tokens,
        "context_window": context_window,
        "max_actions_per_call": toolkit.max_actions_per_call,
        "max_parallel_read_calls": max_parallel_read_calls,
        "max_output_retries": max_output_retries,
        "thinking": thinking_enabled,
        "include_jaw_mm": toolkit.include_jaw_mm,
        "sampling": {
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k if resolved_provider == "sglang" else None,
            "seed": seed,
        },
        "compaction": {
            "strategy": compaction_cfg.strategy,
            "max_messages": compaction_cfg.max_messages,
            "context_window": compaction_cfg.context_window,
            "max_tokens": compaction_cfg.max_tokens,
            "keep_messages": compaction_cfg.keep_messages,
            "keep_recent_images": compaction_cfg.keep_recent_images,
            "keep_recent_thinking": compaction_cfg.keep_recent_thinking,
            "preserve_opening_images": compaction_cfg.preserve_opening_images,
        },
    }
    outcome = {
        "environment": toolkit.environment,
        "model_name": str(inf.get("model_name", "")),
        "task": task,
        "success": bool(toolkit.solved()),
        "stop_reason": stop_reason,
        "turns": turns_run,
        "env_steps": toolkit._primitives.env_steps,
        "compaction_count": len(conv.compaction_events),
        "usage": dict(usage_totals),
        "rollout_config": rollout_config,
        "elapsed_s": round(time.perf_counter() - started, 2),
    }
    if vlm_error is not None:
        outcome["vlm_error"] = {
            "turn": turns_run + 1,
            "type": type(vlm_error).__name__,
            "message": str(vlm_error),
        }
    if output_dir is not None:
        (output_dir / "outcome.json").write_text(
            json.dumps(outcome, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (output_dir / "conversation.json").write_text(
            json.dumps(
                conv.wire_messages(inline_base64=False),
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    logger.info(f"[{env_name}] Finished: {json.dumps(outcome)}")
    if vlm_error is not None:
        raise vlm_error
    return outcome
