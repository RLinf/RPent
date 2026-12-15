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

"""Collect single episodes and export R1 data."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
from pathlib import Path
from typing import Any

from rpent.r1 import task_json


async def _collect(args: argparse.Namespace) -> dict[str, Any]:
    import httpx

    from rpent.r1.compaction import R1_CONTEXT, CompactionConfig
    from rpent.r1.recording import collect_episode

    compaction = R1_CONTEXT if args.context_policy == "r1" else None
    if args.compaction:
        compaction = CompactionConfig(**args.compaction)
    tokenizer = None
    if args.tokenizer:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    async with httpx.AsyncClient(timeout=args.request_timeout) as http:
        return await collect_episode(
            http,
            endpoint=args.endpoint,
            model_url=args.model_url,
            model=args.model,
            task=args.task,
            output=args.output,
            max_turns=args.max_turns,
            sglang=args.sglang,
            tokenizer=tokenizer,
            sampling_seed=args.sampling_seed,
            max_tokens=args.max_tokens,
            max_episode_steps=args.max_episode_steps,
            api_key=os.environ.get("OPENAI_API_KEY"),
            compaction=compaction,
            include_jaw_mm=args.include_jaw_mm,
        )


def main() -> None:
    """Collect or export R1 episodes using assigned endpoints."""
    parser = argparse.ArgumentParser(prog="rpent-r1")
    commands = parser.add_subparsers(dest="command", required=True)
    collect = commands.add_parser(
        "collect", help="Record one task using an existing model and simulator"
    )
    collect.add_argument("--endpoint", required=True, help="Assigned simulator URL")
    collect.add_argument(
        "--model-url", required=True, help="OpenAI-compatible API base, including /v1"
    )
    collect.add_argument("--model", required=True)
    collect.add_argument(
        "--task", type=task_json, required=True, help="Episode task as JSON"
    )
    collect.add_argument("--output", type=Path, required=True)
    collect.add_argument(
        "--sglang", action="store_true", help="Send SGLang top-k and thinking options"
    )
    collect.add_argument(
        "--tokenizer",
        type=Path,
        help="Local Qwen3.5 tokenizer for context accounting (requires transformers)",
    )
    collect.add_argument("--sampling-seed", type=int)
    collect.add_argument("--max-turns", type=int, default=40)
    collect.add_argument("--max-tokens", type=int, default=8192)
    collect.add_argument("--max-episode-steps", type=int, default=10000)
    collect.add_argument("--request-timeout", type=float, default=600)
    collect.add_argument(
        "--include-jaw-mm", action=argparse.BooleanOptionalAction, default=True
    )
    history = collect.add_mutually_exclusive_group()
    history.add_argument(
        "--context-policy", choices=["r1"], help="Use the R1 context limits"
    )
    history.add_argument("--compaction", type=task_json, help="History limits as JSON")
    export = commands.add_parser(
        "export", help="Write Flywheel or chain-based SFT samples"
    )
    export.add_argument("--input", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    export.add_argument(
        "--format",
        choices=("flywheel", "ms_swift", "qwen_hf", "openai_messages"),
        default="flywheel",
    )
    export.add_argument("--include-unsuccessful", action="store_true")
    export.add_argument(
        "--require-thinking",
        action="store_true",
        help="Mask turns with no recorded reasoning",
    )
    args = parser.parse_args()
    if args.command == "collect":
        if (
            not math.isfinite(args.request_timeout)
            or min(
                args.request_timeout,
                args.max_tokens,
                args.max_turns,
                args.max_episode_steps,
            )
            <= 0
        ):
            parser.error("Timeout and episode limits must be positive")
        print(json.dumps(asyncio.run(_collect(args)), ensure_ascii=False))
        return
    if args.command == "export":
        from rpent.install.require import require

        flywheel = require("tool-flywheel", "components.tools.flywheel.r1")
        print(
            json.dumps(
                flywheel.export_episodes(
                    args.input,
                    args.output,
                    format=args.format,
                    include_unsuccessful=args.include_unsuccessful,
                    require_thinking=args.require_thinking,
                ),
                ensure_ascii=False,
            )
        )
        return


if __name__ == "__main__":
    main()
