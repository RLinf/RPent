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

"""Unified CLI flags and resolution helpers for ``components.infra.inference``."""

from __future__ import annotations

import argparse
import os
from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from components.infra.inference.config import InferenceConfig
    from components.infra.inference.discovery import InferenceContext


def add_inference_cli_args(
    parser: argparse.ArgumentParser,
    *,
    include_observer_credentials: bool = False,
) -> None:
    """Register unified multi-role inference CLI arguments on ``parser``.

    Note:
        ``--observer-model``, ``--observer-base-url``, and ``--observer-api-key``
        are registered by :func:`rpent.cli.stateless.add_stateless_cli_args` in
        the main CLI parser; pass ``include_observer_credentials=True`` for
        standalone subcommands such as ``rpent check-inference``.
    """
    parser.add_argument(
        "--planner-url",
        default=None,
        help="Direct OpenAI-compatible HTTP URL for the planner role.",
    )
    parser.add_argument(
        "--planner-model",
        default=None,
        help="Model id override for the planner role.",
    )
    parser.add_argument(
        "--planner-api-key",
        default=None,
        help="API key override for the planner role.",
    )
    parser.add_argument(
        "--observer-url",
        default=None,
        help="Direct OpenAI-compatible HTTP URL for the observer role.",
    )
    if include_observer_credentials:
        parser.add_argument(
            "--observer-base-url",
            default=None,
            help="Alias for --observer-url.",
        )
        parser.add_argument(
            "--observer-model",
            default=None,
            help="Model id for the observer role.",
        )
        parser.add_argument(
            "--observer-api-key",
            default=None,
            help="API key for the observer role.",
        )
    parser.add_argument(
        "--grounder-url",
        default=None,
        help="Direct HTTP/UDS URL for the grounder role (grounder.* RPC).",
    )
    parser.add_argument(
        "--grounder-model",
        default=None,
        help="Optional model id override for the grounder role.",
    )
    parser.add_argument(
        "--grounder-api-key",
        default=None,
        help="Optional API key for the grounder role.",
    )
    parser.add_argument(
        "--segmenter-url",
        default=None,
        help="Direct HTTP/UDS URL for the segmenter role (segmenter.* RPC).",
    )
    parser.add_argument(
        "--segmenter-model",
        default=None,
        help="Optional model id override for the segmenter role.",
    )
    parser.add_argument(
        "--segmenter-api-key",
        default=None,
        help="Optional API key for the segmenter role.",
    )
    parser.add_argument(
        "--segmenter-sam3-url",
        default=None,
        help="Optional separate segmenter URL dedicated to segmenter.segment (SAM3).",
    )
    parser.add_argument(
        "--segmenter-perceive-url",
        default=None,
        help="Optional separate segmenter URL dedicated to segmenter.perceive.",
    )
    parser.add_argument(
        "--am-actor-url",
        default=None,
        help="Direct HTTP/UDS URL for the reserved am_actor role (am_actor.* RPC).",
    )
    parser.add_argument(
        "--am-actor-model",
        default=None,
        help="Optional model id override for the am_actor role.",
    )
    parser.add_argument(
        "--am-actor-api-key",
        default=None,
        help="Optional API key for the am_actor role.",
    )
    parser.add_argument(
        "--custom-url",
        default=None,
        help="Direct HTTP/UDS URL for the reserved custom role (custom.* RPC).",
    )
    parser.add_argument(
        "--custom-model",
        default=None,
        help="Optional model id override for the custom role.",
    )
    parser.add_argument(
        "--custom-api-key",
        default=None,
        help="Optional API key for the custom role.",
    )
    parser.add_argument(
        "--evict-on-turn-end",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Send best-effort POST /v1/ruainfer/evict to the planner at turn end "
            "when supported (default: enabled)."
        ),
    )
    parser.add_argument(
        "--prefer-msgpack",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Negotiate application/vnd.ruainfer.msgpack.v1 when talking to Role RPC "
            "servers (falling back to application/json; default: enabled)."
        ),
    )
    parser.add_argument(
        "--allow-shm",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Allow same-host /dev/shm zero-copy tensor transfer over msgpack RPC "
            "(default: enabled)."
        ),
    )


def resolve_cli_inference(
    args: argparse.Namespace,
    *,
    argv: Sequence[str] | None = None,
) -> tuple[InferenceConfig, InferenceContext]:
    """Build ``InferenceConfig`` + ``InferenceContext`` and bind planner/observer fields onto ``args``."""
    try:
        from components.infra.inference.config import InferenceConfig
        from components.infra.inference.discovery import build_inference_context
        from components.infra.inference.transport import is_same_host_url
    except ModuleNotFoundError as exc:
        if (exc.name or "").split(".")[0] == "components":
            raise RuntimeError(
                "inference endpoints require the `components/infra/inference` package "
                "from an RPent source checkout or sdist"
            ) from exc
        raise
    config = InferenceConfig.from_args(args)
    context = build_inference_context(config)
    args.inference_config = config
    args.inference_context = context

    planner_kind = getattr(args, "planner", "api")
    stateless_backend = getattr(args, "stateless_backend", "codex")
    uses_api_planner = planner_kind == "api" or (
        planner_kind == "stateless" and stateless_backend == "api"
    )

    if context.planner is not None and uses_api_planner:
        if getattr(args, "base_url", None) is None and context.planner.url is not None:
            args.base_url = context.planner.url
        if (
            getattr(args, "model", None) is None
            and context.planner.model_id is not None
        ):
            model_id = context.planner.model_id
            args.model = model_id if ":" in model_id else f"openai-chat:{model_id}"
        effective_api_key = context.planner.api_key or (
            "EMPTY"
            if context.planner.url is not None
            and (context.manifest is not None or is_same_host_url(context.planner.url))
            else None
        )
        if effective_api_key is not None and not os.environ.get("OPENAI_API_KEY"):
            os.environ["OPENAI_API_KEY"] = effective_api_key

    if context.observer is not None:
        if (
            getattr(args, "observer_base_url", None) is None
            and context.observer.url is not None
        ):
            args.observer_base_url = context.observer.url
        if (
            getattr(args, "observer_model", None) is None
            and context.observer.model_id is not None
        ):
            args.observer_model = context.observer.model_id
        if (
            getattr(args, "observer_api_key", None) is None
            and context.observer.api_key is not None
        ):
            args.observer_api_key = context.observer.api_key
        if (
            planner_kind == "stateless"
            and not getattr(args, "async_observer", False)
            and context.observer.url is not None
            and context.observer.model_id is not None
            and (argv is None or "--no-async-observer" not in argv)
        ):
            args.async_observer = True

    return config, context


def snapshot_args(args: argparse.Namespace) -> dict[str, object]:
    """Return a JSON/Pydantic-serializable copy of ``vars(args)`` for task snapshots."""
    return {
        k: v
        for k, v in vars(args).items()
        if k not in {"inference_config", "inference_context"}
    }
