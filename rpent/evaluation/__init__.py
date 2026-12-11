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

"""Evaluation result finalization, tool evaluation contracts, replay bundles, and runner."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

from rpent.evaluation.result import (
    RunFinalizationContext,
    RunFinalizer,
    write_json_atomic,
)

if TYPE_CHECKING:
    from rpent.evaluation.replay import (
        REPLAY_BUNDLE_SCHEMA_VERSION,
        CallClassifier,
        CaseBucket,
        ReplayBundle,
        ReplayCaseContext,
        ReplayCaseExtras,
        ReplayExtrasExtractor,
        add_replay_export_args,
        export_replay_cases,
        extract_env_config,
        load_replay_bundle,
        parse_case_int,
        slice_prefix_actions,
    )
    from rpent.evaluation.runner import run_cases, run_tool_eval
    from rpent.evaluation.tool import (
        CaseResult,
        EvalCase,
        EvalInfrastructureError,
        EvalReport,
        EvalRuntime,
        ToolEvalSpec,
        ToolEvaluator,
        summarize_report,
    )

__all__ = [
    "REPLAY_BUNDLE_SCHEMA_VERSION",
    "CallClassifier",
    "CaseBucket",
    "CaseResult",
    "EvalCase",
    "EvalInfrastructureError",
    "EvalReport",
    "EvalRuntime",
    "ReplayBundle",
    "ReplayCaseContext",
    "ReplayCaseExtras",
    "ReplayExtrasExtractor",
    "RunFinalizationContext",
    "RunFinalizer",
    "ToolEvalSpec",
    "ToolEvaluator",
    "add_replay_export_args",
    "export_replay_cases",
    "extract_env_config",
    "load_replay_bundle",
    "parse_case_int",
    "run_cases",
    "run_tool_eval",
    "slice_prefix_actions",
    "summarize_report",
    "write_json_atomic",
]


def __getattr__(name: str) -> Any:
    """Load tool evaluation exports on demand during plugin discovery and execution."""
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    if name in {"run_cases", "run_tool_eval"}:
        module = "runner"
    elif name in {
        "CaseResult",
        "EvalCase",
        "EvalInfrastructureError",
        "EvalReport",
        "EvalRuntime",
        "ToolEvalSpec",
        "ToolEvaluator",
        "summarize_report",
    }:
        module = "tool"
    else:
        module = "replay"
    value = getattr(import_module(f".{module}", __name__), name)
    globals()[name] = value
    return value
