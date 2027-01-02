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

"""Robot-agnostic system prompt sections and API rendering for stateless code policy."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Literal

from rpent.prompt.utils import PromptNode
from rpent.tools.base import Tool
from rpent.utils import logging as run_logging
from rpent.utils.templates import substitute


def _resolve_template(value: object) -> object:
    if getattr(run_logging, "_output_dir", None) is None:
        return value
    return substitute(value)


STATELESS_SUBMISSION_PROTOCOL = """
Use the registered `python(code=...)` tool to submit exactly ONE complete Python
cell per decision for a persistent task-local session. Output only this tool call,
without surrounding prose or Markdown fences. The complete validated tool call is
the end-of-code marker; no DONE sentinel is used.

The tool acknowledges `accepted=true` and `cell_id` only; it does NOT execute code.
After acknowledgement the host ends model generation, executes the accepted cell,
and supplies execution results and current images in the NEXT decision. Do not
submit a second cell or infer success from acceptance. You may repair a syntax or
validation error before acceptance. Never resubmit an accepted cell.

Within the cell, `robo` methods execute synchronously and return real structured
results for subsequent statements and conditionals. `stdout` and `stderr` are
audit-only local logs and are NEVER included in model feedback. Do not use
`print(...)` to report observations or analysis to the next decision; the host
supplies structured receipts, exceptions, and current state instead.

Variables, imports, and functions persist between cells and ordinary Python
exceptions. No context or previous_cell is injected. No variables survive a
task reset or an interrupted worker. Do not rediscover tools or use shell,
network, or hidden simulator services.
"""

STATELESS_RUNTIME_RULES = """
`robo` exposes only the methods listed in the API reference. Call them with
keyword arguments. Check returned status fields and actual evidence after each
action; ordinary failures return structured dictionaries rather than raising
exceptions. A completed motion does not prove grasping, possession, or task
completion, and errors can follow partial motion.

When `data` helpers are listed in the API reference (for example `data.state()`
or `data.read(ref)`), they read cached state or authorized NumPy arrays without
moving the robot, stepping the environment, or consuming the per-cell action-call
budget. Saved snapshots and loaded arrays remain historical after motion; re-read
after movement rather than assuming old values are current.

No derived image output is supported. End the cell whenever you need to inspect
fresh camera images before deciding; use bounded loops for numeric feedback
within the per-cell allowance.
"""

STATELESS_PERSISTENCE_AND_BUDGET = """
Do not voluntarily give up while task budget remains. Continue with another cell
until native task success is true or the host explicitly reports an exhausted
budget or terminal state. Ordinary execution failures, localization failures,
failed grasps, or several unsuccessful attempts are feedback for recovery, not
reasons to call `finish(status="stuck")`. Inspect achieved pose, finger/contact
feedback, and current images; change viewpoint, approach, orientation, waypoint,
or grasp strategy instead of blindly repeating a failed motion. Do not claim
success without the native verdict.

`budget.task_cells_remaining` is the authoritative remaining cell count for this
task. `max_cells` is the TOTAL TASK cell budget. `max_act_calls` and `timeout_s`
are PER-CELL execution limits and reset in the next cell. Total
`actions_executed` can exceed `max_act_calls` without exhausting the task. When
this cell's allowance is nearly used, end the cell normally and continue in the
next decision. Do not interpret cumulative action counts near `max_act_calls` or
a small fraction of cells as the end of the task.

Use `finish(status="success")` when native success is confirmed. Reserve
`finish(status="stuck")` for an explicitly exhausted task budget or host terminal
state; the host normally stops such tasks automatically. Do not call it early.

Timeout or worker failure stops and drains the active action, discards variables,
and allows a fresh cell only after recovery. Completed physical actions are never
rolled back or automatically replayed. Inspect current state before recovery. A
terminal finish or native episode completion immediately stops the cell and blocks
later calls, even inside `try ... except Exception`.
"""

STATELESS_HISTORY_GUIDANCE = """
Full-feedback history is stored once: `session_history` contains prior Python
source and cell outcomes; `state.step_feedback` contains all prior action attempts
and projected receipts. Each cell's `act_range=[start,end]` selects its zero-based,
end-exclusive slice in `step_feedback`. The final entry is the latest cell. There
is no additional `cell_feedback` or `last_tool_result` copy. Raw execution
archives retain their original complete structure.

Each decision starts from a fresh context with only the current camera images and
current state; no old images or unreported model reasoning are retained.
"""

WORKING_MEMORY_COMPACTION_GUIDANCE = (
    "Working-memory compaction: When older cells are compacted into "
    "`compacted_history`, only their verbose source/receipt text is omitted from "
    "`session_history`—the live Python namespace is NOT reset, so previously "
    "defined variables, imports, and helper functions remain available until a "
    "timeout or task reset. `compacted_history.recent_omitted` preserves recent "
    "omitted cell actions, stop reasons, exceptions, and observer alerts. "
    "`compacted_history.working_memory` summarizes compacted epochs (`epochs` "
    "with `cells`, `targets_tried`, `outcome`, and measured `stats`), recovery "
    "`guidance`, and in hybrid mode a factual `visual_diff_summary`."
)


def append_working_memory_guidance(prompt_text: str) -> str:
    """Append working-memory compaction contract to a stateless system prompt once."""
    if "compacted_history.working_memory" in prompt_text:
        return prompt_text
    return f"{prompt_text.rstrip()}\n\n{WORKING_MEMORY_COMPACTION_GUIDANCE}"


CODE_EXPLANATION_GUIDANCE = """
Include a concise ENGLISH `explanation` keyword argument in every `robo` method
call stating what you intend to do and the expected observable effect. Report the
decision summary only; do not provide hidden chain-of-thought. `explanation` is a
log annotation, not a motion instruction or success claim.
"""

QWEN_PYTHON_FORMAT = (
    "\nPYTHON TOOL FORMAT: Use the native function-call format in the tool template. "
    "The code parameter is raw Python source, with REAL line breaks and normal "
    "indentation. Do not write literal backslash-n or backslash-escaped quotes "
    "inside that parameter. Compound statements such as if/for/def must start "
    "on their own lines; do not put them after semicolons. Keep each cell short "
    "and inspect its actual receipts before continuing."
)


def system_prompt(
    variables: Mapping[str, object] | None = None,
) -> dict[str, PromptNode]:
    """Return robot-agnostic system prompt sections for stateless code policy."""
    sections: dict[str, PromptNode] = {
        "Submission and Python session protocol": STATELESS_SUBMISSION_PROTOCOL,
        "Runtime and data access": STATELESS_RUNTIME_RULES,
        "Persistence and task budget": STATELESS_PERSISTENCE_AND_BUDGET,
        "History format": STATELESS_HISTORY_GUIDANCE,
    }
    if variables and variables.get("code_explanation"):
        sections["Action explanation"] = CODE_EXPLANATION_GUIDANCE
    return sections


STATELESS_RETURN_CONTRACT: dict[str, str] = {
    "result": (
        "Original V3 ACT dictionary. status is completed, argument_error, "
        "localization_failed, execution_failed, infrastructure_error or "
        "task_not_complete; inspect actual fields."
    ),
    "state": (
        "Post-ACT snapshot: robot, semantic_map, measurements, observation_id, "
        "observation_refs, task_success, environment_terminal."
    ),
    "motion": (
        "result.execution.final_dist_m is meters, orientation_error_rad is "
        "radians when present. completed is not proof of possession or task "
        "success. Failure may include partial motion."
    ),
    "ground": (
        "result.found, world_xyz (world meters), pixel_xy, camera, "
        "observation_id; missing/invalid depth is not a zero position. "
        "A surface point is not a grasp pose."
    ),
    "terminal": (
        "_finish ends the cell and task; stop_reason explains why. Unknown "
        "physical state blocks further ACTs. Never replay an interrupted cell."
    ),
}


def stateless_code_api_reference(
    robot_tools: Iterable[Tool],
    data_tools: Iterable[Tool] = (),
    *,
    data_prefix: str = "data_",
) -> str:
    """Render registered ``robo.*`` and ``data.*`` schemas for Python cells."""
    entries: list[str] = []
    for declaration in robot_tools:
        entries.append(
            f"### robo.{declaration.name}(**arguments)\n"
            f"{declaration.description}\n"
            + json.dumps(
                _resolve_template(declaration.input_schema), ensure_ascii=False
            )
        )
    for declaration in data_tools:
        short_name = (
            declaration.name.removeprefix(data_prefix)
            if data_prefix and declaration.name.startswith(data_prefix)
            else declaration.name
        )
        params = list(declaration.args_schema.model_fields)
        signature = ", ".join(params)
        entries.append(
            f"### data.{short_name}({signature})\n"
            f"{declaration.description} "
            "(Read-only data helper; does not consume the per-cell action-call budget.)\n"
            + json.dumps(
                _resolve_template(declaration.input_schema), ensure_ascii=False
            )
        )
    entries.append(
        "### returns\n" + json.dumps(STATELESS_RETURN_CONTRACT, ensure_ascii=False)
    )
    return "\n\n".join(entries)


# ---------------------------------------------------------------------------
# Opt-in structured stateless prompt & JSON API contract (XR3-parity layout)
# ---------------------------------------------------------------------------

STRUCTURED_SUBMISSION_PROTOCOL = """Use the registered python(code=...) tool to submit
exactly ONE complete Python cell per decision for a persistent task-local session.
Output only this tool call, without surrounding prose or Markdown fences. The
complete validated tool call is the end-of-code marker; no DONE sentinel is used.
The tool acknowledges accepted=true and cell_id only; it does NOT execute code.
After acknowledgement the host ends model generation, executes the accepted
cell, and supplies execution results and current images in the NEXT decision.
Do not submit a second cell or infer success from acceptance. You may repair a
syntax/validation error before acceptance. Never resubmit an accepted cell.
Within the cell, robo methods still execute synchronously and return real ACT
results for subsequent statements and conditionals. stdout and stderr are audit-only
local logs and are NEVER included in model feedback. Do not use print(...) to
report observations or analysis to the next decision. The host supplies structured
ACT receipts, exceptions and current state instead. Variables, imports and functions persist between
cells and ordinary Python exceptions. No variables survive a task reset or an
interrupted worker. Each robo call executes immediately and returns real results;
do not rediscover tools or use shell/network/hidden simulator services."""

STRUCTURED_PERSISTENCE_AND_BUDGET = """Persistence and task budget:
Do not voluntarily give up while task budget remains. Continue with another cell
until native task_success is true or the host explicitly reports an exhausted
budget/terminal state. Ordinary execution_failed, localization_failed, a failed
grasp, or several unsuccessful attempts are feedback for recovery, not reasons
to call finish(status="stuck"). Inspect achieved pose, finger/contact feedback
and current images; change viewpoint, approach, orientation, waypoint or grasp
strategy instead of blindly repeating a failed motion. Do not claim success
without the native verdict. Host-enforced unknown execution and external stops
still apply; never bypass them.

budget.task_cells_remaining is the authoritative remaining cell count for this
task. max_cells is the TOTAL TASK cell budget. max_act_calls and timeout_s are
PER-CELL execution limits and reset in the next cell. Total actions_executed can
exceed max_act_calls without exhausting the task. When this cell's allowance is
nearly used, end the cell normally and continue in the next decision. Do not
interpret 32 total ACTs or roughly 30 cells as the end of a 120-cell task.
Use finish(status="success") when native success is confirmed. Reserve
finish(status="stuck") for an explicitly exhausted task budget or host terminal
state; the host normally stops such tasks automatically. Do not call it early.
Write finite loops and explicit checks within each cell's allowance.
Timeout or worker failure stops and drains the active ACT, discards variables,
and allows a fresh cell only after recovery. Completed physical actions are
never rolled back or automatically replayed. Inspect current state before recovery.
External cancellation stays stopped until the host explicitly resumes. finish
ends the task only when accepted by V3; native episode termination also blocks
later ACTs, even if Python catches an exception. Python is not an OS sandbox."""

FULL_FEEDBACK_LAYOUT = "full_feedback.history_first.v1"
SUPPORTED_FULL_FEEDBACK_LAYOUTS: frozenset[str] = frozenset({FULL_FEEDBACK_LAYOUT})

LEGACY_HISTORY_INPUT_GUIDANCE = (
    "Full-feedback history is stored once: session_history contains prior Python "
    "source and cell outcomes; state.step_feedback contains retained ACT attempts "
    "and projected receipts. Each cell's act_range=[start,end] selects its zero-based, "
    "end-exclusive slice in step_feedback. The final entry is the latest cell. "
    "There is no additional cell_feedback or last_tool_result copy. Raw execution "
    "archives retain their original complete structure."
)
HISTORY_FIRST_INPUT_GUIDANCE = LEGACY_HISTORY_INPUT_GUIDANCE + (
    " The model-facing "
    "full_feedback.history_first.v1 text groups each prior cell and its ACT "
    "receipts before CURRENT_CONTEXT; session_history and state.step_feedback "
    "above describe their archived sources, not additional copies in the text. "
    "CURRENT_CONTEXT contains the latest state, map and budget, followed by "
    "current images only. Old images are not retained."
)

STRUCTURED_HISTORY_GUIDANCE = LEGACY_HISTORY_INPUT_GUIDANCE
STRUCTURED_HISTORY_FIRST_GUIDANCE = HISTORY_FIRST_INPUT_GUIDANCE

STRUCTURED_FULL_FEEDBACK_HISTORY = (
    "step_feedback contains retained ACT attempts and their results "
    "in chronological order. Repeated state and bulky fields are omitted. When the input budget requires compaction, compacted_history summarizes older cells. Each request has fresh context with "
    "ONLY current camera images and one current map snapshot if enabled. "
    "Historical feedback describes its own past observation. No old images or "
    "unreported model reasoning are retained."
)


@dataclass(frozen=True)
class StatelessToolPresentation:
    """Stateless-only JSON Schema presentation overrides for an opted-in local tool.

    Applies exclusively inside ``stateless_code_json_api_reference`` for local
    ``@tool`` declarations explicitly listed by a robot's ``StatelessCodePrompt``;
    shared tool docstrings (used by non-stateless planners) and remote MCP tool
    schemas remain completely untouched.
    """

    title: str | None = None
    description: str | None = None
    omit_description: bool = False
    property_descriptions: Mapping[str, str | None] | None = None
    clear_unspecified_property_descriptions: bool = False
    def_renames: Mapping[str, str] | None = None
    def_defaults: Mapping[str, Mapping[str, Any]] | None = None
    def_property_descriptions: Mapping[str, Mapping[str, str | None]] | None = None
    strip_def_descriptions: bool = False


@dataclass(frozen=True)
class StatelessCodePrompt:
    """Opt-in structured prompt slots for robots using canonical XR3 stateless layout.

    Robots returning a plain ``PromptNode`` from ``code_system`` keep the
    standard sectioned RPent layout and Markdown API reference unchanged.
    Robots returning ``StatelessCodePrompt`` explicitly opt into the structured
    XR3-aligned protocol wording, canonical section order, and optional JSON
    API contract rendering.
    """

    sections: Mapping[str, str]
    leading_guidance: str | None = None
    runtime_rules: str | None = None
    post_budget_guidance: str | None = None
    task: str | None = None
    include_history_section: bool = True
    history_after: str | None = None
    api_reference_format: Literal["json_contract", "markdown"] = "json_contract"
    compact_execution_limits: bool = True
    tool_presentations: Mapping[str, StatelessToolPresentation] | None = None
    full_feedback_layout: str | None = None
    persistence_and_budget: str | None = None
    return_contract: Mapping[str, str] | None = None

    def __post_init__(self) -> None:
        if (
            self.full_feedback_layout is not None
            and self.full_feedback_layout not in SUPPORTED_FULL_FEEDBACK_LAYOUTS
        ):
            raise ValueError(
                f"unsupported full_feedback_layout: {self.full_feedback_layout!r}"
            )


def _is_local_strict_tool(declaration: Tool) -> bool:
    """Return True only for local ``@tool`` declarations (never remote MCP tools)."""
    handler = getattr(declaration, "handler", None)
    if getattr(handler, "__module__", None) == "rpent.tools.mcp_tools":
        return False
    args_schema = getattr(declaration, "args_schema", None)
    if args_schema is None:
        return False
    config = getattr(args_schema, "model_config", None)
    if not isinstance(config, Mapping):
        return False
    return config.get("extra") == "forbid"


def _rewrite_refs(value: Any, renames: Mapping[str, str]) -> Any:
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key, item in value.items():
            if key == "$ref" and isinstance(item, str) and item.startswith("#/$defs/"):
                def_name = item.removeprefix("#/$defs/")
                out[key] = f"#/$defs/{renames.get(def_name, def_name)}"
            else:
                out[key] = _rewrite_refs(item, renames)
        return out
    if isinstance(value, list):
        return [_rewrite_refs(item, renames) for item in value]
    return value


def _parse_data_tool_doc(description: str) -> str | dict[str, str]:
    """Parse structured ``key: value`` docstring blocks into a field dictionary."""
    text = description.strip()
    if not text:
        return ""
    blocks = [block.strip() for block in text.split("\n\n") if block.strip()]
    if len(blocks) < 2:
        return text
    entries: dict[str, str] = {"returns": blocks[0]}
    parsed_any = False
    for line in "\n".join(blocks[1:]).splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if ":" in stripped:
            key, value = stripped.split(":", 1)
            key_clean = key.strip()
            if key_clean and " " not in key_clean:
                entries[key_clean] = value.strip()
                parsed_any = True
                continue
        return text
    return entries if parsed_any else text


def _render_opted_in_local_tool_schema(
    declaration: Tool,
    presentation: StatelessToolPresentation,
    definitions: dict[str, Any],
    *,
    include_explanation: bool,
) -> dict[str, Any]:
    schema = deepcopy(_resolve_template(declaration.args_schema.model_json_schema()))
    if not isinstance(schema, dict):
        raise TypeError("tool JSON schema must be a mapping")

    renames = dict(presentation.def_renames or {})
    nested_defs = schema.pop("$defs", None)
    if renames:
        schema = _rewrite_refs(schema, renames)
    if isinstance(nested_defs, dict):
        for orig_name, raw_def in nested_defs.items():
            target_name = renames.get(orig_name, orig_name)
            def_schema = deepcopy(raw_def)
            if renames:
                def_schema = _rewrite_refs(def_schema, renames)
            if isinstance(def_schema, dict):
                if target_name != orig_name:
                    def_schema["title"] = target_name
                if presentation.strip_def_descriptions:
                    def_schema.pop("description", None)
                def_props = def_schema.get("properties")
                if isinstance(def_props, dict):
                    defaults = (presentation.def_defaults or {}).get(target_name) or {}
                    for prop_name, default_val in defaults.items():
                        if prop_name in def_props and isinstance(
                            def_props[prop_name], dict
                        ):
                            def_props[prop_name] = {
                                "default": deepcopy(default_val),
                                **def_props[prop_name],
                            }
                    prop_descs = (presentation.def_property_descriptions or {}).get(
                        target_name
                    ) or {}
                    for prop_name, desc_val in prop_descs.items():
                        if prop_name in def_props and isinstance(
                            def_props[prop_name], dict
                        ):
                            if desc_val is None:
                                def_props[prop_name].pop("description", None)
                            else:
                                def_props[prop_name]["description"] = desc_val
            definitions.setdefault(target_name, def_schema)

    props = schema.get("properties")
    if isinstance(props, dict):
        if presentation.clear_unspecified_property_descriptions:
            specified = presentation.property_descriptions or {}
            for prop_name, prop_schema in props.items():
                if prop_name not in specified and isinstance(prop_schema, dict):
                    prop_schema.pop("description", None)
        if presentation.property_descriptions:
            for prop_name, desc_val in presentation.property_descriptions.items():
                if prop_name in props and isinstance(props[prop_name], dict):
                    if desc_val is None:
                        props[prop_name].pop("description", None)
                    else:
                        props[prop_name]["description"] = desc_val
        if not include_explanation:
            props.pop("explanation", None)
        elif "explanation" in props:
            reordered = {"explanation": props["explanation"]}
            for key, value in props.items():
                if key != "explanation":
                    reordered[key] = value
            schema["properties"] = reordered

    schema["required"] = [
        req
        for req in schema.get("required", [])
        if include_explanation or req != "explanation"
    ]
    schema.setdefault("additionalProperties", False)

    if presentation.title is not None:
        schema["title"] = presentation.title
    else:
        title = schema.get("title")
        if isinstance(title, str) and title.endswith("Parameters"):
            schema["title"] = "".join(
                part.capitalize() for part in declaration.name.split("_") if part
            )

    if presentation.omit_description:
        schema.pop("description", None)
    elif presentation.description is not None:
        schema["description"] = presentation.description
    else:
        desc = (declaration.description or "").strip()
        if desc and "description" not in schema:
            schema["description"] = desc

    ordered: dict[str, Any] = {}
    for key in (
        "additionalProperties",
        "description",
        "properties",
        "required",
        "title",
        "type",
    ):
        if key in schema:
            ordered[key] = schema[key]
    for key, value in schema.items():
        if key not in ordered:
            ordered[key] = value
    return ordered


def _rewrite_defs_refs(node: Any, renames: Mapping[str, str]) -> Any:
    """Return a copy of ``node`` with ``#/$defs/<old>`` refs renamed per ``renames``."""
    if isinstance(node, dict):
        out: dict[str, Any] = {}
        for key, value in node.items():
            if (
                key == "$ref"
                and isinstance(value, str)
                and value.startswith("#/$defs/")
            ):
                name = value[len("#/$defs/") :]
                out[key] = f"#/$defs/{renames.get(name, name)}"
            else:
                out[key] = _rewrite_defs_refs(value, renames)
        return out
    if isinstance(node, list):
        return [_rewrite_defs_refs(item, renames) for item in node]
    return node


def _render_verbatim_tool_schema(
    declaration: Tool,
    definitions: dict[str, Any],
) -> dict[str, Any]:
    """Preserve ``Tool.input_schema`` verbatim (authoritative for remote MCP tools)."""
    schema = deepcopy(_resolve_template(declaration.input_schema))
    if not isinstance(schema, dict):
        raise TypeError("tool JSON schema must be a mapping")
    nested_defs = schema.pop("$defs", None)
    if isinstance(nested_defs, dict):
        renames: dict[str, str] = {}
        for def_name, def_schema in nested_defs.items():
            existing = definitions.get(def_name)
            if existing is not None and existing != def_schema:
                # Same name, different constraint from another tool: namespace it so
                # this tool's $ref keeps pointing at its own definition.
                renames[def_name] = f"{declaration.name}__{def_name}"
        if renames:
            schema = _rewrite_defs_refs(schema, renames)
            nested_defs = {
                renames.get(name, name): _rewrite_defs_refs(body, renames)
                for name, body in nested_defs.items()
            }
        for def_name, def_schema in nested_defs.items():
            definitions.setdefault(def_name, def_schema)
    desc = (declaration.description or "").strip()
    if desc and "description" not in schema:
        schema["description"] = desc
    return schema


def stateless_code_json_api_reference(
    robot_tools: Iterable[Tool],
    data_tools: Iterable[Tool] = (),
    *,
    data_prefix: str = "data_",
    pointing_mode: str | None = None,
    include_explanation: bool = True,
    tool_presentations: Mapping[str, StatelessToolPresentation] | None = None,
    return_contract: Mapping[str, str] | None = None,
) -> str:
    """Render registered ``robo.*`` and ``data.*`` tools as an XR3-aligned JSON contract.

    Remote MCP tools and non-opted-in tools keep their authoritative
    ``Tool.input_schema`` verbatim (never rebuilt from client-side validator
    models). Only local ``@tool`` declarations explicitly listed in
    ``tool_presentations`` undergo presentation-layer transformation.
    """
    presentations = tool_presentations or {}
    definitions: dict[str, Any] = {}
    methods: dict[str, Any] = {}
    for declaration in sorted(robot_tools, key=lambda item: item.name):
        presentation = presentations.get(declaration.name)
        if presentation is not None and _is_local_strict_tool(declaration):
            methods[declaration.name] = _render_opted_in_local_tool_schema(
                declaration,
                presentation,
                definitions,
                include_explanation=include_explanation,
            )
        else:
            methods[declaration.name] = _render_verbatim_tool_schema(
                declaration,
                definitions,
            )

    data_entries: dict[str, Any] = {}
    for declaration in data_tools:
        short_name = (
            declaration.name.removeprefix(data_prefix)
            if data_prefix and declaration.name.startswith(data_prefix)
            else declaration.name
        )
        params = list(declaration.args_schema.model_fields)
        signature = f"{short_name}({', '.join(params)})"
        data_entries[signature] = _parse_data_tool_doc(declaration.description or "")

    contract: dict[str, Any] = {
        "methods": methods,
        "$defs": definitions,
    }
    if pointing_mode is not None:
        contract["pointing_mode"] = pointing_mode
    if data_entries:
        contract["data"] = data_entries
    contract["returns"] = dict(
        STATELESS_RETURN_CONTRACT if return_contract is None else return_contract
    )
    return json.dumps(contract, ensure_ascii=False)


def _has_explanation_guidance(sections: Mapping[str, str]) -> bool:
    return any(
        "explanation keyword argument" in body.lower().replace("`", "")
        for body in sections.values()
    )


def render_stateless_code_prompt(
    robot_prompt: StatelessCodePrompt,
    *,
    variables: Mapping[str, object] | None = None,
) -> str:
    """Render an opt-in ``StatelessCodePrompt`` wrapped with core stateless rules."""
    vars_ = variables or {}
    header = (
        f"{robot_prompt.leading_guidance}\n{STRUCTURED_SUBMISSION_PROTOCOL}"
        if robot_prompt.leading_guidance
        else STRUCTURED_SUBMISSION_PROTOCOL
    )
    program_blocks = [
        header,
        robot_prompt.runtime_rules or STATELESS_RUNTIME_RULES.strip(),
        robot_prompt.persistence_and_budget or STRUCTURED_PERSISTENCE_AND_BUDGET,
    ]
    if robot_prompt.post_budget_guidance:
        program_blocks.append(robot_prompt.post_budget_guidance)
    program_text = "\n\n".join(program_blocks)

    ordered_sections: list[tuple[str, str]] = []
    has_history = any(k.upper() == "HISTORY" for k in robot_prompt.sections)
    inserted_history = not robot_prompt.include_history_section or has_history
    history_after_upper = (
        robot_prompt.history_after.upper() if robot_prompt.history_after else None
    )
    for name, body in robot_prompt.sections.items():
        ordered_sections.append((name.upper(), body))
        if (
            not inserted_history
            and history_after_upper is not None
            and name.upper() == history_after_upper
        ):
            ordered_sections.append(("HISTORY", STRUCTURED_FULL_FEEDBACK_HISTORY))
            inserted_history = True
    if not inserted_history:
        ordered_sections.append(("HISTORY", STRUCTURED_FULL_FEEDBACK_HISTORY))

    if vars_.get("code_explanation") and not _has_explanation_guidance(
        robot_prompt.sections
    ):
        ordered_sections.append(
            (
                "ACTION_EXPLANATION",
                CODE_EXPLANATION_GUIDANCE.strip(),
            )
        )

    section_text = "\n\n".join(f"{name}\n{body}" for name, body in ordered_sections)

    history_guidance = (
        STRUCTURED_HISTORY_FIRST_GUIDANCE
        if robot_prompt.full_feedback_layout == FULL_FEEDBACK_LAYOUT
        else STRUCTURED_HISTORY_GUIDANCE
    )
    text = f"{program_text}\n\n{history_guidance}\n{section_text}"

    task_text = robot_prompt.task
    if not task_text:
        raw_task_lang = vars_.get("task_language")
        if isinstance(raw_task_lang, str) and raw_task_lang.strip():
            task_text = raw_task_lang.strip()
    if task_text:
        text += f"\nTASK: {task_text}"

    api_ref: str | None = None
    robot_tools = vars_.get("_stateless_robot_tools")
    if (
        robot_prompt.api_reference_format == "json_contract"
        and isinstance(robot_tools, Iterable)
        and not isinstance(robot_tools, (str, bytes))
    ):
        data_tools = vars_.get("_stateless_data_tools")
        data_prefix = str(vars_.get("_stateless_data_prefix") or "data_")
        pointing_mode = vars_.get("pointing_mode")
        api_ref = stateless_code_json_api_reference(
            robot_tools,
            data_tools
            if isinstance(data_tools, Iterable)
            and not isinstance(data_tools, (str, bytes))
            else (),
            data_prefix=data_prefix,
            pointing_mode=str(pointing_mode) if pointing_mode is not None else None,
            include_explanation=bool(vars_.get("code_explanation", True)),
            tool_presentations=robot_prompt.tool_presentations,
            return_contract=robot_prompt.return_contract,
        )
    else:
        raw_api = vars_.get("code_policy_api")
        if isinstance(raw_api, str) and raw_api:
            api_ref = raw_api
    if api_ref:
        text += f"\nAPI REFERENCE: {api_ref}"

    execution_limits: str | None = None
    raw_limits_dict = vars_.get("_stateless_limits")
    if robot_prompt.compact_execution_limits and isinstance(raw_limits_dict, Mapping):
        execution_limits = json.dumps(
            dict(raw_limits_dict), ensure_ascii=False, separators=(",", ":")
        )
    else:
        raw_limits = vars_.get("execution_limits")
        if isinstance(raw_limits, str) and raw_limits:
            execution_limits = raw_limits
    if execution_limits:
        text += f"\nEXECUTION LIMITS: {execution_limits}"

    return text


_SUBMISSION_ANCHOR_PLAIN = "Use the registered python(code=...) tool to submit"
_SUBMISSION_ANCHOR_PLAIN_CODEX = (
    "Use the registered tools.mcp__rpent__python(code=...) tool to submit"
)
_SUBMISSION_ANCHOR_BACKTICK = "Use the registered `python(code=...)` tool to submit"
_SUBMISSION_ANCHOR_BACKTICK_CODEX = (
    "Use the registered `tools.mcp__rpent__python(code=...)` tool to submit"
)
_PROTECTED_TAIL_RE = re.compile(r"\n(?:TASK:|API REFERENCE:|EXECUTION LIMITS:)")


def _split_protected_tail(text: str) -> tuple[str, str]:
    match = _PROTECTED_TAIL_RE.search(text)
    if match is None:
        return text, ""
    return text[: match.start()], text[match.start() :]


def adapt_stateless_system_prompt(
    text: str,
    *,
    transport: str,
    model: str = "",
) -> str:
    """Apply transport- and model-specific formatting to a rendered system prompt.

    Tool-name adaptation targets only the fixed submission-protocol sentence so
    that user ``TASK:`` instructions and ``API REFERENCE:`` content are never
    rewritten.
    """
    adapted = text
    head, tail = _split_protected_tail(text)
    if transport == "codex":
        # Idempotent: an already-adapted protocol sentence is left alone, and only
        # the first occurrence in the protocol head (never TASK / API REFERENCE /
        # EXECUTION LIMITS) is rewritten. No fallback rewriting of other mentions.
        if (
            _SUBMISSION_ANCHOR_PLAIN_CODEX not in head
            and _SUBMISSION_ANCHOR_BACKTICK_CODEX not in head
        ):
            if _SUBMISSION_ANCHOR_PLAIN in head:
                head = head.replace(
                    _SUBMISSION_ANCHOR_PLAIN, _SUBMISSION_ANCHOR_PLAIN_CODEX, 1
                )
            elif _SUBMISSION_ANCHOR_BACKTICK in head:
                head = head.replace(
                    _SUBMISSION_ANCHOR_BACKTICK, _SUBMISSION_ANCHOR_BACKTICK_CODEX, 1
                )
        adapted = head + tail
    elif transport == "api":
        if (
            _SUBMISSION_ANCHOR_PLAIN not in head
            and _SUBMISSION_ANCHOR_BACKTICK not in head
        ):
            if _SUBMISSION_ANCHOR_PLAIN_CODEX in head:
                head = head.replace(
                    _SUBMISSION_ANCHOR_PLAIN_CODEX, _SUBMISSION_ANCHOR_PLAIN, 1
                )
            elif _SUBMISSION_ANCHOR_BACKTICK_CODEX in head:
                head = head.replace(
                    _SUBMISSION_ANCHOR_BACKTICK_CODEX, _SUBMISSION_ANCHOR_BACKTICK, 1
                )
        adapted = head + tail
        if "qwen" in model.lower() and "PYTHON TOOL FORMAT:" not in adapted:
            if "\nEXECUTION LIMITS: " in adapted:
                adapted = adapted.rstrip() + QWEN_PYTHON_FORMAT
            else:
                adapted = adapted.rstrip() + "\n" + QWEN_PYTHON_FORMAT
    return adapted
