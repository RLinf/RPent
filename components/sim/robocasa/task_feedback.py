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

"""Hand-authored native condition probes; public output excludes hidden geometry.

This evaluator intentionally does not infer conditions from Python AST. Registry
entries are manually reviewed against fixed native source. Native success remains
owned by the environment. Reading this endpoint never invokes _check_success.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from rpent.utils.logging import get_logger

logger = get_logger("robocasa_task_feedback")

BOOL_TYPES: tuple[type, ...] = (bool, np.bool_)
INTEGER_TYPES: tuple[type, ...] = (int, np.integer)
FLOAT_TYPES: tuple[type, ...] = (float, np.floating)

REGISTRY_PATH = Path(__file__).with_name("registry.json")
_REGISTRY: dict[str, dict[str, Any]] | None = None


def registry() -> dict[str, dict[str, Any]]:
    """Return cached manually reviewed task condition registry."""
    global _REGISTRY
    if _REGISTRY is None:
        _REGISTRY = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))["tasks"]
    return _REGISTRY


def _namespace(env: Any) -> dict[str, Any]:
    import robocasa.utils.object_utils as OU

    return {"env": env, "np": np, "OU": OU}


def feedback_available(task: str, env: Any) -> bool:
    """Return whether ``task`` is registered and its reviewed source is installed.

    A changed ``_check_success`` logs an error instead of raising, so the task
    runs like an unregistered one.
    """
    spec = registry().get(task)
    if spec is None:
        return False
    try:
        source = inspect.getsource(type(env)._check_success).rstrip("\n")
        found = hashlib.sha256(source.encode()).hexdigest()
    except (OSError, TypeError) as exc:
        # The source file is missing, or the method is not a Python function.
        found = f"no readable source ({exc})"
    if found == spec["predicate_sha256"]:
        return True
    logger.error(
        "Task feedback disabled for %s: expected _check_success sha256 %s, found %s. "
        "Install the RoboCasa version pinned in "
        "components/sim/robocasa/component.toml to enable it.",
        task,
        spec["predicate_sha256"],
        found,
    )
    return False


def inspect_task(
    task: str, env: Any, namespace: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Evaluate reviewed native condition probes without invoking ``_check_success``."""
    spec = registry().get(task)
    if spec is None:
        raise ValueError(f"No reviewed task conditions registered for {task!r}")
    ns = dict(namespace) if namespace is not None else _namespace(env)
    ns["env"] = env
    setup_ok = True
    try:
        exec(
            compile(spec.get("setup_source", ""), "<manual feedback setup>", "exec"),
            ns,
            ns,
        )
    except Exception as exc:
        logger.warning("Task feedback setup failed for %s: %s", task, exc)
        setup_ok = False

    def conditions(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for item in items:
            ok: bool | None = None
            if setup_ok:
                try:
                    v = eval(
                        compile(item["expr"], "<manual feedback condition>", "eval"),
                        ns,
                        ns,
                    )
                    # No truthiness conversion of arrays, tuples, locations or dicts.
                    if isinstance(v, BOOL_TYPES):
                        ok = bool(v)
                    else:
                        logger.warning(
                            "Task feedback condition %s.%s returned non-bool %s",
                            task,
                            item["id"],
                            type(v).__name__,
                        )
                except Exception as exc:
                    logger.warning(
                        "Task feedback condition %s.%s failed: %s",
                        task,
                        item["id"],
                        exc,
                    )
            out.append({"id": item["id"], "text": item["text"], "satisfied": ok})
        return out

    checks = conditions(spec["conditions"])
    diagnostics = conditions(spec.get("diagnostic_conditions", []))
    counters: list[dict[str, Any]] = []
    for item in spec.get("counters", []):
        value: int | float | None = None
        if setup_ok:
            try:
                v = eval(
                    compile(item["expr"], "<manual feedback counter>", "eval"), ns, ns
                )
                if not isinstance(v, BOOL_TYPES) and isinstance(
                    v, (*INTEGER_TYPES, *FLOAT_TYPES)
                ):
                    fval = float(v)
                    if math.isfinite(fval):
                        value = int(v) if isinstance(v, INTEGER_TYPES) else fval
                else:
                    logger.warning(
                        "Task feedback counter %s.%s returned non-numeric %s",
                        task,
                        item["id"],
                        type(v).__name__,
                    )
            except Exception as exc:
                logger.warning(
                    "Task feedback counter %s.%s failed: %s",
                    task,
                    item["id"],
                    exc,
                )
        entry: dict[str, Any] = {
            "id": item["id"],
            "text": item["text"],
            "value": value,
        }
        if "threshold" in item:
            entry["threshold"] = item["threshold"]
        counters.append(entry)
    return {
        "schema": "rpent.robocasa.manual_feedback.v1",
        "task": task,
        "conditions": checks,
        "diagnostic_conditions": diagnostics,
        "counters": counters,
        "guidance": spec.get("guidance", []),
        "all_required_conditions_met": (
            None
            if any(x["satisfied"] is None for x in checks)
            else all(x["satisfied"] for x in checks)
        ),
    }


def render_feedback(
    snapshot: Mapping[str, Any],
    native_success: bool = False,
    previous: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Sanitize and format actor-side task feedback without simulation state."""
    task = str(snapshot["task"])
    spec = registry()[task]

    def reviewed_items(key: str) -> list[dict[str, Any]]:
        reported = {c["id"]: c for c in snapshot.get(key, [])}
        clean: list[dict[str, Any]] = []
        for item in spec.get(key, []):
            v = reported.get(item["id"], {}).get("satisfied")
            if type(v) is not bool:
                v = None
            clean.append({"id": item["id"], "text": item["text"], "satisfied": v})
        return clean

    checks = reviewed_items("conditions")
    diagnostics = reviewed_items("diagnostic_conditions")
    reported_counters = {c["id"]: c for c in snapshot.get("counters", [])}
    counters: list[dict[str, Any]] = []
    for item in spec.get("counters", []):
        v = reported_counters.get(item["id"], {}).get("value")
        if type(v) not in (int, float) or not math.isfinite(v):
            v = None
        c: dict[str, Any] = {"id": item["id"], "text": item["text"], "value": v}
        if "threshold" in item:
            c["threshold"] = item["threshold"]
        counters.append(c)
    clean_snapshot: dict[str, Any] = {
        "schema": "rpent.robocasa.manual_feedback.v1",
        "task": task,
        "conditions": checks,
        "diagnostic_conditions": diagnostics,
        "counters": counters,
        "guidance": spec.get("guidance", []),
        "all_required_conditions_met": (
            None
            if any(x["satisfied"] is None for x in checks)
            else all(x["satisfied"] for x in checks)
        ),
    }
    result = dict(clean_snapshot)
    result["native_task_success"] = bool(native_success)
    conditions = clean_snapshot["conditions"]
    for key, desired in [
        ("satisfied", True),
        ("not_satisfied", False),
        ("unknown", None),
    ]:
        result[key] = [c["text"] for c in conditions if c["satisfied"] is desired]
    prev = {c["id"]: c["satisfied"] for c in (previous or {}).get("conditions", [])}
    result["regressed"] = [
        c["text"]
        for c in conditions
        if prev.get(c["id"]) is True and c["satisfied"] is False
    ]
    result["newly_satisfied"] = [
        c["text"]
        for c in conditions
        if prev.get(c["id"]) is False and c["satisfied"] is True
    ]
    lines = [
        "AUTOMATIC TASK FEEDBACK — manually reviewed native task conditions.",
        "Native task_success: " + str(bool(native_success)),
        "Satisfied now: " + ("; ".join(result["satisfied"]) or "none confirmed"),
        "Not satisfied now: "
        + ("; ".join(result["not_satisfied"]) or "none confirmed"),
        "Unknown: " + ("; ".join(result["unknown"]) or "none"),
    ]
    if result["regressed"]:
        lines.append(
            "Lost conditions — restore these: " + "; ".join(result["regressed"])
        )
    if result["newly_satisfied"]:
        lines.append("Newly satisfied: " + "; ".join(result["newly_satisfied"]))
    for c in clean_snapshot.get("counters", []):
        suffix = " / threshold " + str(c["threshold"]) if "threshold" in c else ""
        lines.append(c["text"] + ": " + str(c["value"]) + suffix)
    if clean_snapshot.get("diagnostic_conditions"):
        lines.append(
            "Supporting observations (not extra success requirements): "
            + "; ".join(
                c["text"] + " = " + str(c["satisfied"])
                for c in clean_snapshot["diagnostic_conditions"]
            )
        )
    lines.extend(clean_snapshot.get("guidance", []))
    lines.extend(
        [
            "Plan the next cell to address unmet requirements while preserving satisfied ones. Do not repeatedly move already correctly placed objects.",
            "These are current native condition results, not a completion percentage. A true condition may already hold at reset. Unknown is not false.",
            "Only native task_success=True proves success. Do not reset or abandon the task to bypass an unmet historical condition.",
        ]
    )
    result["instruction"] = "\n".join(lines)
    return result


def render_rules(task_or_snapshot: str | Mapping[str, Any]) -> str:
    """Render static human-readable task success requirements from the registry."""
    task = (
        task_or_snapshot
        if isinstance(task_or_snapshot, str)
        else str(task_or_snapshot["task"])
    )
    spec = registry()[task]
    return "\n".join(
        [
            "# Manually reviewed native success requirements",
            "All listed required conditions must hold together; OR alternatives are already grouped.",
        ]
        + ["- " + c["text"] for c in spec["conditions"]]
        + ["Guidance: " + x for x in spec.get("guidance", [])]
    )


def progress_values(snapshot: Mapping[str, Any]) -> dict[str, Any]:
    """RPent progress keys backed only by reviewed predicates and counters."""
    return {
        **{item["id"]: item["satisfied"] for item in snapshot["conditions"]},
        **{item["id"]: item["value"] for item in snapshot["counters"]},
    }
