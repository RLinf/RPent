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

"""Disjoint provider-input accounting and fixed-reference SAC savings reward."""

import json
from collections import Counter
from dataclasses import asdict, dataclass
from math import isfinite

from ..memory import is_memory_read, is_read_call
from ..text import _evidence, execution_status, is_plain_text, mcp_payload, public_text


def robot_calls(req):
    result = set()
    for item in req["input"]:
        for b in item.get("output", []) if isinstance(item.get("output"), list) else []:
            if b.get("type") != "input_text":
                continue
            try:
                x = json.loads(b.get("text", ""))
            except (ValueError, TypeError):
                continue
            if (
                isinstance(x, dict)
                and "step" in x
                and ("log" in x or x.get("context_omitted"))
            ):
                result.add(item.get("call_id"))
    return result


def _memory_block(text):
    try:
        return is_memory_read(mcp_payload(json.loads(text)), selected=True)
    except (ValueError, TypeError):
        return False


def account(req, usage):
    """Partition attributed input; never disguise unknown costs as protocol.

    Recognize Skim memory references by their structured block metadata.
    For requests with anonymous items, supply attribution.items in input order.
    The exact server input total includes cached input; output tokens are separate.
    """

    def count(value):
        if type(value) not in (int, float) or not isfinite(value) or value < 0:
            raise ValueError("finite nonnegative attributed token counts required")
        return value

    count(usage["input_tokens"])
    groups = Counter()
    attribution = usage.get("attribution")
    if not isinstance(attribution, dict) or not isinstance(
        attribution.get("items"), (dict, list)
    ):
        raise ValueError("component reward requires per-item token attribution")
    attrs = attribution["items"]
    calls = robot_calls(req)
    reads = {i["call_id"] for i in req["input"] if "call_id" in i and is_read_call(i)}
    if isinstance(attrs, list) and len(attrs) != len(req["input"]):
        raise ValueError("Attribution item count mismatch")
    for index, item in enumerate(req["input"]):
        if isinstance(attrs, dict) and (not item.get("id") or item["id"] not in attrs):
            raise ValueError(
                "Missing item attribution. Use ordered items for anonymous messages."
            )
        a = attrs[index] if isinstance(attrs, list) else attrs[item["id"]]
        read = item.get("call_id") in reads and "output" in item
        n = count(a["input_tokens"])
        kind, role = item.get("type"), item.get("role")
        if kind == "reasoning":
            groups["reasoning"] += n
            continue
        if kind == "additional_tools":
            groups["tool_rules"] += n
            continue
        if role in ("system", "developer"):
            groups["rules"] += n
            continue
        if kind in ("custom_tool_call", "function_call"):
            group = "action" if item.get("call_id") in calls else "unmanaged"
            groups[group] += n
            continue
        blocks = item.get("output", item.get("content", []))
        if not isinstance(blocks, list):
            groups["memory" if read and _memory_block(blocks) else "unmanaged"] += n
            continue
        parts = a.get("content", [])
        if len(parts) != len(blocks):
            raise ValueError("Attribution block mismatch")
        overhead = n - sum(count(x["input_tokens"]) for x in parts)
        if overhead < 0:
            raise ValueError("Attribution block costs exceed item cost")
        groups["protocol"] += overhead
        for block, part in zip(blocks, parts):
            token = count(part["input_tokens"])
            text = block.get("text", "")
            if (
                item.get("id") == "msg_rpent_fixed_tool_reference_v1"
                or text
                == "[Tool definitions are available in the fixed tool reference.]"
            ):
                groups["tool_rules"] += token
                continue
            if read and _memory_block(text):
                groups["memory"] += token
                continue
            if role == "user" and block.get("type") == "input_text":
                try:
                    data = json.loads(text)
                except (ValueError, TypeError):
                    data = None
                if (
                    isinstance(data, list)
                    and data
                    and all(
                        isinstance(d, dict)
                        and {"name", "description", "inputSchema"} <= d.keys()
                        for d in data
                    )
                ):
                    groups["tool_rules"] += token
                    continue
                memory = (
                    isinstance(data, dict)
                    and {"untrusted_memory_read", "path", "content"} <= data.keys()
                )
                groups["memory" if memory else "user_fixed"] += token
                continue
            if (
                block.get("type") == "input_image"
                or text == "[Earlier image omitted by context selection.]"
            ):
                group = "image"
            elif role != "assistant" and text.lstrip().startswith(
                ("declare const tools:", "Tool name:")
            ):
                group = "tool_rules"
            else:
                try:
                    value = json.loads(text)
                except (ValueError, TypeError):
                    value = None
                if (
                    isinstance(value, dict)
                    and "step" in value
                    and ("log" in value or value.get("context_omitted"))
                ):
                    group = "action"
                elif public_text(item) or (
                    kind in {"function_call_output", "custom_tool_call_output"}
                    and is_plain_text(block)
                    and not _evidence(value)
                    and not execution_status(text)
                ):
                    group = "text"
                else:
                    group = "unmanaged"
            groups[group] += token
    # A request-level residual may be framing or unreported fields; do not guess.
    residual = usage["input_tokens"] - sum(groups.values())
    if residual < -1e-5:
        raise ValueError("Attributed costs exceed total input usage")
    groups["unattributed"] = max(0.0, residual)
    if abs(sum(groups.values()) - usage["input_tokens"]) > 1e-5:
        raise ValueError("Input ledger does not conserve server usage")
    if min(groups.values()) < -1e-5:
        raise ValueError("Negative accounting category")
    return dict(groups)


RELATIVE_REFERENCE = {
    "image": 69777.0,
    "text": 11192.0,
    "action": 20368.0,
    "memory": 1961.5228577657122,
    "time": 141.16386097297072,
}
RELATIVE_WEIGHTS = {
    "image": 0.03,
    "text": 0.6,
    "action": 0.03,
    "memory": 0.03,
    "time": 0.03,
}


@dataclass(frozen=True)
class ComponentRewardConfig:
    """Frozen episode reference costs; constants are paid once at task end.

    Reward is native success (0 or 1) minus weighted reference-scaled costs.
    Reference scales and coefficients stay fixed for a training chain.
    """

    references: tuple[float, ...] = tuple(RELATIVE_REFERENCE.values())
    weights: tuple[float, ...] = tuple(RELATIVE_WEIGHTS.values())

    def __post_init__(self):
        if len(self.references) != 5 or len(self.weights) != 5:
            raise ValueError("five references and weights required")
        for values, positive in ((self.references, True), (self.weights, False)):
            if any(
                type(v) not in (int, float)
                or not isfinite(v)
                or (v <= 0 if positive else v < 0)
                for v in values
            ):
                raise ValueError(
                    "finite positive references and nonnegative weights required"
                )
        if not any(self.weights):
            raise ValueError("positive total weight required")

    def spec(self):
        return {"version": "success-components-task-v1", **asdict(self)}

    def token_cost(self, groups):
        costs = [groups.get(k, 0.0) for k in ("image", "text", "action", "memory")]
        if any(type(v) not in (int, float) or not isfinite(v) or v < 0 for v in costs):
            raise ValueError("finite nonnegative component costs required")
        return sum(
            w * c / ref for w, c, ref in zip(self.weights, costs, self.references)
        )

    def terminal(self, duration, success):
        if (
            type(duration) not in (int, float)
            or not isfinite(duration)
            or duration < 0
            or type(success) is not bool
        ):
            raise ValueError(
                "finite nonnegative task duration and native verdict required"
            )
        return float(success) - self.weights[-1] * duration / self.references[-1]


def component_reward(groups, task_duration_s, config=None, *, success=True):
    """Evaluate complete episode savings with the same config used by SAC.add()."""
    config = config or ComponentRewardConfig()
    config.token_cost(groups)
    config.terminal(task_duration_s, success)
    costs = [groups.get(k, 0.0) for k in ("image", "text", "action", "memory")]
    costs.append(task_duration_s)
    terms = {
        k: -w * c / ref
        for k, w, c, ref in zip(
            RELATIVE_REFERENCE, config.weights, costs, config.references
        )
    }
    terms["success"] = float(success)
    return {"reward": sum(terms.values()), "contributions": terms}


@dataclass(frozen=True)
class TotalSavingsRewardConfig:
    """Clipped savings against frozen, task-specific successful-run means.

    The default reference is full retention. Explicit training_fixed_low
    references use only training episodes and receive a distinct reward spec.
    References are required: no cross-task fallback is safe.
    """

    token_reference: float
    time_reference: float
    reference_kind: str = "full"

    def __post_init__(self):
        if self.reference_kind not in {"full", "training_fixed_low"}:
            raise ValueError("unknown reward reference kind")
        for value in (self.token_reference, self.time_reference):
            if type(value) not in (int, float) or not isfinite(value) or value <= 0:
                raise ValueError("finite positive full means required")

    def spec(self) -> dict:
        spec = asdict(self)
        if self.reference_kind == "full":
            spec.pop("reference_kind")
            return {"version": "success-total-savings-task-v1", **spec}
        return {"version": "success-total-savings-task-reference-v2", **spec}

    def reward(self, input_tokens: float, duration: float, success: bool) -> float:
        """Return the complete task reward, including cached input tokens."""
        for value in (input_tokens, duration):
            if type(value) not in (int, float) or not isfinite(value) or value < 0:
                raise ValueError("finite nonnegative task costs required")
        if type(success) is not bool:
            raise ValueError("native boolean success required")
        if not success:
            return 0.0
        token_saving = max(-1.0, min(1.0, 1 - input_tokens / self.token_reference))
        time_saving = max(-1.0, min(1.0, 1 - duration / self.time_reference))
        return 1.0 + 0.4 * token_saving + 0.4 * time_saving
