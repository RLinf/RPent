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

"""Causal numeric observations; current counts and explicitly lagged scores."""

from dataclasses import dataclass
from math import log1p

FEATURE_VERSION = "counts-full-history-toolrules-chronological-pose-v3"
SCORING_VERSION = "score-mass-full-history-toolrules-chronological-pose-v3"


@dataclass(frozen=True)
class Observation:
    """Ordered features, persisted alongside names for auditability."""

    names: tuple[str, ...]
    values: tuple[float, ...]
    version: str = FEATURE_VERSION


def observe(
    records: dict,
    states: dict,
    enabled: set[str],
    previous: dict,
    thresholds: object,
    decision_count: int,
) -> Observation:
    """Read state without scoring or committing a selection.

    Action protection counts precede image selection. Score summaries are from
    the last completed selection, never the pending response. Raw text, images,
    and robot-specific coordinates do not enter this vector.
    """
    # Keep the reserved zero input so existing adaptive weights retain their schema.
    values = {"requests_log": log1p(decision_count), "stage_known": 0.0}
    for modality in ("image", "text", "action"):
        rows = records[modality]
        seen = states[modality]
        protected = sum(rows.values()) if rows else 0
        prefix = modality + "."
        values[prefix + "enabled"] = float(modality in enabled)
        values[prefix + "records_log"] = log1p(len(rows))
        values[prefix + "new_log"] = log1p(sum(key not in seen for key in rows))
        values[prefix + "candidates_before_image_log"] = log1p(len(rows) - protected)
        values[prefix + "protected_before_image_fraction"] = protected / max(
            1, len(rows)
        )
        values[prefix + "previous_rho"] = getattr(thresholds, modality)
        stats = previous.get(modality, {})
        old_rows = stats.get("records", [])
        values[prefix + "previous_selection_available"] = float(bool(old_rows))
        values[prefix + "previous_retained_fraction"] = sum(
            r["selected"] for r in old_rows
        ) / max(1, len(old_rows))
        nc = stats.get("nc")
        values[prefix + "previous_nc"] = 0.0 if nc is None else nc
        values[prefix + "previous_nc_missing"] = float(nc is None)
        for field in ("relevance", "novelty", "event", "score"):
            measured = [r[field] for r in old_rows if r.get(field) is not None]
            values[prefix + "previous_" + field + "_mean"] = sum(measured) / max(
                1, len(measured)
            )
            values[prefix + "previous_" + field + "_missing"] = 1 - len(measured) / max(
                1, len(old_rows)
            )
    # Preserve checkpoint input positions. Official file reads have no v01
    # fragment IDs or per-fragment scores.
    memory = previous.get("memory", {})
    count = memory.get("candidates", 0)
    values["memory.enabled"] = float(bool(memory))
    values["memory.blocks_log"] = log1p(count)
    values["memory.fragments_log"] = 0.0
    values["memory.previous_rho"] = thresholds.memory
    values["memory.previous_selection_available"] = float(count > 0)
    values["memory.previous_retained_fraction"] = memory.get("kept", 0) / max(1, count)
    values["memory.previous_relevance_mean"] = 0.0
    values["memory.previous_relevance_missing"] = 1.0
    values["memory.previous_nc"] = 0.0
    values["memory.previous_nc_missing"] = 1.0
    return Observation(tuple(values), tuple(float(x) for x in values.values()))
