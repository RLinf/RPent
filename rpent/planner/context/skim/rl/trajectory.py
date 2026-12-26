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

"""Assemble decision feedback from existing audit records, without rewards."""

import json
import threading
import time
from pathlib import Path

from rpent.dashboard.events import DashboardEvent, DashboardEventSink, StepRecordEvent
from rpent.evaluation.result import write_json_atomic


class TaskClock:
    """Forward native events and record the first environment boundary."""

    def __init__(self, sink: DashboardEventSink):
        self.sink = sink
        self.enabled = sink.enabled
        self._lock = threading.Lock()
        self.timing = {}

    def start(self):
        """Exclude robot setup from the charged interval."""
        with self._lock:
            self.started = time.perf_counter()
            self.timing = {"started_at": time.time()}

    def _end(self, reason):
        with self._lock:
            if self.timing and "task_end_at" not in self.timing:
                self.timing.update(
                    task_duration_s=time.perf_counter() - self.started,
                    task_end_at=time.time(),
                    task_end_reason=reason,
                )

    def emit(self, event: DashboardEvent):
        if isinstance(event, StepRecordEvent):
            if event.record.terminated or event.record.extras.get("success") is True:
                self._end("environment_terminated")
            elif event.record.truncated:
                self._end("environment_truncated")
        self.sink.emit(event)

    def finish(self):
        """Use solve completion only if no native verdict arrived."""
        self._end("planner_ended_without_earlier_task_verdict")
        return dict(self.timing)


def from_stats(rows: list[dict], outcome: dict, *, episode_id: str) -> dict:
    """Convert transcript stats.skim to training records without estimating missing costs."""
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError("Expected a list of Skim request statistics")
    records = []
    for index, row in enumerate(rows, 1):
        timing = dict(row.get("timing", {}))
        if row.get("transport") == "websocket" and row.get("terminal_event"):
            # Normalize the application verdict for the v01 training schema.
            timing.update(
                transport="websocket",
                latency_s=row.get("upstream_s"),
                status=200 if row["terminal_event"] == "response.completed" else 500,
            )
        records.append(
            {
                **row,
                "request_id": str(index),
                "timing": timing,
                "selection": {
                    **row.get("selection", {}),
                    "processing_s": row.get("selection_s"),
                },
            }
        )
    result = assemble(records, outcome, episode_id=episode_id)
    if any(not row.get("response_id") for row in rows):
        result["issues"].append("missing_response_id")
        result["audit_complete"] = False
    return result


def assemble(records: list[dict], outcome: dict | None, *, episode_id: str) -> dict:
    """Join HTTP attempts to controller decisions, retaining incomplete evidence.

    SAC validates the observation schema separately before training.
    Provider costs for ambiguous duplicate response IDs are not guessed.
    """
    decisions = {}
    issues = set()
    response_ids = set()
    for record in records:
        selection = record.get("selection", {})
        decision = selection.get("decision")
        if selection.get("fallback"):
            issues.add("compression_fallback")
        if not decision:
            issues.add("missing_decision")
            continue
        key = decision["id"]
        row = decisions.setdefault(
            key,
            {
                "decision": {k: v for k, v in decision.items() if k != "reused"},
                "attempts": [],
            },
        )
        if row["decision"] != {k: v for k, v in decision.items() if k != "reused"}:
            issues.add("inconsistent_retry_decision")
        usage = record.get("usage")
        if not isinstance(usage, dict) or any(
            usage.get(k) is None for k in ("input_tokens", "output_tokens")
        ):
            issues.add("missing_usage")
        timing = record.get("timing", {})
        if timing.get("transport_error") or timing.get("status", 0) >= 400:
            issues.add("transport_failure")
        if timing.get("latency_s") is None:
            issues.add("missing_latency")
        if timing.get("status") is None:
            issues.add("missing_http_status")
        response_id = record.get("response_id")
        if response_id:
            if response_id in response_ids:
                issues.add("duplicate_response_id")
            response_ids.add(response_id)
        selection_result = {}
        for modality in ("image", "text", "action"):
            stats = selection.get(modality, selection if modality == "image" else {})
            selection_result[modality] = {
                "nc": stats.get("nc"),
                "kept_ids": [
                    r["id"] for r in stats.get("records", []) if r["selected"]
                ],
                "omitted_ids": [
                    r["id"] for r in stats.get("records", []) if not r["selected"]
                ],
            }
        if "memory" in selection:
            selection_result["memory"] = selection["memory"]
        row["attempts"].append(
            {
                "request_id": record["request_id"],
                "response_id": response_id,
                "usage": usage,
                "timing": timing,
                "processing_s": selection.get("processing_s"),
                "selection": selection_result,
            }
        )
    if not decisions:
        issues.add("no_decisions")
    if outcome is None or type(outcome.get("environment_success")) is not bool:
        issues.add("missing_environment_verdict")
    if outcome and outcome.get("agent_error"):
        issues.add("agent_error_requires_review")
    return {
        "schema_version": 1,
        "episode_id": episode_id,
        "decisions": list(decisions.values()),
        "outcome": outcome,
        "audit_complete": not issues,
        "issues": sorted(issues),
    }


def main() -> None:
    """Convert a single RPent transcript to a verified training trajectory."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transcript", type=Path, required=True)
    parser.add_argument("--episode-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not args.episode_id.strip():
        parser.error("choose a fresh output and a nonempty episode id")
    try:
        record = json.loads(args.transcript.read_text(encoding="utf-8"))
        if record.get("cancelled_reason"):
            parser.error("cancelled episodes are not training data")
        trajectory = from_stats(
            record["stats"]["skim"],
            {
                "environment_success": record.get("environment_success"),
                "agent_error": record["error"],
                **(
                    {"timing": record["stats"]["skim_timing"]}
                    if "skim_timing" in record["stats"]
                    else {}
                ),
            },
            episode_id=args.episode_id,
        )
        if not trajectory["audit_complete"]:
            parser.error(", ".join(trajectory["issues"]))
        write_json_atomic(args.output, trajectory)
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
