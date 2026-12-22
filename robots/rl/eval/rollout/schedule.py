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

"""Deterministic episode scheduling, intra-task sharding, and atomic persistence."""

from __future__ import annotations

import json
import os
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from robots.rl.protocol.conversation import EpisodeConversation


def sanitize_episode_key(raw: str) -> str:
    """Convert an arbitrary query identifier into a safe directory name."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw.strip()).strip("._-")
    return cleaned or "episode"


def _task_group_key(task: dict[str, Any], query_id: str) -> str:
    suite = task.get("suite")
    suite_prefix = (
        f"{str(suite).strip()}::" if suite is not None and str(suite).strip() else ""
    )
    for field in ("task_name", "task_id", "bddl_file_name", "task"):
        val = task.get(field)
        if val is not None and str(val).strip():
            base = str(val).strip()
            if suite_prefix and not base.startswith(suite_prefix):
                return f"{suite_prefix}{base}"
            return base
    return query_id


def parse_shard_spec(spec: str | None) -> tuple[int, int]:
    """Parse ``i/N`` (0-based shard index and total shard count)."""
    if not spec:
        return 0, 1
    parts = spec.strip().split("/")
    if len(parts) != 2:
        raise ValueError(f"Invalid --shard value {spec!r}; expected '<index>/<total>'")
    shard_idx, num_shards = int(parts[0]), int(parts[1])
    if num_shards <= 0 or not (0 <= shard_idx < num_shards):
        raise ValueError(
            f"Invalid --shard {spec!r}: require 0 <= index < total and total > 0"
        )
    return shard_idx, num_shards


def build_episode_schedule(
    rows: Sequence[dict[str, Any]],
    *,
    interleave_tasks: bool = True,
    shard_index: int = 0,
    num_shards: int = 1,
    target_count: int | None = None,
    limit: int | None = None,
    pass_offset: int = 0,
) -> list[dict[str, Any]]:
    """Build deterministic episode assignments with strictly disjoint intra-task sharding.

    Sharding is applied *inside* each task group before round-robin interleaving
    so shards never collide on the same seed/init state. When ``target_count``
    exceeds the shard length, additional passes (``r1``, ``r2``, ...) cycle
    cleanly with distinct ``episode_key`` values.
    """
    parsed: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        task = (
            json.loads(row["answer"])
            if isinstance(row.get("answer"), str)
            else dict(row)
        )
        raw_qid = row.get("query_id")
        if not raw_qid:
            env_name = task.get("environment", "env")
            tname = _task_group_key(task, f"ep_{idx:05d}")
            seed = task.get("seed", task.get("init_state_id", idx))
            raw_qid = f"{env_name}-{tname}-s{seed}-i{idx}"
        parsed.append(
            {
                "source_idx": idx,
                "query_id": str(raw_qid),
                "task_group": _task_group_key(task, str(raw_qid)),
                "task": task,
            }
        )

    groups: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
    for item in parsed:
        groups.setdefault(item["task_group"], []).append(item)

    sharded_groups: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
    for gname, items in groups.items():
        if num_shards > 1:
            subset = items[shard_index::num_shards]
        else:
            subset = list(items)
        if subset:
            sharded_groups[gname] = subset

    if interleave_tasks:
        base_order: list[dict[str, Any]] = []
        max_len = max((len(v) for v in sharded_groups.values()), default=0)
        for pos in range(max_len):
            for items in sharded_groups.values():
                if pos < len(items):
                    base_order.append(items[pos])
    else:
        base_order = [item for items in sharded_groups.values() for item in items]

    if not base_order:
        return []

    total = target_count if target_count is not None else len(base_order)
    if limit is not None:
        total = min(total, limit)

    schedule: list[dict[str, Any]] = []
    for seq_idx in range(total):
        pass_idx = pass_offset + (seq_idx // len(base_order))
        item = base_order[seq_idx % len(base_order)]
        ep_key = sanitize_episode_key(f"{item['query_id']}__r{pass_idx}")
        schedule.append(
            {
                "schedule_idx": seq_idx,
                "pass_idx": pass_idx,
                "episode_key": ep_key,
                "query_id": item["query_id"],
                "task_group": item["task_group"],
                "task": dict(item["task"]),
            }
        )
    return schedule


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(
        f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}.{time.monotonic_ns()}"
    )
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    _atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def _save_episode_atomic(
    *,
    ep_dir: Path,
    episode_key: str,
    query_id: str,
    pass_idx: int,
    conv: EpisodeConversation,
    outcome: dict[str, Any],
    model_name: str,
    provider: str,
    model_url: str,
    rollout_config: dict[str, Any],
    usage_totals: dict[str, int],
) -> Path:
    """Persist deduplicated PNGs + atomic ``trajectory.json`` (v3 with chains) and ``outcome.json``."""
    ep_dir.mkdir(parents=True, exist_ok=True)
    img_dir = ep_dir / "images"
    images_by_id = conv.all_images_by_id()
    image_relpaths: dict[str, str] = {}
    if images_by_id:
        img_dir.mkdir(parents=True, exist_ok=True)
        for fid, png_bytes in images_by_id.items():
            img_path = img_dir / f"{fid}.png"
            if not img_path.exists():
                tmp_img = img_dir / (
                    f".{fid}.png.tmp.{os.getpid()}.{threading.get_ident()}.{time.monotonic_ns()}"
                )
                tmp_img.write_bytes(png_bytes)
                os.replace(tmp_img, img_path)
            image_relpaths[fid] = f"images/{fid}.png"

    chains = conv.export_chains()
    trajectory = {
        "schema_version": 3,
        "episode_key": episode_key,
        "query_id": query_id,
        "pass_idx": pass_idx,
        "saved_at": datetime.now(timezone.utc).isoformat(),
        "environment": conv.environment,
        "model": {
            "name": model_name,
            "provider": provider,
            "endpoint": model_url,
        },
        "rollout_config": rollout_config,
        "outcome": outcome,
        "usage": usage_totals,
        "tools": conv.tools,
        "images": image_relpaths,
        "compaction_events": conv.compaction_events,
        "chains": chains,
        "full_messages": conv.full_wire_messages(inline_base64=False),
        "compacted_messages": conv.wire_messages(inline_base64=False),
    }
    traj_path = ep_dir / "trajectory.json"
    _atomic_write_json(traj_path, trajectory)
    _atomic_write_json(ep_dir / "outcome.json", outcome)
    return traj_path


def _load_completed_episodes(
    output_dir: Path, *, save_trajectory: bool = True
) -> dict[str, dict[str, Any]]:
    """Scan ``manifest.jsonl`` and episode files for ``--resume``."""
    completed: dict[str, dict[str, Any]] = {}
    marker_name = "trajectory.json" if save_trajectory else "outcome.json"
    manifest = output_dir / "manifest.jsonl"
    if manifest.exists():
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                key = rec.get("episode_key")
                if key:
                    marker_path = output_dir / "episodes" / key / marker_name
                    if marker_path.exists():
                        completed[str(key)] = rec
            except json.JSONDecodeError:
                continue

    episodes_root = output_dir / "episodes"
    if episodes_root.is_dir():
        for marker_path in episodes_root.glob(f"*/{marker_name}"):
            key = marker_path.parent.name
            if key in completed:
                continue
            try:
                data = json.loads(marker_path.read_text(encoding="utf-8"))
                out = data.get("outcome") if save_trajectory else data
                out = out or {}
                record = {
                    "episode_key": key,
                    "query_id": data.get("query_id") or out.get("query_id"),
                    "environment": data.get("environment") or out.get("environment"),
                    "success": bool(out.get("success", False)),
                    "turns": int(out.get("turns", 0)),
                    "termination_reason": out.get("termination_reason"),
                    "error_kind": out.get("error_kind"),
                    "elapsed_s": out.get("elapsed_s", 0.0),
                    "trajectory_path": (
                        str(marker_path.relative_to(output_dir))
                        if save_trajectory
                        else None
                    ),
                }
                # Continuous-score fields survive --resume on this path too.
                for field in ("reward", "canvas_sha256"):
                    if field in out:
                        record[field] = out[field]
                completed[key] = record
            except Exception:
                continue
    return completed
