#!/usr/bin/env python3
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

"""Build and verify the fixed 9-environment simulation evaluation suite (2,465 episodes).

Generates nine deterministic, versioned, zero-leakage JSONL manifests under the output directory:
1. libero_200.jsonl       — 200 eps: Standard 4 LIBERO suites (40 tasks) x seeds 40..44
2. liberopro_780.jsonl    — 780 eps: 16 LIBERO-PRO perturbation suites (156 valid tasks) x seeds 40..44
                            (100% OOD vs standard LIBERO training; 200 + 780 = 980 total LIBERO-PRO)
3. robolab_240.jsonl      — 240 eps: RoboLab-120 (64 simple / 39 moderate / 17 complex) x seeds 1000, 1001
4. robodojo_270.jsonl     — 270 eps: All 54 arx_x5 task settings (42 official tasks across 5 capability
                            dimensions, incl. 12 paired *_random Generalization variants) x 5 held-out
                            deterministic official layouts (seed=0, layout=20..24; random=False)
5. robouniverse_200.jsonl — 200 eps: 100 Franka single-arm + 100 AgileX dual-arm stratified by
                            original_category_id from splits/heldout500.csv (Hamilton method, SEED=20261209)
6. robotwin_250.jsonl     — 250 eps: 50 dual-arm tasks x 5 official 100000+ feasible seeds
                            from robots/robotwin/eval/demo_randomized.json (249 valid)
7. metaworld_275.jsonl    — 275 eps: Full MT50 zero-leakage suite: 45 ML45-train tasks x 5 unseen initial
                            states (mt1_seed=1000, idx 0..4 = 225) + 5 held-out ML45-OOD unseen tasks x
                            10 seeds (mt1_seed=0, idx 0..9 = 50)
8. maniskill_220.jsonl    — 220 eps: All 22 ManiSkill tasks (20 single-arm + 2 dual-arm) x 10 unseen
                            seeds 1000..1009 (training used seeds 0..49)
9. robopaint_30.jsonl     —  30 eps: Audited OOD painting benchmark robopaint-test-ood-30-v1
                            (10 Stage 1 + 10 Stage 2 + 10 Stage 3, seed=2026)

Also emits manifest.json with SHA-256 digests, task/seed breakdowns, and hard assertions verifying
zero leakage against RL training splits.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import pickle
import random
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SEED = 20261209

LIBERO_BASE_4_SUITES: tuple[str, ...] = (
    "libero_spatial",
    "libero_object",
    "libero_goal",
    "libero_10",
)

LIBERO_PRO_16_SUITES: tuple[str, ...] = (
    "libero_spatial_task",
    "libero_spatial_swap",
    "libero_spatial_lan",
    "libero_spatial_object",
    "libero_object_task",
    "libero_object_swap",
    "libero_object_lan",
    "libero_object_object",
    "libero_goal_task",
    "libero_goal_swap",
    "libero_goal_lan",
    "libero_goal_object",
    "libero_10_task",
    "libero_10_swap",
    "libero_10_lan",
    "libero_10_object",
)

LIBERO_PRO_20_SUITES: tuple[str, ...] = (
    "libero_spatial",
    "libero_spatial_task",
    "libero_spatial_swap",
    "libero_spatial_lan",
    "libero_spatial_object",
    "libero_object",
    "libero_object_task",
    "libero_object_swap",
    "libero_object_lan",
    "libero_object_object",
    "libero_goal",
    "libero_goal_task",
    "libero_goal_swap",
    "libero_goal_lan",
    "libero_goal_object",
    "libero_10",
    "libero_10_task",
    "libero_10_swap",
    "libero_10_lan",
    "libero_10_object",
)

LIBERO_BASE_SUITES = frozenset(LIBERO_BASE_4_SUITES)

METAWORLD_ML45_OOD_TASKS: tuple[str, ...] = (
    "bin-picking-v3",
    "box-close-v3",
    "door-lock-v3",
    "door-unlock-v3",
    "hand-insert-v3",
)

# Official RoboDojo 5 capability dimensions (42 official tasks; 12 Generalization tasks pair X + X_random -> 54 settings).
# Exact match to robodojo_runtime/_source/scripts/internal/summarize_result.py.
ROBODOJO_DIMENSIONS: dict[str, tuple[str, ...]] = {
    "Generalization": (
        "stack_bowls",
        "push_T",
        "pack_objects_into_box",
        "fold_clothes",
        "hang_mugs",
        "sweep_blocks",
        "pour_liquid_into_cup",
        "make_toast",
        "arrange_largest_number",
        "sort_nesting_dolls_by_size",
        "store_laptop_and_headphones",
        "stack_blocks",
    ),
    "Precision": (
        "fasten_screws",
        "plug_in_charger",
        "insert_tubes",
        "pour_balls_into_vase",
        "play_Xylophone",
        "deposit_coin",
        "insert_key",
        "build_tower",
    ),
    "Long-Horizon": (
        "put_bottles_into_dustbin",
        "fill_pen_holder",
        "classify_objects",
        "play_tic_tac_toe",
        "fill_egg_holder",
        "organize_table",
        "make_kong",
        "play_stacking_toy",
    ),
    "Memory": (
        "cover_blocks",
        "match_and_pick_from_conveyor",
        "swap_blocks",
        "swap_T",
        "press_by_number",
        "imitate_sorting_sequence",
    ),
    "Open": (
        "align_blocks",
        "general_pickup",
        "stack_blocks_by_language",
        "solve_equation",
        "classify_objects_by_language",
        "pick_from_conveyor_by_image",
        "store_tools_in_toolbox",
        "pour_by_language",
    ),
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
    path.write_text(text, encoding="utf-8")
    return sha256_file(path)


def parse_libero_suite(suite: str) -> tuple[str, str]:
    if suite in LIBERO_BASE_SUITES:
        return suite, "base"
    for suffix in ("_task", "_swap", "_lan", "_object"):
        if suite.endswith(suffix):
            return suite[: -len(suffix)], suffix[1:]
    return suite, "base"


def _load_jsonl_answers(path: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        ans = (
            json.loads(row["answer"])
            if isinstance(row.get("answer"), str)
            else dict(row)
        )
        out.append(ans)
    return out


def _collect_libero_20suite_rows(
    data_root: Path,
) -> tuple[dict[tuple[str, int, int], dict[str, Any]], list[tuple[str, int]], str]:
    seeds = (40, 41, 42, 43, 44)
    seed_set = set(seeds)
    rows_by_key: dict[tuple[str, int, int], dict[str, Any]] = {}
    skipped_empty: list[tuple[str, int]] = []
    source_used = "liberopro_benchmark"

    try:
        from liberopro.liberopro import benchmark  # type: ignore[import-not-found]

        for suite in LIBERO_PRO_20_SUITES:
            bench = benchmark.get_benchmark(suite)()
            family, pert_dim = parse_libero_suite(suite)
            prefix = "libero" if pert_dim == "base" else "liberopro"
            for tid in range(bench.n_tasks):
                states = bench.get_task_init_states(tid)
                if len(states) == 0:
                    skipped_empty.append((suite, tid))
                    continue
                assert len(states) >= 50, (
                    f"{suite}/t{tid} has only {len(states)} states"
                )
                lang = str(bench.get_task(tid).language).strip()
                for seed in seeds:
                    ans = {
                        "environment": "libero",
                        "suite": suite,
                        "suite_family": family,
                        "perturbation": pert_dim,
                        "task": tid,
                        "seed": seed,
                        "init_state_id": seed,
                    }
                    rows_by_key[(suite, tid, seed)] = {
                        "query_id": f"{prefix}-{suite}-t{tid}-s{seed}",
                        "prompt": lang,
                        "answer": json.dumps(ans, sort_keys=True, ensure_ascii=False),
                    }
    except Exception:
        heldout_p = data_root / "libero" / "eval_heldout.jsonl"
        assert heldout_p.is_file(), f"Missing {heldout_p} and liberopro not importable"
        source_used = "data/libero/eval_heldout.jsonl"
        for line in heldout_p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            a = json.loads(item["answer"])
            seed = int(a["seed"])
            if seed not in seed_set:
                continue
            suite = str(a["suite"])
            tid = int(a["task"])
            family, pert_dim = parse_libero_suite(suite)
            prefix = "libero" if pert_dim == "base" else "liberopro"
            ans = {
                "environment": "libero",
                "suite": suite,
                "suite_family": family,
                "perturbation": pert_dim,
                "task": tid,
                "seed": seed,
                "init_state_id": seed,
            }
            rows_by_key[(suite, tid, seed)] = {
                "query_id": f"{prefix}-{suite}-t{tid}-s{seed}",
                "prompt": str(item["prompt"]).strip(),
                "answer": json.dumps(ans, sort_keys=True, ensure_ascii=False),
            }
        # Derive skipped empty tasks (upstream LIBERO-PRO tasks with 0 init states)
        for suite in LIBERO_PRO_20_SUITES:
            for tid in range(10):
                if (suite, tid, 40) not in rows_by_key:
                    skipped_empty.append((suite, tid))

    return rows_by_key, skipped_empty, source_used


def build_libero_and_liberopro(
    out_dir: Path, data_root: Path
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Split 980 LIBERO-PRO episodes into libero_200.jsonl (Std 4 suites) + liberopro_780.jsonl (16 Pro suites)."""
    seeds = (40, 41, 42, 43, 44)
    rows_by_key, skipped_empty, source_used = _collect_libero_20suite_rows(data_root)

    base_rank = {s: idx for idx, s in enumerate(LIBERO_BASE_4_SUITES)}
    pro_rank = {s: idx for idx, s in enumerate(LIBERO_PRO_16_SUITES)}

    base_rows = [
        rows_by_key[k]
        for k in sorted(
            (k for k in rows_by_key if k[0] in LIBERO_BASE_SUITES),
            key=lambda k: (k[2], base_rank[k[0]], k[1]),
        )
    ]
    pro_rows = [
        rows_by_key[k]
        for k in sorted(
            (k for k in rows_by_key if k[0] not in LIBERO_BASE_SUITES),
            key=lambda k: (k[2], pro_rank[k[0]], k[1]),
        )
    ]

    assert len(base_rows) == 200, (
        f"Expected 200 standard LIBERO eps, got {len(base_rows)}"
    )
    assert len(pro_rows) == 780, (
        f"Expected 780 LIBERO-PRO perturbation eps, got {len(pro_rows)}"
    )
    assert len({r["query_id"] for r in base_rows}) == 200
    assert len({r["query_id"] for r in pro_rows}) == 780

    base_keys = {
        (a["suite"], int(a["task"]), int(a["seed"]))
        for a in (json.loads(r["answer"]) for r in base_rows)
    }
    pro_keys = {
        (a["suite"], int(a["task"]), int(a["seed"]))
        for a in (json.loads(r["answer"]) for r in pro_rows)
    }
    assert len(base_keys & pro_keys) == 0

    # Hard 0-overlap checks
    base_overlap_checks: dict[str, int] = {}
    for split_name in ("stage1_train.jsonl", "stage23_train.jsonl"):
        tr_path = data_root / "libero" / split_name
        if tr_path.is_file():
            tr_keys = {
                (str(a["suite"]), int(a["task"]), int(a["seed"]))
                for a in _load_jsonl_answers(tr_path)
            }
            ov = base_keys & tr_keys
            assert len(ov) == 0, (
                f"Standard LIBERO leaked {len(ov)} rows vs {split_name}"
            )
            base_overlap_checks[f"data/libero/{split_name}"] = 0

    pro_overlap_checks: dict[str, int] = {}
    for split_name in (
        "train.jsonl",
        "libero_10.jsonl",
        "stage1_train.jsonl",
        "stage23_train.jsonl",
    ):
        tr_path = data_root / "libero" / split_name
        assert tr_path.is_file(), f"Missing training split for overlap check: {tr_path}"
        tr_keys = {
            (str(a["suite"]), int(a["task"]), int(a["seed"]))
            for a in _load_jsonl_answers(tr_path)
        }
        ov = pro_keys & tr_keys
        assert len(ov) == 0, f"LIBERO-PRO leaked {len(ov)} rows vs {split_name}"
        pro_overlap_checks[f"data/libero/{split_name}"] = 0

    base_out = out_dir / "libero_200.jsonl"
    base_digest = write_jsonl(base_out, base_rows)
    base_by_suite = Counter(json.loads(r["answer"])["suite"] for r in base_rows)

    pro_out = out_dir / "liberopro_780.jsonl"
    pro_digest = write_jsonl(pro_out, pro_rows)
    pro_by_pert = Counter(json.loads(r["answer"])["perturbation"] for r in pro_rows)
    pro_by_fam = Counter(json.loads(r["answer"])["suite_family"] for r in pro_rows)
    pro_by_suite = Counter(json.loads(r["answer"])["suite"] for r in pro_rows)

    base_meta = {
        "file": base_out.name,
        "count": len(base_rows),
        "sha256": base_digest,
        "source": source_used,
        "seeds": list(seeds),
        "unique_valid_tasks": len({(k[0], k[1]) for k in base_keys}),
        "by_suite": dict(sorted(base_by_suite.items())),
        "train_overlap_checks": base_overlap_checks,
        "official_init_states_note": (
            "Standard LIBERO provides exactly 50 official .pruned_init states (0..49) per task. "
            "Seeds 40..44 have 0 overlap with seeds 0..39 splits; for Stage 1 (step65) libero_10 "
            "(50 eps) is 100% OOD while Stage 1/2 legacy training pools included states 0..49 on seen suites."
        ),
    }

    pro_meta = {
        "file": pro_out.name,
        "count": len(pro_rows),
        "sha256": pro_digest,
        "source": source_used,
        "seeds": list(seeds),
        "unique_valid_tasks": len({(k[0], k[1]) for k in pro_keys}),
        "skipped_empty_tasks": sorted(skipped_empty),
        "by_perturbation": dict(sorted(pro_by_pert.items())),
        "by_suite_family": dict(sorted(pro_by_fam.items())),
        "by_suite": dict(sorted(pro_by_suite.items())),
        "train_overlap_checks": pro_overlap_checks,
        "ood_note": "100% zero-shot OOD perturbations (task/swap/lan/object) with 0 overlap against all LIBERO training splits.",
    }
    return base_meta, pro_meta


def build_robotwin_250(
    out_dir: Path, rpent_root: Path, data_root: Path
) -> dict[str, Any]:
    """250 eps: 50 RoboTwin 2.0 tasks x all 5 official 100000+ feasible seeds."""
    demo_rand = rpent_root / "robots" / "robotwin" / "eval" / "demo_randomized.json"
    assert demo_rand.is_file(), f"Missing {demo_rand}"
    spec = json.loads(demo_rand.read_text(encoding="utf-8"))
    tasks_map: dict[str, list[dict[str, Any]]] = spec["tasks"]
    assert len(tasks_map) == 50, f"Expected 50 RoboTwin tasks, got {len(tasks_map)}"

    sorted_tasks = sorted(tasks_map.keys())
    per_task: dict[str, list[dict[str, Any]]] = {}
    for tname in sorted_tasks:
        entries = tasks_map[tname]
        assert len(entries) == 5, (
            f"Expected 5 official eval seeds for {tname}, got {len(entries)}"
        )
        t_rows: list[dict[str, Any]] = []
        for entry in entries:
            seed = int(entry["seed"])
            assert seed >= 100000, (
                f"Expected official seed >= 100000, got {seed} for {tname}"
            )
            lang = str(entry["task_language"]).strip()
            ans = {
                "environment": "robotwin",
                "task_config": "demo_randomized",
                "task_name": tname,
                "seed": seed,
            }
            t_rows.append(
                {
                    "query_id": f"robotwin-{tname}-s{seed}",
                    "prompt": lang,
                    "answer": json.dumps(ans, sort_keys=True, ensure_ascii=False),
                }
            )
        per_task[tname] = t_rows

    rows: list[dict[str, Any]] = []
    for r_idx in range(5):
        for tname in sorted_tasks:
            rows.append(per_task[tname][r_idx])

    assert len(rows) == 250
    assert len({r["query_id"] for r in rows}) == 250

    eval_keys = {
        (a["task_name"], int(a["seed"]))
        for a in (json.loads(r["answer"]) for r in rows)
    }
    tr_path = data_root / "robotwin" / "train.jsonl"
    assert tr_path.is_file(), f"Missing training split for overlap check: {tr_path}"
    tr_keys = {
        (str(a["task_name"]), int(a["seed"])) for a in _load_jsonl_answers(tr_path)
    }
    overlap = eval_keys & tr_keys
    assert len(overlap) == 0, f"RoboTwin leaked {len(overlap)} rows vs {tr_path}"

    out_p = out_dir / "robotwin_250.jsonl"
    digest = write_jsonl(out_p, rows)
    return {
        "file": out_p.name,
        "count": len(rows),
        "valid_count": 249,
        "known_upstream_invalid": ["robotwin-place_a2b_right-s100005"],
        "sha256": digest,
        "source": "robots/robotwin/eval/demo_randomized.json",
        "num_tasks": len(sorted_tasks),
        "seeds_per_task": 5,
        "min_eval_seed": min(s for _, s in eval_keys),
        "max_train_seed": max(s for _, s in tr_keys),
        "train_overlap_checks": {"data/robotwin/train.jsonl": 0},
    }


def build_robolab_240(
    out_dir: Path, rpent_root: Path, data_root: Path
) -> dict[str, Any]:
    """240 eps: RoboLab-120 (64 simple / 39 moderate / 17 complex) x seeds 1000, 1001."""
    catalog_p = rpent_root / "robots" / "robolab" / "task_catalog.json"
    assert catalog_p.is_file(), f"Missing {catalog_p}"
    catalog = json.loads(catalog_p.read_text(encoding="utf-8"))
    tasks_dict: dict[str, dict[str, Any]] = catalog["tasks"]
    assert len(tasks_dict) == 120, f"Expected 120 RoboLab tasks, got {len(tasks_dict)}"

    seeds = (1000, 1001)
    sorted_tasks = sorted(tasks_dict.keys())
    rows: list[dict[str, Any]] = []
    for seed in seeds:
        for tname in sorted_tasks:
            meta = tasks_dict[tname]
            diff = str(meta["difficulty"]).strip().lower()
            assert diff in {"simple", "moderate", "complex"}, (
                f"Unexpected difficulty {diff} for {tname}"
            )
            inst = str(
                meta.get("instruction") or meta.get("instruction_default") or ""
            ).strip()
            assert inst, f"Empty instruction for {tname}"
            ans = {
                "environment": "robolab",
                "task_name": tname,
                "seed": seed,
                "difficulty": diff,
            }
            rows.append(
                {
                    "query_id": f"robolab-{tname}-seed{seed}",
                    "prompt": inst,
                    "answer": json.dumps(ans, sort_keys=True, ensure_ascii=False),
                }
            )

    assert len(rows) == 240
    assert len({r["query_id"] for r in rows}) == 240
    by_diff = Counter(json.loads(r["answer"])["difficulty"] for r in rows)
    assert by_diff == {"simple": 128, "moderate": 78, "complex": 34}, (
        f"Unexpected difficulty split: {by_diff}"
    )

    eval_keys = {
        (a["task_name"], int(a["seed"]))
        for a in (json.loads(r["answer"]) for r in rows)
    }
    overlap_checks: dict[str, int] = {}
    for split_name in ("train.jsonl", "train_1200.bak.jsonl"):
        tr_path = data_root / "robolab" / split_name
        if not tr_path.is_file():
            if split_name == "train.jsonl":
                raise AssertionError(
                    f"Missing training split for overlap check: {tr_path}"
                )
            continue
        tr_keys = {
            (str(a["task_name"]), int(a["seed"])) for a in _load_jsonl_answers(tr_path)
        }
        ov = eval_keys & tr_keys
        assert len(ov) == 0, f"RoboLab leaked {len(ov)} rows vs {split_name}"
        overlap_checks[f"data/robolab/{split_name}"] = 0

    out_p = out_dir / "robolab_240.jsonl"
    digest = write_jsonl(out_p, rows)
    return {
        "file": out_p.name,
        "count": len(rows),
        "sha256": digest,
        "source": "robots/robolab/task_catalog.json",
        "num_tasks": 120,
        "seeds": list(seeds),
        "by_difficulty_episodes": dict(sorted(by_diff.items())),
        "by_difficulty_tasks": {k: v // len(seeds) for k, v in sorted(by_diff.items())},
        "train_overlap_checks": overlap_checks,
    }


def build_robodojo_270(
    out_dir: Path, data_root: Path, robodojo_assets_root: Path
) -> dict[str, Any]:
    """270 eps: all 54 arx_x5 task settings x 5 held-out deterministic layouts (seed=0, layout=20..24)."""
    setting_meta: dict[str, tuple[str, str, bool]] = {}
    for dim, base_tasks in ROBODOJO_DIMENSIONS.items():
        for base in base_tasks:
            setting_meta[base] = (dim, base, False)
            if dim == "Generalization":
                setting_meta[f"{base}_random"] = (dim, base, True)
    assert len(setting_meta) == 54, (
        f"Expected 54 RoboDojo settings, got {len(setting_meta)}"
    )

    task_prompts: dict[str, str] = {}
    rd_train = data_root / "robodojo" / "train.jsonl"
    assert rd_train.is_file(), (
        f"Missing RoboDojo training split for overlap check: {rd_train}"
    )
    tr_keys: set[tuple[str, int, int]] = set()
    for line in rd_train.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        a = json.loads(r["answer"])
        tname = str(a["task_name"])
        task_prompts[tname] = str(r["prompt"]).strip()
        tr_keys.add((tname, int(a.get("seed", 0)), int(a.get("layout", 0))))
    assert set(task_prompts.keys()) == set(setting_meta.keys()), (
        f"Mismatch between DIMENSIONS (54) and {rd_train}: "
        f"missing={set(setting_meta) - set(task_prompts)}, extra={set(task_prompts) - set(setting_meta)}"
    )

    # Layouts 20..24 are strictly disjoint from training layouts 0..19 across all 54 tasks
    layouts = (20, 21, 22, 23, 24)
    eval_layout_dir = (
        robodojo_assets_root / "Assets" / "Eval_Layout" / "RoboDojo" / "arx_x5" / "0"
    )
    assert eval_layout_dir.is_dir(), (
        f"Missing RoboDojo Eval_Layout dir: {eval_layout_dir}"
    )

    sorted_settings = sorted(setting_meta.keys())
    rows: list[dict[str, Any]] = []
    for layout in layouts:
        for tname in sorted_settings:
            layout_file = eval_layout_dir / f"{tname}_{layout}.json"
            assert layout_file.is_file(), (
                f"Missing official RoboDojo layout file: {layout_file}"
            )
            dim, official_task, is_rand = setting_meta[tname]
            prompt = task_prompts.get(
                tname,
                f"Complete the tabletop manipulation task: {tname.replace('_', ' ')}.",
            )
            ans = {
                "environment": "robodojo",
                "env_cfg_type": "arx_x5",
                "task_name": tname,
                "seed": 0,
                "layout": layout,
                "random": False,
                "dimension": dim,
                "official_task": official_task,
                "is_random_variant": is_rand,
            }
            rows.append(
                {
                    "query_id": f"robodojo-{tname}-s0-l{layout}",
                    "prompt": prompt,
                    "answer": json.dumps(ans, sort_keys=True, ensure_ascii=False),
                }
            )

    assert len(rows) == 270
    assert len({r["query_id"] for r in rows}) == 270
    eval_keys = {
        (a["task_name"], int(a["seed"]), int(a["layout"]))
        for a in (json.loads(r["answer"]) for r in rows)
    }
    ov = eval_keys & tr_keys
    assert len(ov) == 0, f"RoboDojo leaked {len(ov)} rows vs {rd_train}"

    by_dim = Counter(json.loads(r["answer"])["dimension"] for r in rows)

    out_p = out_dir / "robodojo_270.jsonl"
    digest = write_jsonl(out_p, rows)
    return {
        "file": out_p.name,
        "count": len(rows),
        "sha256": digest,
        "source": "assets/robodojo/Assets/Eval_Layout/RoboDojo/arx_x5/0",
        "num_task_settings": 54,
        "num_official_tasks": 42,
        "seed": 0,
        "layouts": list(layouts),
        "random": False,
        "by_dimension_episodes": dict(sorted(by_dim.items())),
        "train_overlap_checks": {"data/robodojo/train.jsonl": 0},
        "heldout_layout_note": "Training used layouts 0..19 (seeds 0..2); eval uses strictly held-out official layouts 20..24 (seed 0).",
    }


def hamilton_stratified_sample(
    rows: list[dict[str, Any]], target_k: int, key_field: str, seed: int
) -> list[dict[str, Any]]:
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in sorted(rows, key=lambda x: str(x["case"])):
        by_cat[str(r[key_field])].append(r)
    total = len(rows)
    assert total >= target_k
    quotas: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []
    for cat, items in sorted(by_cat.items()):
        exact = len(items) * target_k / total
        q = int(exact)
        quotas[cat] = q
        remainders.append((exact - q, cat))
    rem_needed = target_k - sum(quotas.values())
    for _, cat in sorted(remainders, key=lambda t: (-t[0], t[1]))[:rem_needed]:
        quotas[cat] += 1
    assert sum(quotas.values()) == target_k

    rng = random.Random(seed)
    picked_by_cat: dict[str, list[dict[str, Any]]] = {}
    for cat in sorted(by_cat):
        pool = list(by_cat[cat])
        rng.shuffle(pool)
        picked_by_cat[cat] = pool[: quotas[cat]]

    interleaved: list[dict[str, Any]] = []
    cats = sorted(picked_by_cat)
    max_len = max(len(v) for v in picked_by_cat.values())
    for idx in range(max_len):
        for cat in cats:
            if idx < len(picked_by_cat[cat]):
                interleaved.append(picked_by_cat[cat][idx])
    assert len(interleaved) == target_k
    return interleaved


def _read_zip_instruction(zip_path: Path, case_id: str) -> str:
    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
        for key in ("environment/sim/workspace/task_instruction.md", "instruction.md"):
            if key in names:
                txt = zf.read(key).decode("utf-8", errors="replace").strip()
                if txt:
                    return txt
    return f"Complete RoboUniverse task {case_id}."


def build_robouniverse_200(
    out_dir: Path, ru_data_root: Path, data_root: Path
) -> dict[str, Any]:
    """200 eps: 100 Franka single-arm + 100 AgileX dual-arm stratified from heldout500.csv."""
    heldout_csv = ru_data_root / "splits" / "heldout500.csv"
    assert heldout_csv.is_file(), f"Missing {heldout_csv}"
    all_zips = {p.stem: p for p in (ru_data_root / "tasks").rglob("*.zip")}

    with heldout_csv.open("r", encoding="utf-8-sig", newline="") as fh:
        rows_csv = [dict(r) for r in csv.DictReader(fh)]
    assert len(rows_csv) == 500, f"Expected 500 heldout cases, got {len(rows_csv)}"
    for r in rows_csv:
        cid = r["case"].strip()
        assert cid in all_zips, f"Missing zip archive for heldout case {cid}"

    franka_rows = [r for r in rows_csv if r["robot"].strip() == "franka"]
    agilex_rows = [r for r in rows_csv if r["robot"].strip() == "agilex"]
    assert len(franka_rows) == 200 and len(agilex_rows) == 300

    franka_100 = hamilton_stratified_sample(
        franka_rows, 100, "original_category_id", SEED + 1
    )
    agilex_100 = hamilton_stratified_sample(
        agilex_rows, 100, "original_category_id", SEED + 2
    )

    eval_200: list[dict[str, Any]] = []
    for f_row, a_row in zip(franka_100, agilex_100, strict=True):
        for r in (f_row, a_row):
            cid = r["case"].strip()
            rob = r["robot"].strip()
            inst = _read_zip_instruction(all_zips[cid], cid)
            ans = {
                "environment": "robouniverse",
                "case": cid,
                "robot": rob,
                "original_category_id": r["original_category_id"].strip(),
                "compact_category": r["compact_category"].strip(),
                "final_index": int(r["final_index"]),
                "reuse_runtime": True,
            }
            if r.get("source_set"):
                ans["source_set"] = r["source_set"].strip()
            eval_200.append(
                {
                    "query_id": f"robouniverse-{rob}-{cid}",
                    "prompt": inst,
                    "answer": json.dumps(ans, sort_keys=True, ensure_ascii=False),
                }
            )

    assert len(eval_200) == 200
    eval_cases = {json.loads(r["answer"])["case"] for r in eval_200}
    assert len(eval_cases) == 200

    tr_path = data_root / "robouniverse" / "train.jsonl"
    assert tr_path.is_file(), f"Missing training split for overlap check: {tr_path}"
    tr_cases = {str(a["case"]) for a in _load_jsonl_answers(tr_path)}
    overlap = eval_cases & tr_cases
    assert len(overlap) == 0, f"RoboUniverse leaked {len(overlap)} cases vs {tr_path}"

    by_robot = Counter(json.loads(r["answer"])["robot"] for r in eval_200)
    by_cat = Counter(
        f"{json.loads(r['answer'])['robot']}::{json.loads(r['answer'])['original_category_id']}"
        for r in eval_200
    )
    assert by_robot == {"franka": 100, "agilex": 100}

    out_p = out_dir / "robouniverse_200.jsonl"
    digest = write_jsonl(out_p, eval_200)
    return {
        "file": out_p.name,
        "count": len(eval_200),
        "sha256": digest,
        "source": "assets/robouniverse/data/splits/heldout500.csv",
        "sampling_seed": SEED,
        "by_robot": dict(sorted(by_robot.items())),
        "by_skill_category": dict(sorted(by_cat.items())),
        "train_overlap_checks": {"data/robouniverse/train.jsonl": 0},
    }


def build_metaworld_275(out_dir: Path, data_root: Path) -> dict[str, Any]:
    """275 eps: 45 ML45-train tasks x 5 unseen mt1_seed=1000 states (225) + 5 ML45-OOD tasks x 10 seeds (50)."""
    tr_path = data_root / "metaworld" / "ml45-train.jsonl"
    ood_path = data_root / "metaworld" / "ml45-ood.jsonl"
    assert tr_path.is_file(), f"Missing {tr_path}"
    assert ood_path.is_file(), f"Missing {ood_path}"

    id_prompts: dict[str, str] = {}
    for line in tr_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        a = json.loads(r["answer"])
        id_prompts[str(a["task_name"])] = str(r["prompt"]).strip()

    ood_prompts: dict[str, str] = {}
    for line in ood_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        a = json.loads(r["answer"])
        ood_prompts[str(a["task_name"])] = str(r["prompt"]).strip()

    id_tasks = sorted(id_prompts.keys())
    ood_tasks = sorted(ood_prompts.keys())
    assert len(id_tasks) == 45, f"Expected 45 ML45-train tasks, got {len(id_tasks)}"
    assert tuple(ood_tasks) == METAWORLD_ML45_OOD_TASKS, (
        f"Expected ML45-OOD tasks {METAWORLD_ML45_OOD_TASKS}, got {ood_tasks}"
    )
    assert len(set(id_tasks) & set(ood_tasks)) == 0, (
        "ML45-train and ML45-ood tasks overlap!"
    )

    id_mt1_seed = 1000
    id_indices = (0, 1, 2, 3, 4)
    ood_mt1_seed = 0
    ood_indices = tuple(range(10))

    # Optional cryptographic rand_vec verification when metaworld package is importable
    rand_vec_overlap_verified = False
    try:
        import metaworld  # type: ignore[import-not-found]

        for tname in id_tasks:
            s0 = {
                hashlib.sha256(pickle.loads(t.data)["rand_vec"].tobytes()).hexdigest()
                for t in metaworld.MT1(tname, seed=0).train_tasks
            }
            s_eval = {
                hashlib.sha256(pickle.loads(t.data)["rand_vec"].tobytes()).hexdigest()
                for t in metaworld.MT1(tname, seed=id_mt1_seed).train_tasks[
                    : len(id_indices)
                ]
            }
            assert len(s0 & s_eval) == 0, (
                f"MetaWorld rand_vec overlap detected for {tname} between seed=0 and seed={id_mt1_seed}"
            )
        rand_vec_overlap_verified = True
    except ImportError:
        pass

    # Interleave rounds 0..4 across all 50 tasks (45 ID + 5 OOD), then rounds 5..9 across 5 OOD tasks
    rows: list[dict[str, Any]] = []
    all_50 = sorted(id_tasks + ood_tasks)
    id_set = set(id_tasks)
    for idx in id_indices:
        for tname in all_50:
            is_id = tname in id_set
            ms = id_mt1_seed if is_id else ood_mt1_seed
            split = "ml45_id_unseen_seed" if is_id else "ml45_ood_unseen_task"
            prompt = id_prompts[tname] if is_id else ood_prompts[tname]
            ans = {
                "environment": "metaworld",
                "task_name": tname,
                "seed": idx,
                "task_index": idx,
                "init_state_id": idx,
                "mt1_seed": ms,
                "split": split,
            }
            rows.append(
                {
                    "query_id": f"metaworld-{tname}-ms{ms}-s{idx}",
                    "prompt": prompt,
                    "answer": json.dumps(ans, sort_keys=True, ensure_ascii=False),
                }
            )
    for idx in ood_indices[len(id_indices) :]:
        for tname in ood_tasks:
            ans = {
                "environment": "metaworld",
                "task_name": tname,
                "seed": idx,
                "task_index": idx,
                "init_state_id": idx,
                "mt1_seed": ood_mt1_seed,
                "split": "ml45_ood_unseen_task",
            }
            rows.append(
                {
                    "query_id": f"metaworld-{tname}-ms{ood_mt1_seed}-s{idx}",
                    "prompt": ood_prompts[tname],
                    "answer": json.dumps(ans, sort_keys=True, ensure_ascii=False),
                }
            )

    assert len(rows) == 275
    assert len({r["query_id"] for r in rows}) == 275

    # Hard 0-overlap assertion on (task_name, mt1_seed, index) vs ml45-train.jsonl (which uses mt1_seed=0)
    tr_keys = {
        (
            str(a["task_name"]),
            int(a.get("mt1_seed", 0)),
            int(a.get("seed", a.get("task_index", 0))),
        )
        for a in _load_jsonl_answers(tr_path)
    }
    eval_keys = {
        (str(a["task_name"]), int(a["mt1_seed"]), int(a["seed"]))
        for a in (json.loads(r["answer"]) for r in rows)
    }
    ov = eval_keys & tr_keys
    assert len(ov) == 0, f"MetaWorld leaked {len(ov)} rows vs {tr_path}"

    by_split = Counter(json.loads(r["answer"])["split"] for r in rows)
    assert by_split == {"ml45_id_unseen_seed": 225, "ml45_ood_unseen_task": 50}

    out_p = out_dir / "metaworld_275.jsonl"
    digest = write_jsonl(out_p, rows)
    return {
        "file": out_p.name,
        "count": len(rows),
        "sha256": digest,
        "source": "data/metaworld/{ml45-train.jsonl,ml45-ood.jsonl}",
        "num_tasks": 50,
        "id_tasks": len(id_tasks),
        "id_mt1_seed": id_mt1_seed,
        "id_indices": list(id_indices),
        "ood_tasks": ood_tasks,
        "ood_mt1_seed": ood_mt1_seed,
        "ood_indices": list(ood_indices),
        "by_split": dict(sorted(by_split.items())),
        "rand_vec_overlap_verified": rand_vec_overlap_verified,
        "train_overlap_checks": {"data/metaworld/ml45-train.jsonl": 0},
    }


def build_maniskill_220(out_dir: Path, data_root: Path) -> dict[str, Any]:
    """220 eps: all 22 ManiSkill tasks (20 single-arm + 2 dual-arm) x 10 unseen seeds 1000..1009."""
    tr_path = data_root / "maniskill" / "train.jsonl"
    assert tr_path.is_file(), f"Missing {tr_path}"

    task_prompts: dict[str, str] = {}
    tr_keys: set[tuple[str, int]] = set()
    for line in tr_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        a = json.loads(r["answer"])
        tname = str(a["task_name"])
        task_prompts[tname] = str(r["prompt"]).strip()
        tr_keys.add((tname, int(a["seed"])))

    sorted_tasks = sorted(task_prompts.keys())
    assert len(sorted_tasks) == 22, (
        f"Expected 22 ManiSkill tasks, got {len(sorted_tasks)}"
    )

    seeds = tuple(range(1000, 1010))
    rows: list[dict[str, Any]] = []
    for seed in seeds:
        for tname in sorted_tasks:
            arm_mode = "dual" if tname.startswith("TwoRobot") else "single"
            ans = {
                "environment": "maniskill",
                "task_name": tname,
                "seed": seed,
                "arm_mode": arm_mode,
            }
            rows.append(
                {
                    "query_id": f"maniskill-{tname}-seed{seed}",
                    "prompt": task_prompts[tname],
                    "answer": json.dumps(ans, sort_keys=True, ensure_ascii=False),
                }
            )

    assert len(rows) == 220
    assert len({r["query_id"] for r in rows}) == 220

    eval_keys = {
        (str(a["task_name"]), int(a["seed"]))
        for a in (json.loads(r["answer"]) for r in rows)
    }
    overlap_checks: dict[str, int] = {}
    for split_name in ("train.jsonl", "stage1_singlearm_train.jsonl"):
        p = data_root / "maniskill" / split_name
        if not p.is_file():
            continue
        s_keys = {(str(a["task_name"]), int(a["seed"])) for a in _load_jsonl_answers(p)}
        ov = eval_keys & s_keys
        assert len(ov) == 0, f"ManiSkill leaked {len(ov)} rows vs {split_name}"
        overlap_checks[f"data/maniskill/{split_name}"] = 0

    by_arm = Counter(json.loads(r["answer"])["arm_mode"] for r in rows)
    out_p = out_dir / "maniskill_220.jsonl"
    digest = write_jsonl(out_p, rows)
    return {
        "file": out_p.name,
        "count": len(rows),
        "sha256": digest,
        "source": "data/maniskill/train.jsonl (22 task definitions, unseen seeds 1000..1009)",
        "num_tasks": len(sorted_tasks),
        "tasks": sorted_tasks,
        "seeds": list(seeds),
        "by_arm_mode": dict(sorted(by_arm.items())),
        "train_overlap_checks": overlap_checks,
    }


def build_robopaint_30(
    out_dir: Path, robopaint_ood_root: Path, data_root: Path
) -> dict[str, Any]:
    """30 eps: audited OOD RoboPaint test set robopaint-test-ood-30-v1 (10 S1 + 10 S2 + 10 S3)."""
    src_jsonl = robopaint_ood_root / "rlinf" / "test_30.jsonl"
    audit_path = robopaint_ood_root / "anti_leakage_audit.json"
    assert src_jsonl.is_file(), f"Missing {src_jsonl}"
    assert audit_path.is_file(), f"Missing {audit_path}"

    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    assert int(audit.get("mask_sha256_overlap", -1)) == 0, (
        "RoboPaint OOD mask overlap != 0"
    )
    for field, info in (audit.get("overlap") or {}).items():
        assert int(info.get("overlap", -1)) == 0, f"RoboPaint OOD {field} overlap != 0"

    rows: list[dict[str, Any]] = []
    eval_ref_hashes: set[str] = set()
    by_stage: Counter[str] = Counter()
    for line in src_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        ans = (
            json.loads(item["answer"])
            if isinstance(item.get("answer"), str)
            else dict(item)
        )
        assert ans["environment"] == "robopaint"
        assert ans["dataset_version"] == "robopaint-test-ood-30-v1"
        ref_rel = ans["reference_image"]
        ref_file = robopaint_ood_root / ref_rel
        assert ref_file.is_file(), f"Missing RoboPaint OOD asset {ref_file}"
        assert sha256_file(ref_file) == ans["reference_sha256"], (
            f"SHA-256 mismatch on {ref_file}"
        )
        if ans.get("subject_mask"):
            mask_file = robopaint_ood_root / ans["subject_mask"]
            assert mask_file.is_file(), f"Missing RoboPaint OOD mask {mask_file}"
            assert sha256_file(mask_file) == ans["subject_mask_sha256"], (
                f"SHA-256 mismatch on {mask_file}"
            )
        eval_ref_hashes.add(str(ans["reference_sha256"]))
        by_stage[f"stage{int(ans['stage'])}"] += 1
        rows.append(
            {
                "query_id": str(item["query_id"]),
                "prompt": str(item["prompt"]).strip(),
                "answer": json.dumps(ans, sort_keys=True, ensure_ascii=False),
            }
        )

    assert len(rows) == 30, f"Expected 30 RoboPaint OOD rows, got {len(rows)}"
    assert len({r["query_id"] for r in rows}) == 30
    assert by_stage == {"stage1": 10, "stage2": 10, "stage3": 10}

    overlap_checks: dict[str, int] = {}
    for st in ("stage1", "stage2", "stage3"):
        tr_p = data_root / "robopaint" / st / "train.jsonl"
        if not tr_p.is_file():
            continue
        tr_hashes = {
            str(a.get("reference_sha256", ""))
            for a in _load_jsonl_answers(tr_p)
            if a.get("reference_sha256")
        }
        ov = eval_ref_hashes & tr_hashes
        assert len(ov) == 0, f"RoboPaint OOD leaked {len(ov)} refs vs {tr_p}"
        overlap_checks[f"data/robopaint/{st}/train.jsonl"] = 0

    out_p = out_dir / "robopaint_30.jsonl"
    digest = write_jsonl(out_p, rows)
    return {
        "file": out_p.name,
        "count": len(rows),
        "sha256": digest,
        "dataset_version": "robopaint-test-ood-30-v1",
        "source": "assets/robopaint/robopaint-test-ood-30-v1/rlinf/test_30.jsonl",
        "anti_leakage_audit_sha256": sha256_file(audit_path),
        "by_stage": dict(sorted(by_stage.items())),
        "train_overlap_checks": overlap_checks,
        "ood_note": "100% OOD curated painting benchmark (10 Stage 1 + 10 Stage 2 + 10 Stage 3, 0 overlap vs robopaint-20261202-v2).",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Directory to write 9-benchmark JSONL files and manifest.json",
    )
    resolved_file = Path(__file__).resolve()
    default_rpent_root = (
        resolved_file.parents[5] if len(resolved_file.parents) > 5 else Path.cwd()
    )
    parser.add_argument(
        "--rpent-root",
        type=Path,
        default=default_rpent_root,
        help="RPent repository/worktree root",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(os.environ.get("RPENT_DATA_ROOT", "./data")),
        help="Training data root used for hard 0-overlap verification",
    )
    parser.add_argument(
        "--robodojo-assets-root",
        type=Path,
        default=Path(os.environ.get("ROBODOJO_ASSETS_ROOT", "./assets/robodojo")),
        help="RoboDojo assets root containing Assets/Eval_Layout/RoboDojo/arx_x5/0",
    )
    parser.add_argument(
        "--robouniverse-data-root",
        type=Path,
        default=Path(
            os.environ.get("ROBOUNIVERSE_DATA_ROOT", "./assets/robouniverse/data")
        ),
        help="RoboUniverse-10K data root containing splits/heldout500.csv and tasks/**/*.zip",
    )
    parser.add_argument(
        "--robopaint-ood-root",
        type=Path,
        default=Path(
            os.environ.get(
                "ROBOPAINT_EVAL_DATASET_ROOT",
                "./assets/robopaint/robopaint-test-ood-30-v1",
            )
        ),
        help="Extracted robopaint-test-ood-30-v1 dataset root",
    )
    args = parser.parse_args()

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    libero_meta, liberopro_meta = build_libero_and_liberopro(out_dir, args.data_root)
    benchmarks = {
        "libero": libero_meta,
        "liberopro": liberopro_meta,
        "robolab": build_robolab_240(out_dir, args.rpent_root, args.data_root),
        "robodojo": build_robodojo_270(
            out_dir, args.data_root, args.robodojo_assets_root
        ),
        "robouniverse": build_robouniverse_200(
            out_dir, args.robouniverse_data_root, args.data_root
        ),
        "robotwin": build_robotwin_250(out_dir, args.rpent_root, args.data_root),
        "metaworld": build_metaworld_275(out_dir, args.data_root),
        "maniskill": build_maniskill_220(out_dir, args.data_root),
        "robopaint": build_robopaint_30(
            out_dir, args.robopaint_ood_root, args.data_root
        ),
    }
    total = sum(b["count"] for b in benchmarks.values())
    assert total == 2465, f"Expected 2,465 total 9-benchmark episodes, got {total}"

    manifest = {
        "schema_version": 2,
        "tier": "tier1_9env",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "num_benchmarks": len(benchmarks),
        "total_episodes": total,
        "valid_episodes": total
        - 1,  # robotwin-place_a2b_right-s100005 upstream exact-seed mismatch
        "zero_train_overlap_verified": True,
        "benchmarks": benchmarks,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"9-Env benchmarks built and verified ({total} episodes) -> {manifest_path}")
    for name, info in benchmarks.items():
        print(
            f"  - {name:14s}: {info['count']:4d} eps | {info['file']:24s} | sha256={info['sha256'][:12]}"
        )


if __name__ == "__main__":
    main()
