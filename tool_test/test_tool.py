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

"""Benchmark an RPent tool on a recorded frame or the tool_test/samples dataset."""

import argparse
import json
import platform
from collections import Counter, defaultdict
from collections.abc import Iterable
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np
from PIL import Image

from components.tools.rgbd.observation import GeometryObservation
from tool_test.scoring import cases, score

TOOLS = ("back_project", "segment", "geometry")
SAMPLING = ("framebuffer_samples", "world_unprojection_offset_uv", "gt_ray_offset_uv")


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


class _Frame:
    def __init__(self, folder, sample):
        self.views = {}
        self.sampling = {}
        if sample["schema_version"] != 2 or sample["step"] != 0:
            raise ValueError("Expected a v2 recording of the initial observation")
        for camera in sample["cameras"]:
            meta = _json(folder / f"{camera}_metadata_high.json")
            self.sampling[camera] = {key: meta[key] for key in SAMPLING}
            with (
                Image.open(folder / f"{camera}_high.png") as rgb,
                np.load(folder / f"{camera}_world_high.npz") as world,
            ):
                self.views[camera] = GeometryObservation(
                    camera=camera,
                    step=sample["step"],
                    world_frame_id=meta["world_frame_id"],
                    rgb=np.asarray(rgb),
                    world_xyz=world["array"],
                    intrinsics=meta["intrinsic_K"],
                    camera_to_world=meta["extrinsic_cam2world"],
                    up_direction=meta["up_direction"],
                )

    def get_observation(self, *, camera: str, step: int) -> GeometryObservation:
        """Return one pinned view by its recorded camera name."""
        view = self.views[camera]
        if step not in (-1, view.step):
            raise LookupError(f"No recording for {camera} at step {step}")
        return view

    def additional_observations(
        self, primary: GeometryObservation
    ) -> Iterable[GeometryObservation]:
        """Yield the other synchronized views of the recording."""
        return (view for view in self.views.values() if view.camera != primary.camera)


def _clients(args, tools):
    if not ({"segment", "geometry"} & set(tools)):
        return None, None
    from components.models.sam3.client import Sam3Client
    from rpent.utils.rpc import make_rpc_client

    segmenter = Sam3Client(make_rpc_client(args.sam3_endpoint))
    if "geometry" not in tools:
        return segmenter, None
    from components.models.molmo.client import MolmoClient
    from components.tools.rgbd.geometry.local_point_agent import LocalPointAgent

    return segmenter, LocalPointAgent(
        MolmoClient(make_rpc_client(args.molmo_endpoint), point_mode="native")
    )


def _bind(tool, frames, state, clients):
    if tool == "back_project":
        from components.tools.rgbd.back_project import back_project

        return partial(back_project, observations=frames), None
    segmenter, grounder = clients
    if tool == "segment":
        from components.tools.rgbd.segment import SegmentTool

        return (
            SegmentTool(observations=frames, state=state, segmenter=segmenter).segment,
            None,
        )
    from components.tools.rgbd.geometry.geometry_tool import GeometryTool

    geometry = GeometryTool(
        observations=frames, state=state, segmenter=segmenter, grounder=grounder
    )
    return geometry.geometry, geometry.reset_cache


def _run(tool, args, folder, clients):
    from rpent.session import EnvState

    sample = _json(folder / "sample.json")
    frames = _Frame(folder, sample)
    obj = _json(folder / "gt/object.json")
    camera = sample["cameras"][0]
    reference = _json(folder / "gt/geometry.json") if tool == "geometry" else None
    if reference and (radii := reference["world"].get("body_radii")):
        with np.load(folder / "gt" / radii["sections_file"]) as sections:
            radii["sections"] = np.split(sections["lines"], sections["split"])
    truth = {}
    for name, view in frames.views.items():
        if reference is not None:
            geometry = reference["world"] | reference["views"][name]
            truth[name] = {
                "geometry": geometry,
                # Fallback measurements retain the request camera's directional basis.
                "direction_camera": frames.views[camera].camera_to_world,
            }
            if "surface_point" in geometry:
                with np.load(folder / "gt" / geometry["surface_point"]) as hits:
                    truth[name]["xyz"] = hits["world_xyz_m"]
        else:
            gt = folder / "gt" / name
            with (
                Image.open(gt / "mask.png") as mask,
                np.load(gt / "ray_hits.npz") as hits,
            ):
                truth[name] = {
                    **_json(gt / "visible.json"),
                    "mask": np.asarray(mask.convert("L")) > 0,
                    "pixels": hits["pixels_rc"],
                    "xyz": hits["world_xyz_m"],
                    "up": view.up_direction,
                }
    modes = {}
    with TemporaryDirectory() as temp:
        state = EnvState(Path(temp))
        with state.record_step(state={}):
            pass
        call, reset = _bind(tool, frames, state, clients)
        for case in cases(tool, sample, truth[camera]):
            rows = []
            for index in range(-args.warmup, args.repeat):
                if reset:
                    reset()
                start = perf_counter_ns()
                try:
                    data = call(camera=camera, step=sample["step"], **case.inputs).data
                except Exception as exc:
                    data = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
                elapsed = (perf_counter_ns() - start) / 1e6
                if index < 0:
                    continue
                artifact = data.get("geometry_artifact")
                detail = state.load(artifact, step=sample["step"]) if artifact else {}
                field = data.get("geometry", {}).get(case.mode, {})
                fit = detail.get("geometry", {}).get(case.mode, {})
                if not field.get("fit_accepted") and fit.get("value") is not None:
                    field = {**field, "value": fit["value"], "fit_accepted": False}
                    data = {**data, "geometry": {case.mode: field}}
                source = field.get("source_camera", data.get("camera", camera))
                try:
                    reason, metrics = score(tool, case, data, truth[source], state)
                except (LookupError, ValueError, OSError, TypeError) as exc:
                    reason, metrics = f"Invalid result: {exc}", {}
                row = {
                    "success": reason is None,
                    "reason": reason,
                    "source_camera": source,
                    "latency_ms": elapsed,
                    "metrics": metrics,
                }
                if artifact:
                    row["view_evidence"] = detail["view_evidence"]
                if "required_geometry" in case.inputs:
                    row["fit_accepted"] = bool(field.get("fit_accepted"))
                rows.append(row)
            modes[case.mode] = {
                "inputs": case.inputs,
                "calls": rows,
                "summary": _summary(rows),
            }
    return {
        "id": sample["sample_id"],
        "target": obj["instance"],
        "camera": camera,
        "sampling": frames.sampling,
        "modes": modes,
    }


def _summary(rows):
    latencies = [row["latency_ms"] for row in rows]
    values = {}
    for row in rows:
        for name, value in row["metrics"].items():
            values.setdefault(name, []).append(value)
    successes = sum(row["success"] for row in rows)
    return {
        "calls": len(rows),
        "successes": successes,
        "success_rate": successes / len(rows),
        "latency_ms": dict(
            zip(
                ("p50", "p95"), np.percentile(latencies, [50, 95]).tolist(), strict=True
            )
        ),
        "metrics": {
            name: {"mean": float(np.mean(items)), "n": len(items)}
            for name, items in values.items()
        },
        "failures": dict(
            Counter(str(row["reason"]) for row in rows if not row["success"])
        ),
    }


def _report(output, report, groups):
    output.mkdir(parents=True, exist_ok=True)
    (output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    lines = [
        f"# Offline benchmark — {report['tool']}",
        "",
        f"Each eligible sample and mode uses {report['warmup']} warm-up(s) and {report['repeat']} measured repetition(s).",
        "Latency includes tool execution, RPC and artifact writes. Loading, warm-up and scoring are excluded. Geometry's step cache is cleared for each invocation.",
        "",
        "Success requires the requested measurement. A disjoint segmentation mask counts as a miss and its localization error is retained. Inspection-only geometry estimates are reported separately.",
        "",
        "| Group | Successful calls | Success rate | P50 ms | P95 ms | Mean metric (count) | Failures |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for label, stats in groups:
        if stats.get("status") == "skipped":
            lines.append(f"| {label} | skipped | — | — | — | — | {stats['reason']} |")
            continue
        metrics = ", ".join(
            f"{k}: {v['mean']:.4f} ({v['n']})" for k, v in stats["metrics"].items()
        )
        failures = ", ".join(f"{k} ({n})" for k, n in stats["failures"].items())
        latency = stats["latency_ms"]
        lines.append(
            f"| {label} | {stats['successes']}/{stats['calls']} | {stats['success_rate']:.1%} | {latency['p50']:.4f} | {latency['p95']:.4f} | {metrics or '—'} | {failures or '—'} |"
        )
    if report["tool"] == "all":
        lines.extend(["", *[f"- [{t}]({t}/report.md)" for t in report["tools"]]])
    elif report["samples"]:
        lines.extend(
            [
                "",
                "Offsets are in pixels (u, v) from the integer column and row.",
                "",
                "| Sample | Camera | " + " | ".join(SAMPLING) + " |",
                "|---|---|---:|---|---|",
            ]
        )
        for sample in report["samples"]:
            for cam, meta in sample["sampling"].items():
                lines.append(
                    f"| {sample['id']} | {cam} | "
                    + " | ".join(str(meta[k]) for k in SAMPLING)
                    + " |"
                )
    (output / "report.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    """Write all requested reports and exit nonzero on measured failures."""
    parser = argparse.ArgumentParser(
        prog="python -m tool_test.test_tool", description=__doc__
    )
    parser.add_argument("--tool", choices=[*TOOLS, "all"], required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--sample",
        type=Path,
        help="Sample directory created by python -m tool_test.record",
    )
    source.add_argument(
        "--dataset",
        type=Path,
        help="Directory of samples, e.g. tool_test/samples/libero",
    )
    parser.add_argument(
        "--repeat", type=int, default=1, help="Measured calls per mode and sample"
    )
    parser.add_argument(
        "--warmup", type=int, default=0, help="Unmeasured calls per mode and sample"
    )
    parser.add_argument(
        "--sam3-endpoint", help="Existing RPent SAM3-compatible endpoint"
    )
    parser.add_argument(
        "--molmo-endpoint", help="Existing RPent Molmo-compatible endpoint"
    )
    parser.add_argument("--label", help="Backend/checkpoint identifier for comparisons")
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Report directory, e.g. tool_test/reports/segment",
    )
    args = parser.parse_args()
    if args.repeat < 1 or args.warmup < 0:
        parser.error("Expected repeat >= 1 and warmup >= 0")
    folders = (
        [args.sample]
        if args.sample
        else sorted(path.parent for path in args.dataset.glob("*/sample.json"))
    )
    if not folders:
        parser.error("No sample.json files found under the dataset directory")
    tools = TOOLS if args.tool == "all" else (args.tool,)
    eligible = []
    if "geometry" in tools:
        for folder in folders:
            declared = bool(_json(folder / "sample.json").get("geometry_modes"))
            if declared != (folder / "gt/geometry.json").is_file():
                parser.error(f"Incomplete geometry manifest in {folder}")
            if declared:
                eligible.append(folder)
    active = [t for t in tools if t != "geometry" or eligible]
    if {"segment", "geometry"}.intersection(active) and not args.sam3_endpoint:
        parser.error(f"{args.tool} requires --sam3-endpoint")
    if "geometry" in active and not args.molmo_endpoint:
        parser.error("Geometry samples require --molmo-endpoint")
    destinations = {
        t: args.output / t if args.tool == "all" else args.output for t in tools
    }
    if any(
        (p / f).exists()
        for p in [args.output, *destinations.values()]
        for f in ("report.md", "report.json")
    ):
        parser.error("Output already contains a report")
    clients = _clients(args, active)
    common = {
        "warmup": args.warmup,
        "repeat": args.repeat,
        "sample_count": len(folders),
        "host": platform.node(),
        "sam3_endpoint": args.sam3_endpoint,
        "molmo_endpoint": args.molmo_endpoint,
    }
    summaries = {}
    for tool in tools:
        if tool not in active:
            skipped = {
                "status": "skipped",
                "reason": f"None of the {len(folders)} input samples declare geometry modes and references.",
                "calls": 0,
            }
            summaries[tool] = skipped
            _report(
                destinations[tool],
                {
                    **common,
                    "tool": tool,
                    "sample_count": 0,
                    "summary": skipped,
                    "samples": [],
                    "modes": {},
                },
                [(tool, skipped)],
            )
            from rpent.utils.logging import get_logger

            get_logger("offline_benchmark").info(
                "geometry skipped: %s", skipped["reason"]
            )
            continue
        samples = [
            _run(tool, args, folder, clients)
            for folder in (eligible if tool == "geometry" else folders)
        ]
        by_mode = defaultdict(list)
        details = []
        for sample in samples:
            for mode, result in sample["modes"].items():
                by_mode[mode].extend(result["calls"])
                details.append((f"{sample['id']} / {mode}", result["summary"]))
        modes = {mode: _summary(rows) for mode, rows in by_mode.items()}
        summary = _summary([row for rows in by_mode.values() for row in rows])
        report = {
            **common,
            "tool": tool,
            "sample_count": len(samples),
            "backend": args.label
            or {"back_project": "RPent", "segment": "SAM3", "geometry": "Molmo + SAM3"}[
                tool
            ],
            "summary": summary,
            "modes": modes,
            "samples": samples,
        }
        _report(
            destinations[tool], report, [("Overall", summary), *modes.items(), *details]
        )
        summaries[tool] = summary
    if args.tool == "all":
        _report(
            args.output,
            {**common, "tool": "all", "tools": summaries},
            summaries.items(),
        )
    if any(s.get("failures") for s in summaries.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
