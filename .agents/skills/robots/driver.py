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

"""Read-only inspection and command preview for RPent component CI and GPU E2E suites.

Reads ``tests/e2e_tests/suites/*.toml`` and ``tests/tooling/ci_targets.py``
directly so verification commands never drift from Simulator CI.

Subcommands::

    list                                list all declarative suites and cases
    plan [--base REF]                   show CI install/eval jobs for current diff
    check-resources [SUITE|all]         check local shared resources, env vars, VRAM
    dry-run <SUITE> [--case NAME]       print exact CI/local run commands
"""

from __future__ import annotations

import argparse
import os
import shlex
import sys
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

SKILLS_DIR = Path(__file__).resolve().parents[1]
if str(SKILLS_DIR) not in sys.path:
    sys.path.insert(0, str(SKILLS_DIR))

import route  # noqa: E402


def _ensure_repo_on_path(root: Path) -> None:
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)


def cmd_list(root: Path) -> int:
    """Print every declarative suite, its component, and its cases."""
    _ensure_repo_on_path(root)
    from tests.e2e_tests.suite import discover_suites

    suites = discover_suites(root / "tests" / "e2e_tests" / "suites")
    if not suites:
        print("No declarative E2E suites found under tests/e2e_tests/suites/.")
        return 0
    print(f"{'SUITE':<14} {'COMPONENT':<18} {'CASE':<16} {'GPUS':<5} MODELS / GATES")
    print("-" * 82)
    for suite_name, suite in suites.items():
        comp = str(suite.get("component", "-"))
        for case in suite.get("cases") or ():
            cname = str(case.get("name", "-"))
            gpus = str(case.get("gpus", 1))
            parts: list[str] = []
            models = [str(m) for m in (case.get("models") or ())]
            if models:
                parts.append(",".join(models))
            req_env = [str(v) for v in (case.get("require_env") or ())]
            if req_env:
                parts.append(f"require_env={','.join(req_env)}")
            opt_in = case.get("opt_in_env")
            if opt_in:
                parts.append(f"opt_in={opt_in}")
            min_mem = case.get("min_gpu_memory_gb")
            if min_mem is not None:
                parts.append(f"vram>={min_mem}G")
            print(
                f"{suite_name:<14} {comp:<18} {cname:<16} {gpus:<5} {' | '.join(parts) or '-'}"
            )
    return 0


def cmd_plan(root: Path, base: str | None) -> int:
    """Run ``tests.tooling.ci_targets.plan_ci`` on the current working-tree diff."""
    _ensure_repo_on_path(root)
    from tests.tooling.ci_targets import plan_ci

    resolved_base = base or route.default_base()
    changed = list(
        dict.fromkeys(
            p
            for c in route.changes(resolved_base)
            for p in ((c.old_path, c.path) if c.old_path else (c.path,))
        )
    )
    plan = plan_ci(changed, root)
    install_jobs: list[dict[str, Any]] = plan["install_jobs"]
    eval_jobs: list[dict[str, Any]] = plan["eval_jobs"]
    suites: list[str] = plan["suites"]

    print(
        f"Base: {resolved_base} (merge base {route.merge_base(resolved_base)[:9]}) · "
        f"{len(changed)} changed file(s)"
    )
    print(f"Suites ({len(suites)}): {', '.join(suites) or 'none'}")
    print(
        f"Install jobs ({len(install_jobs)}): "
        f"{', '.join(j['component'] for j in install_jobs) or 'none'}"
    )
    print(
        f"Eval jobs ({len(eval_jobs)}): "
        + (
            ", ".join(
                f"{j['id']} ({j['gpus']}GPU, {j['venv_mode']})" for j in eval_jobs
            )
            or "none"
        )
    )
    return 0


def cmd_check_resources(
    root: Path, suite_arg: str, case_filter: str | None, gpus_arg: str
) -> int:
    """Inspect whether this host has the assets, env vars, and VRAM for a suite."""
    _ensure_repo_on_path(root)
    from tests.e2e_tests.suite import (
        discover_suites,
        load_suite,
        resolve_case,
        shared_root,
    )

    suites_dir = root / "tests" / "e2e_tests" / "suites"
    if suite_arg == "all":
        suites = discover_suites(suites_dir)
    else:
        suites = {suite_arg: load_suite(suite_arg, suites_dir)}

    gpu_list = [g.strip() for g in gpus_arg.split(",") if g.strip()] or ["0"]
    print(f"RPENT_SHARED_ROOT={shared_root()} · GPUs={','.join(gpu_list)}")
    any_missing = False
    matched_cases = 0
    known_cases: list[str] = []
    for suite_name, suite in suites.items():
        for case in suite.get("cases") or ():
            cname = str(case.get("name", ""))
            known_cases.append(f"{suite_name}:{cname}")
            if case_filter and cname != case_filter:
                continue
            matched_cases += 1
            needed_gpus = int(case.get("gpus", 1))
            # Pad with the caller's last provided GPU so placeholder resolution
            # works without probing unallocated GPU ordinals via nvidia-smi.
            padded_gpus = gpu_list + [gpu_list[-1]] * max(
                0, needed_gpus - len(gpu_list)
            )
            resolved = resolve_case(
                suite,
                case,
                output_dir=Path("/tmp/rpent-preflight-check"),
                gpu=padded_gpus[0],
                gpus=padded_gpus,
            )
            missing: list[str] = list(resolved["missing"])
            if len(gpu_list) < needed_gpus:
                missing.insert(
                    0, f"needs {needed_gpus} GPUs (only {len(gpu_list)} provided)"
                )
            status = "READY" if not missing else "MISSING"
            if missing:
                any_missing = True
            detail = "; ".join(missing) if missing else "all resources present"
            print(f"  [{status:<7}] {suite_name}:{cname} — {detail}")
    if case_filter and matched_cases == 0:
        raise SystemExit(
            f"error: unknown case {case_filter!r} in {suite_arg!r}; "
            f"known: {', '.join(known_cases) or 'none'}"
        )
    return 1 if (any_missing and suite_arg != "all") else 0


def cmd_dry_run(
    root: Path,
    suite_name: str,
    case_name: str | None,
    mode: str | None,
    output_dir: str,
    venv_root: str,
) -> int:
    """Print the exact command sequence matching Simulator CI or local debugging."""
    resolved_mode = mode or ("ci" if case_name else "legacy")
    if resolved_mode == "legacy" and case_name:
        raise SystemExit(
            "error: --mode legacy runs the entire suite and does not support --case; "
            "use --mode ci or --mode pytest"
        )
    _ensure_repo_on_path(root)
    from tests.e2e_tests.suite import load_suite, resolve_value, shared_root

    suite = load_suite(suite_name, root / "tests" / "e2e_tests" / "suites")
    comp = str(suite["component"])
    cases = list(suite.get("cases") or ())
    selected = [c for c in cases if c.get("name") == case_name] if case_name else cases
    if case_name and not selected:
        known = ", ".join(str(c.get("name")) for c in cases)
        raise SystemExit(
            f"error: unknown case {case_name!r} in suite {suite_name!r}; known: {known}"
        )

    max_gpus = max((int(c.get("gpus", 1)) for c in selected), default=1)
    gpu_val = ",".join(str(i) for i in range(max_gpus))

    print(f"# Suite: {suite_name} (component: {comp}, max GPUs: {max_gpus})")
    print(f"export CUDA_VISIBLE_DEVICES={gpu_val}")
    print("export MUJOCO_GL=egl")
    print("export PYOPENGL_PLATFORM=egl")
    if resolved_mode == "legacy":
        print(
            f"bash tests/e2e_tests/run_gpu_suite.sh {shlex.quote(suite_name)} "
            f"{shlex.quote(output_dir)} {shlex.quote(venv_root)}"
        )
    elif resolved_mode == "ci":
        venv_dir = f"{venv_root.rstrip('/')}/{comp}"
        print(
            f"bash tests/e2e_tests/run_gpu_suite.sh install {shlex.quote(comp)} "
            f"{shlex.quote(output_dir + '/install')} {shlex.quote(venv_dir)} --portable"
        )
        for case in selected:
            cname = str(case["name"])
            print(
                f"bash tests/e2e_tests/run_gpu_suite.sh eval {shlex.quote(suite_name)} "
                f"{shlex.quote(cname)} {shlex.quote(output_dir + '/' + cname)} {shlex.quote(venv_dir)}"
            )
    else:
        venv_dir = f".venv-{suite_name}-dev"
        print(
            f"./rpent-install.sh install {shlex.quote(comp)} infra-dev --venv {venv_dir}"
        )
        setup = suite.get("setup")
        if isinstance(setup, dict):
            notes: list[str] = []
            if setup.get("reinstall_copy_pkg"):
                notes.append(f"reinstall_copy_pkg={setup['reinstall_copy_pkg']!r}")
            if setup.get("materialize_pkgs"):
                notes.append(f"materialize_pkgs={setup['materialize_pkgs']!r}")
            if notes:
                print(
                    f"# Note: suite [setup] requires {', '.join(notes)}; "
                    f"for full venv setup run `driver.py dry-run {suite_name} --mode ci` first."
                )
            post_cmd = setup.get("post_install_cmd")
            if isinstance(post_cmd, list) and post_cmd:
                resolved_tokens = [
                    resolve_value(
                        str(tok),
                        shared=shared_root(),
                        output_dir=output_dir,
                        python=f"{venv_dir}/bin/python",
                    )
                    for tok in post_cmd
                ]
                print(f'PATH="{venv_dir}/bin:$PATH" {shlex.join(resolved_tokens)}')
        case_env = f"RPENT_E2E_CASE={shlex.quote(case_name)} " if case_name else ""
        print(
            f"RPENT_E2E_SUITE={shlex.quote(suite_name)} {case_env}"
            f"{venv_dir}/bin/python -m pytest tests/e2e_tests/test_suites.py -v"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="list all declarative suites and cases")

    p_plan = sub.add_parser("plan", help="preview CI install and eval jobs for diff")
    p_plan.add_argument("--base", help="compare against this ref (default: RPent main)")

    p_res = sub.add_parser(
        "check-resources", help="check host resources, env vars, and VRAM"
    )
    p_res.add_argument(
        "suite", nargs="?", default="all", help="suite name or 'all' (default: all)"
    )
    p_res.add_argument("--case", help="filter to a single case name")
    p_res.add_argument(
        "--gpus",
        default=os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
        help="comma-separated GPU ordinals (default: CUDA_VISIBLE_DEVICES or 0)",
    )

    p_dry = sub.add_parser("dry-run", help="print exact shell commands for a suite")
    p_dry.add_argument("suite", help="declarative suite name under suites/*.toml")
    p_dry.add_argument("--case", help="optional single case name")
    p_dry.add_argument(
        "--mode",
        choices=("legacy", "ci", "pytest"),
        default=None,
        help="command mode: legacy (full suite), ci (install+eval, default with --case), or pytest (dev debug)",
    )
    p_dry.add_argument(
        "--output-dir", default="/tmp/rpent-e2e-out", help="output directory path"
    )
    p_dry.add_argument(
        "--venv-root", default="/tmp/rpent-e2e-venvs", help="virtualenv root path"
    )

    args = parser.parse_args(argv)
    root = route.REPO_ROOT
    if args.cmd == "list":
        return cmd_list(root)
    if args.cmd == "plan":
        return cmd_plan(root, args.base)
    if args.cmd == "check-resources":
        return cmd_check_resources(root, args.suite, args.case, args.gpus)
    if args.cmd == "dry-run":
        return cmd_dry_run(
            root, args.suite, args.case, args.mode, args.output_dir, args.venv_root
        )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
