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

"""``rpent`` environment commands: list, check, install, and doctor."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from rpent.cli.checkout import (
    CheckoutNotFoundError,
    find_default_component_venvs,
    resolve_checkout,
)
from rpent.install.errors import InstallConfigError, InstallError
from rpent.install.installer import (
    FAIL,
    check_installation,
    current_venv,
    default_venv,
    find_uv,
    inspect_installation,
    install,
    resolve_targets,
)
from rpent.install.manifest import discover, prefix
from rpent.install.mirrors import apply_mirror_env
from rpent.install.resolve import (
    Resolution,
    choose_python,
    read_core_dependencies,
    read_planner_dependencies,
    resolve_resolution,
)

_KINDS = ("robot", "sim", "model", "tool", "infra")


def command_list(args: argparse.Namespace) -> int:
    """Print every component and what it requires."""
    catalog = discover(args.root)
    headings = {
        "robot": "Robots",
        "sim": "Simulators",
        "model": "Models",
        "tool": "Tools",
        "infra": "Infrastructure",
    }
    has_external = False
    for kind, heading in headings.items():
        components = sorted(
            (c for c in catalog.components.values() if c.kind == kind),
            key=lambda c: c.name,
        )
        if not components:
            continue
        print(heading)
        for component in components:
            requires = ", ".join(component.requires) or "-"
            if component.external_runtime:
                has_external = True
                tag = " [external runtime]"
            else:
                tag = ""
            print(f"  {component.name:<20} requires {requires}{tag}")
        print()
    if has_external:
        print(
            "[external runtime] installs the RPent RPC adapter only; "
            "run the model runtime/server in its own environment."
        )
    return 0


def _normalize_target(kind: str, value: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise InstallConfigError(f"--{kind} requires a component name")
    kind_prefix = prefix(kind)
    if cleaned.startswith(kind_prefix):
        return cleaned
    for other_kind in _KINDS:
        if other_kind == kind:
            continue
        other_prefix = prefix(other_kind)
        if cleaned.startswith(other_prefix):
            bare = cleaned[len(other_prefix) :]
            raise InstallConfigError(
                f"{cleaned!r} is a {other_kind} component; "
                f"pass --{other_kind} {bare} instead of --{kind} {cleaned}"
            )
    return f"{kind_prefix}{cleaned}"


def _collect_targets(args: argparse.Namespace) -> list[str]:
    """Collect deduplicated targets from positional names and orthogonal flags."""
    collected: list[str] = list(args.targets)
    for attr, kind in (
        ("robots", "robot"),
        ("sims", "sim"),
        ("models", "model"),
        ("tools", "tool"),
        ("infras", "infra"),
    ):
        for raw in getattr(args, attr, ()):
            collected.append(_normalize_target(kind, raw))
    return list(dict.fromkeys(collected))


def _add_target_flags(subparser: argparse.ArgumentParser) -> None:
    """Attach RLinf-style orthogonal component selectors to a subparser."""
    subparser.add_argument(
        "--robot",
        dest="robots",
        action="append",
        default=[],
        metavar="NAME",
        help="select a robot component (e.g. libero -> robot-libero); repeatable",
    )
    subparser.add_argument(
        "--env",
        dest="robots",
        action="append",
        default=argparse.SUPPRESS,
        metavar="NAME",
        help=argparse.SUPPRESS,
    )
    subparser.add_argument(
        "--sim",
        dest="sims",
        action="append",
        default=[],
        metavar="NAME",
        help="select a simulator component (e.g. libero -> sim-libero); repeatable",
    )
    subparser.add_argument(
        "--model",
        dest="models",
        action="append",
        default=[],
        metavar="NAME",
        help="select a model component (e.g. openpi -> model-openpi); repeatable",
    )
    subparser.add_argument(
        "--tool",
        dest="tools",
        action="append",
        default=[],
        metavar="NAME",
        help="select a tool component (e.g. flywheel -> tool-flywheel); repeatable",
    )
    subparser.add_argument(
        "--infra",
        dest="infras",
        action="append",
        default=[],
        metavar="NAME",
        help="select an infra component (e.g. dev -> infra-dev); repeatable",
    )
    subparser.add_argument(
        "--use-mirror",
        action="store_true",
        help=(
            "use China mirrors for PyPI, Python downloads, and GitHub clones "
            "(respects GITHUB_PREFIX and --index-url)"
        ),
    )


def _report_resolution(
    label: str,
    resolution: Resolution,
    *,
    root: Path,
    uv: str | None,
    use_mirror: bool = False,
) -> bool:
    if not resolution.ok:
        print(f"{label}: FAIL")
        for error in resolution.errors:
            print(f"  {error}")
        return True
    count = len(resolution.components)
    noun = "component" if count == 1 else "components"
    if uv is None:
        print(f"{label}: ok, {count} {noun}")
        return False
    python = choose_python(resolution.components.values())
    env = (
        apply_mirror_env(
            os.environ,
            use_mirror=True,
            index_url=resolution.index_url,
        )
        if use_mirror
        else None
    )
    try:
        resolved_text = resolve_resolution(
            resolution,
            root=root,
            uv=uv,
            python=python,
            core_dependencies=read_core_dependencies(root),
            planner_dependencies=read_planner_dependencies(root),
            env=env,
        )
    except InstallError as exc:
        print(f"{label}: FAIL")
        print(f"  {exc}")
        return True
    pinned = sum(
        1
        for line in resolved_text.splitlines()
        if line and not line.startswith((" ", "#"))
    )
    print(f"{label}: ok, {count} {noun}, uv resolved {pinned} packages")
    return False


def command_check(args: argparse.Namespace) -> int:
    """Validate component manifests and resolutions without installing."""
    if args.use_mirror and not args.resolve:
        print("--use-mirror requires --resolve", file=sys.stderr)
        return 2
    catalog = discover(args.root)
    requested = _collect_targets(args)
    if args.all and requested:
        print(
            "--all checks every component; do not name components with it",
            file=sys.stderr,
        )
        return 2
    names = sorted(catalog.components) if args.all else requested
    if not names:
        print(
            "pass a component name, --robot/--model/--sim/--tool/--infra, or --all",
            file=sys.stderr,
        )
        return 2
    unknown = [name for name in names if name not in catalog.components]
    for name in unknown:
        known = ", ".join(sorted(catalog.components))
        print(f"unknown component {name!r}; known components: {known}", file=sys.stderr)
    failed = bool(unknown)
    uv = find_uv() if args.resolve else None
    use_mirror = bool(args.resolve and args.use_mirror)
    targets = [name for name in names if name in catalog.components]

    if len(targets) > 1 and not args.all:
        resolution = resolve_targets(targets, catalog, root=args.root)
        failed |= _report_resolution(
            " ".join(targets),
            resolution,
            root=args.root,
            uv=uv,
            use_mirror=use_mirror,
        )
        if not resolution.ok:
            for name in targets:
                failed |= _report_resolution(
                    name,
                    resolve_targets([name], catalog, root=args.root),
                    root=args.root,
                    uv=uv,
                    use_mirror=use_mirror,
                )
        return 1 if failed else 0

    for name in targets:
        failed |= _report_resolution(
            name,
            resolve_targets([name], catalog, root=args.root),
            root=args.root,
            uv=uv,
            use_mirror=use_mirror,
        )
    return 1 if failed else 0


def command_install(args: argparse.Namespace) -> int:
    """Create or update a virtualenv for the named components."""
    targets = _collect_targets(args)
    if not targets:
        print(
            "name at least one component or pass --robot/--model/--sim/--tool/--infra",
            file=sys.stderr,
        )
        return 2
    install(
        targets,
        root=args.root,
        venv=args.venv,
        python_version=args.python,
        dry_run=args.dry_run,
        force=args.force,
        index_url=args.index_url,
        torch_backend=args.torch_backend,
        use_mirror=args.use_mirror,
        probe=not args.no_probe,
        verbose=True,
    )
    return 0


def command_doctor(args: argparse.Namespace) -> int:
    """Diagnose the active or selected virtualenv."""
    if args.venv is not None and args.robot is not None:
        print("--venv and --robot cannot be combined", file=sys.stderr)
        return 2
    if args.robot is not None:
        raw_robot = args.robot.strip()
        if not raw_robot:
            raise InstallConfigError("--robot requires a component name")
        for other_kind in _KINDS:
            if other_kind != "robot" and raw_robot.startswith(prefix(other_kind)):
                raise InstallConfigError(
                    f"{raw_robot!r} is a {other_kind} component; "
                    "pass --venv <dir> to diagnose non-robot environments"
                )
        target = _normalize_target("robot", raw_robot)
        catalog = discover(args.root)
        if target not in catalog.components:
            known = ", ".join(
                sorted(n for n, c in catalog.components.items() if c.kind == "robot")
            )
            raise InstallConfigError(
                f"unknown robot component {target!r}; known robots: {known}"
            )
        matches = find_default_component_venvs(args.root, target)
        if len(matches) == 1:
            venv = matches[0]
        elif len(matches) > 1:
            found = ", ".join(str(path) for path in matches)
            raise InstallConfigError(
                f"multiple default environments contain {target!r}: {found}; "
                "pass --venv <dir> to select one"
            )
        else:
            venv = default_venv(args.root, [target])
    else:
        venv = args.venv or current_venv()
    if venv is None:
        print(
            "no active virtualenv; activate one, pass --venv, or pass --robot",
            file=sys.stderr,
        )
        return 2
    if args.fingerprint:
        report = inspect_installation(venv)
        if report is None:
            print(f"{venv} has no installation fingerprint", file=sys.stderr)
            return 1
        print(f"venv: {report['venv']}")
        print(f"sha256: {report['sha256']}")
        for key in sorted(report["fingerprint"]):
            value = report["fingerprint"][key]
            if isinstance(value, dict):
                print(f"{key}:")
                for nested, nested_value in sorted(value.items()):
                    print(f"  {nested}: {nested_value}")
            else:
                print(f"{key}: {value}")
        return 0
    checks = check_installation(venv, root=args.root)
    for check in checks:
        print(f"{check.status:<4} {check.message}")
    return 1 if any(check.status == FAIL for check in checks) else 0


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser for ``rpent`` environment commands."""
    parser = argparse.ArgumentParser(
        prog="rpent",
        description="Install and diagnose RPent component environments.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="RPent checkout containing component manifests.",
    )
    subcommands = parser.add_subparsers(dest="command", required=True)

    listing = subcommands.add_parser("list", help="list available components")
    listing.set_defaults(handler=command_list)

    check = subcommands.add_parser("check", help="check components without installing")
    check.add_argument("targets", nargs="*", metavar="COMPONENT")
    _add_target_flags(check)
    check.add_argument(
        "--all", action="store_true", help="check every component individually"
    )
    check.add_argument(
        "--resolve",
        action="store_true",
        help="also verify dependency resolution with uv",
    )
    check.set_defaults(handler=command_check)

    installer = subcommands.add_parser(
        "install", help="install components and their requirements into a virtualenv"
    )
    installer.add_argument("targets", nargs="*", metavar="COMPONENT")
    _add_target_flags(installer)
    installer.add_argument("--venv", type=Path, help="target virtualenv path")
    installer.add_argument(
        "--python",
        default=None,
        help="Python version to provision for the virtualenv (e.g. 3.11 or 3.12)",
    )
    installer.add_argument(
        "--dry-run", action="store_true", help="print generated requirements only"
    )
    installer.add_argument(
        "--force",
        action="store_true",
        help="recreate an existing virtualenv at --venv",
    )
    installer.add_argument(
        "--index-url",
        default=None,
        help="override the primary Python package index URL (e.g. a PyPI mirror)",
    )
    installer.add_argument(
        "--torch-backend",
        default=None,
        help="set UV_TORCH_BACKEND (e.g. auto, cpu, cu124, cu126, cu128)",
    )
    installer.add_argument(
        "--no-probe",
        action="store_true",
        help="skip post-install import probes (e.g. when followed immediately by doctor)",
    )
    installer.set_defaults(handler=command_install)

    doctor = subcommands.add_parser("doctor", help="diagnose an installed virtualenv")
    doctor.add_argument("--venv", type=Path)
    doctor.add_argument(
        "--robot",
        dest="robot",
        default=None,
        metavar="NAME",
        help="diagnose the default virtualenv for a robot component (e.g. libero)",
    )
    doctor.add_argument(
        "--fingerprint",
        action="store_true",
        help="print the stored installation fingerprint",
    )
    doctor.set_defaults(handler=command_doctor)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run ``rpent`` environment commands and return a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    needs_checkout = not (
        args.command == "doctor" and args.fingerprint and args.robot is None
    )
    if needs_checkout:
        try:
            resolved = resolve_checkout(args.root, package_file=Path(__file__))
        except CheckoutNotFoundError as exc:
            parser.error(str(exc))
        if resolved is None:
            parser.error(
                "could not locate an RPent checkout; run from a checkout "
                "or pass --root <dir>"
            )
        args.root = resolved
    try:
        return args.handler(args)
    except (InstallError, InstallConfigError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
