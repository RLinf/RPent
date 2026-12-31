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

"""Check changed RPent robot integrations, manifests, layout, packaging, and GPU e2e.

Thin adapter over ``tests/tooling/ci_paths.py`` and ``tests/tooling/static_checks.py``.

Usage::

    python3 .agents/skills/robots/check.py              # files changed against main
    python3 .agents/skills/robots/check.py --ci         # static + manifests + layout
    python3 .agents/skills/robots/check.py --ci-static  # static checks only
    python3 .agents/skills/robots/check.py FILE ...
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path
from types import ModuleType

sys.dont_write_bytecode = True

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import route  # noqa: E402


def _load_tooling_module(name: str, root: Path | None = None) -> ModuleType:
    """Load ``tests/tooling/<name>.py`` from ``root`` or the skills checkout fallback."""
    candidates = [root or route.REPO_ROOT, route.SKILLS_DIR.parents[1]]
    for candidate in candidates:
        path = candidate / "tests" / "tooling" / f"{name}.py"
        if not path.is_file():
            continue
        mod_name = f"_rpent_tooling_{name}_{abs(hash(path.resolve()))}"
        cached = sys.modules.get(mod_name)
        if cached is not None:
            return cached
        spec = importlib.util.spec_from_file_location(mod_name, path)
        if spec is None or spec.loader is None:
            continue
        module = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            sys.modules.pop(mod_name, None)
            raise
        return module
    raise FileNotFoundError(f"tests/tooling/{name}.py not found in {candidates!r}")


_ci_paths = _load_tooling_module("ci_paths")
_static_checks = _load_tooling_module("static_checks")

PYPROJECT: str = _static_checks.PYPROJECT
SETUP_PY: str = _static_checks.SETUP_PY
MANIFEST_IN: str = _static_checks.MANIFEST_IN
GPU_RUNNER: str = _static_checks.GPU_RUNNER
GPU_TARGETS: str = _static_checks.GPU_TARGETS
GPU_SUITES_PREFIX: str = _static_checks.GPU_SUITES_PREFIX
REQUIRED_EXPORTS: tuple[str, ...] = _static_checks.REQUIRED_EXPORTS
OPTIONAL_ROOTS: frozenset[str] = _static_checks.OPTIONAL_ROOTS


def _to_findings(items: list[object]) -> list[route.Finding]:
    return [
        route.Finding(
            item.severity,  # type: ignore[attr-defined]
            item.path,  # type: ignore[attr-defined]
            item.line,  # type: ignore[attr-defined]
            item.rule,  # type: ignore[attr-defined]
            item.message,  # type: ignore[attr-defined]
        )
        for item in items
    ]


def _install_scope(root: Path | None = None) -> tuple[tuple[str, ...], frozenset[str]]:
    """Return ``(global_install_prefixes, global_install_files)`` from ``ci_paths.py``."""
    mod = _load_tooling_module("ci_paths", root)
    return mod.INSTALL_GLOBAL_PREFIXES, frozenset(mod.INSTALL_GLOBAL_FILES)


def check_exports(robot_dir: str, root: Path | None = None) -> list[route.Finding]:
    """Check that ``robots/<name>/__init__.py`` exposes ``get_robot_spec`` and ``open_session``."""
    return _to_findings(
        _static_checks.check_exports(robot_dir, root or route.REPO_ROOT)
    )


def check_lazy_imports(rel: str, root: Path | None = None) -> list[route.Finding]:
    """Flag top-level imports of optional simulator/VLA/hardware packages in entry modules."""
    return _to_findings(_static_checks.check_lazy_imports(rel, root or route.REPO_ROOT))


def check_manifests(root: Path | None = None) -> list[route.Finding]:
    """Validate all ``component.toml`` manifests and offline dependency resolutions."""
    base = (root or route.REPO_ROOT).resolve()
    if not any(base.glob("robots/*/component.toml")) and not any(
        base.glob("components/*/*/component.toml")
    ):
        return []
    install_dir = base / "rpent" / "install"
    code_root = base if install_dir.is_dir() else route.REPO_ROOT.resolve()
    if not (code_root / "rpent" / "install").is_dir():
        return []

    code_root_str = str(code_root)
    added_path = False
    if code_root_str not in sys.path:
        sys.path.insert(0, code_root_str)
        added_path = True
    try:
        from rpent.install.errors import InstallConfigError, InstallError
        from rpent.install.installer import resolve_targets
        from rpent.install.manifest import discover
    except ModuleNotFoundError as exc:
        print(f"skipped: component manifest check needs {exc.name}")
        return []
    finally:
        if added_path and code_root_str in sys.path:
            sys.path.remove(code_root_str)

    try:
        catalog = discover(base)
    except (InstallConfigError, InstallError) as exc:
        msg = str(exc)
        rel = "component.toml"
        prefix = str(base) + "/"
        if msg.startswith(prefix):
            raw_path, _, rest = msg[len(prefix) :].partition(":")
            if raw_path:
                rel = raw_path
                msg = rest.strip() or msg
        return [route.Finding("major", rel, None, "robots/manifest", msg)]

    findings: list[route.Finding] = []
    for name in sorted(catalog.components):
        comp = catalog.components[name]
        rel = comp.manifest.relative_to(base).as_posix()
        try:
            resolution = resolve_targets([name], catalog, root=base)
        except ModuleNotFoundError as exc:
            print(f"skipped: component manifest check needs {exc.name}")
            return []
        except (InstallConfigError, InstallError) as exc:
            findings.append(
                route.Finding("major", rel, None, "robots/manifest", str(exc))
            )
            continue
        if not resolution.ok:
            for err in resolution.errors:
                findings.append(
                    route.Finding("major", rel, None, "robots/manifest", err)
                )
    return findings


def check_layout(root: Path | None = None) -> list[route.Finding]:
    """Run ``tests/tooling/layout.py`` against ``root``."""
    return route.run_layout_check("robots/layout", root)


def check_packaging(root: Path | None = None) -> list[route.Finding]:
    """Validate ``pyproject.toml``, ``setup.py``, and ``MANIFEST.in`` packaging metadata."""
    return _to_findings(_static_checks.check_packaging(root or route.REPO_ROOT))


def check_e2e_syntax(rel: str, root: Path | None = None) -> list[route.Finding]:
    """Verify a shell script parses cleanly under ``bash -n``."""
    return _to_findings(
        _static_checks.check_shell_syntax(
            rel, root or route.REPO_ROOT, rule="robots/e2e-syntax"
        )
    )


def check_e2e_targets(root: Path | None = None) -> list[route.Finding]:
    """Validate declarative E2E suite TOMLs under ``tests/e2e_tests/suites/``."""
    return _to_findings(_static_checks.check_e2e_targets(root or route.REPO_ROOT))


def run_ci_static(root: Path | None = None) -> list[route.Finding]:
    """Run repo-wide static checks (exports, lazy imports, packaging, E2E suites, shell syntax)."""
    base = root or route.REPO_ROOT
    resolved = base.resolve()
    findings: list[route.Finding] = []

    robots_root = base / "robots"
    if robots_root.is_dir():
        for child in sorted(robots_root.iterdir()):
            if child.is_dir() and not child.name.startswith(("_", ".")):
                robot_dir = f"robots/{child.name}"
                findings += check_exports(robot_dir, base)
                for entry in (f"{robot_dir}/__init__.py", f"{robot_dir}/robot_spec.py"):
                    if (base / entry).is_file():
                        findings += check_lazy_imports(entry, base)

    findings += check_packaging(base)
    findings += check_e2e_targets(base)

    for rel in _static_checks.collect_static_shell_scripts(base):
        if not route.session_once(f"bash-n:{resolved}:{rel}"):
            continue
        findings += check_e2e_syntax(rel, base)

    return findings


def main(argv: list[str] | None = None) -> int:
    parser = route.check_parser(__doc__.splitlines()[0])
    parser.add_argument(
        "--ci-static",
        action="store_true",
        help="Run repo-wide static checks (exports, lazy imports, packaging, e2e suites, shell syntax)",
    )
    args = parser.parse_args(argv)
    if args.ci:
        return route.report(
            "robots",
            [*run_ci_static(), *check_manifests(), *check_layout()],
        )
    if args.ci_static:
        return route.report("robots", run_ci_static())

    selection = route.select("robots", args)
    findings: list[route.Finding] = []
    install_prefixes, install_files = _install_scope()
    packaging_files = {PYPROJECT, SETUP_PY, MANIFEST_IN} | {
        p for p in install_files if not p.startswith((".github/", "tests/"))
    }
    bootstrap_scripts = {p for p in install_files if p.endswith(".sh")}

    resolved = route.REPO_ROOT.resolve()
    touched_robots: set[str] = set()
    for change in selection.changes:
        match = re.match(r"^(robots/[a-zA-Z0-9_]+)/", change.path)
        if (
            match
            and not match.group(1).endswith("/__pycache__")
            and (route.REPO_ROOT / match.group(1)).is_dir()
        ):
            touched_robots.add(match.group(1))
        if change.status == "D":
            continue
        if (
            change.path in bootstrap_scripts
            or change.path.startswith(("tests/e2e_tests/", "tests/tooling/"))
        ) and change.path.endswith(".sh"):
            if not route.session_once(f"bash-n:{resolved}:{change.path}"):
                continue
            findings += check_e2e_syntax(change.path)

    if selection.all_lines:
        robots_root = route.REPO_ROOT / "robots"
        if robots_root.is_dir():
            for child in sorted(robots_root.iterdir()):
                if child.is_dir() and not child.name.startswith(("_", ".")):
                    touched_robots.add(f"robots/{child.name}")

    for robot_dir in sorted(touched_robots):
        findings += check_exports(robot_dir)
        for entry in (f"{robot_dir}/__init__.py", f"{robot_dir}/robot_spec.py"):
            if (route.REPO_ROOT / entry).is_file():
                entry_findings = check_lazy_imports(entry)
                findings += (
                    entry_findings
                    if selection.all_lines
                    else selection.relevant(entry_findings)
                )

    changed_paths = {c.path for c in selection.changes}
    touches_manifest_or_install = selection.all_lines or any(
        p.endswith("component.toml")
        or p.startswith((*install_prefixes, "robots/", "components/"))
        or p in packaging_files
        for p in changed_paths
    )
    if touches_manifest_or_install:
        findings += check_manifests()

    touches_layout = selection.all_lines or any(
        p.startswith(
            (
                "robots/",
                "components/",
                "rpent/robots/",
                "rpent/components/",
                "tests/tooling/",
            )
        )
        or p.endswith("component.toml")
        for p in changed_paths
    )
    if touches_layout:
        findings += check_layout()

    touches_packaging = selection.all_lines or any(
        p.startswith(install_prefixes) or p in packaging_files for p in changed_paths
    )
    if touches_packaging:
        findings += check_packaging()
    if (
        selection.all_lines
        or {GPU_RUNNER, GPU_TARGETS} & changed_paths
        or any(
            path.startswith(GPU_SUITES_PREFIX) or path.endswith("component.toml")
            for path in changed_paths
        )
    ):
        findings += check_e2e_targets()

    return route.report("robots", findings)


if __name__ == "__main__":
    raise SystemExit(main())
