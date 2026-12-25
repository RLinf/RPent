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

Usage::

    python3 .agents/skills/robots/check.py            # files changed against main
    python3 .agents/skills/robots/check.py FILE ...
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
    try:
        import tomli as tomllib  # type: ignore[no-redef]
    except ModuleNotFoundError:
        tomllib = None  # type: ignore[assignment]

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import route  # noqa: E402

PYPROJECT = "pyproject.toml"
SETUP_PY = "setup.py"
MANIFEST_IN = "MANIFEST.in"
GPU_RUNNER = "tests/e2e_tests/run_gpu_suite.sh"
GPU_TARGETS = "tests/tooling/ci_targets.py"
GPU_SUITES_PREFIX = "tests/e2e_tests/suites/"

REQUIRED_EXPORTS = ("get_robot_spec", "get_toolkit")


def _install_scope(root: Path | None = None) -> tuple[tuple[str, ...], frozenset[str]]:
    """Return ``(global_install_prefixes, global_install_files)`` from ``ci_targets.py``."""
    ci_paths = route.load_ci_target_paths(root)
    return ci_paths["install_prefixes"], frozenset(ci_paths["install_files"])


# Heavyweight optional dependencies that must be imported lazily inside
# functions/branches rather than at top level in robot entry modules.
OPTIONAL_ROOTS = frozenset(
    {
        "curobo",
        "cv2",
        "dm_control",
        "franky",
        "franky_control",
        "gym",
        "gymnasium",
        "isaacsim",
        "lerobot",
        "libero",
        "liberopro",
        "mani_skill",
        "metaworld",
        "mujoco",
        "omni",
        "open3d",
        "openpi",
        "pydantic_ai",
        "pydantic_ai_harness",
        "pyrealsense2",
        "rlinf",
        "robocasa",
        "robosuite",
        "rospy",
        "sam3",
        "sapien",
        "scipy",
        "torch",
        "torchvision",
        "transformers",
    }
)

GIT_URL = re.compile(r"git\+https?://[^\s;]+")
GIT_PIN = re.compile(r"@[^\s;]+$")
GPU_INDEX_PLACEHOLDER = re.compile(r"\{gpu([0-9]+)\}")
SUITE_PLACEHOLDER = re.compile(r"/path/to(?:/|$)|\b(?:TODO|TBD|FIXME)\b")


def _is_type_checking_guard(test: ast.expr) -> bool:
    if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
        return True
    if isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING":
        return True
    return False


def _top_level_imports(tree: ast.Module) -> list[tuple[int, str]]:
    """Return ``(lineno, top_level_package)`` for eager module-level imports."""
    found: list[tuple[int, str]] = []

    def visit(stmts: list[ast.stmt]) -> None:
        for stmt in stmts:
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    found.append((stmt.lineno, alias.name.split(".")[0]))
            elif isinstance(stmt, ast.ImportFrom):
                if stmt.level == 0 and stmt.module:
                    found.append((stmt.lineno, stmt.module.split(".")[0]))
            elif isinstance(stmt, ast.If):
                if not _is_type_checking_guard(stmt.test):
                    visit(stmt.body)
                visit(stmt.orelse)
            elif isinstance(stmt, ast.Try):
                visit(stmt.body)
                for handler in stmt.handlers:
                    visit(handler.body)
                visit(stmt.orelse)
                visit(stmt.finalbody)

    visit(tree.body)
    return found


def _exported_names(tree: ast.Module) -> set[str]:
    """Names directly defined, imported, or declared in __all__ (with __getattr__)."""
    names: set[str] = set()
    has_getattr = False
    all_names: set[str] = set()
    const_sequences: dict[str, set[str]] = {}

    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(stmt.name)
            if stmt.name == "__getattr__":
                has_getattr = True
        elif isinstance(stmt, ast.ImportFrom):
            for alias in stmt.names:
                names.add(alias.asname or alias.name)
        elif isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if not isinstance(target, ast.Name):
                    continue
                if isinstance(stmt.value, (ast.List, ast.Tuple)):
                    vals = {
                        elt.value
                        for elt in stmt.value.elts
                        if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                    }
                    const_sequences[target.id] = vals
                    if target.id == "__all__":
                        all_names.update(vals)
                elif (
                    target.id == "__all__"
                    and isinstance(stmt.value, ast.Call)
                    and isinstance(stmt.value.func, ast.Name)
                    and stmt.value.func.id == "list"
                    and len(stmt.value.args) == 1
                    and isinstance(stmt.value.args[0], ast.Name)
                ):
                    all_names.update(const_sequences.get(stmt.value.args[0].id, set()))

    if has_getattr:
        names.update(all_names)
    return names


def check_exports(robot_dir: str, root: Path | None = None) -> list[route.Finding]:
    """Check that robots/<name>/__init__.py exposes get_robot_spec and get_toolkit."""
    base = root or route.REPO_ROOT
    robot_path = base / robot_dir
    init_rel = f"{robot_dir}/__init__.py"
    init_path = base / init_rel
    if not init_path.is_file():
        # Manifest-only robot components (e.g. robots/libero_plus) declare
        # dependencies without owning a Python package.
        if (robot_path / "component.toml").is_file() and not any(
            robot_path.glob("*.py")
        ):
            return []
        return [
            route.Finding(
                "major",
                robot_dir,
                None,
                "robots/exports",
                "robot package is missing __init__.py exposing get_robot_spec and get_toolkit",
            )
        ]
    try:
        tree = ast.parse(init_path.read_text(encoding="utf-8"), filename=init_rel)
    except SyntaxError as exc:
        return [
            route.Finding("critical", init_rel, exc.lineno, "robots/exports", str(exc))
        ]
    exported = _exported_names(tree)
    missing = [name for name in REQUIRED_EXPORTS if name not in exported]
    if not missing:
        return []
    return [
        route.Finding(
            "major",
            init_rel,
            None,
            "robots/exports",
            f"robot package __init__.py does not expose {', '.join(missing)}; "
            "rpent.robots.base requires both factories",
        )
    ]


def check_lazy_imports(rel: str, root: Path | None = None) -> list[route.Finding]:
    """Flag top-level imports of optional simulator/VLA/hardware packages in entry modules."""
    base = root or route.REPO_ROOT
    path = base / rel
    if not path.is_file():
        return []
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
    except SyntaxError:
        return []
    findings: list[route.Finding] = []
    for lineno, pkg in _top_level_imports(tree):
        if pkg in OPTIONAL_ROOTS:
            findings.append(
                route.Finding(
                    "major",
                    rel,
                    lineno,
                    "robots/lazy-import",
                    f"top-level import of optional dependency {pkg!r}; import it "
                    "inside the function or branch that uses it so robot discovery "
                    "and CLI help work without this component installed",
                )
            )
    return findings


def _discover_component_names(base: Path) -> set[str] | None:
    """Return all declared component names under ``base``, or None when no manifests exist."""
    if tomllib is None:
        return None
    names: set[str] = set()
    found_any = False
    for pattern in ("robots/*/component.toml", "components/*/*/component.toml"):
        for path in sorted(base.glob(pattern)):
            found_any = True
            try:
                data = tomllib.loads(path.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                continue
            name = data.get("name")
            if isinstance(name, str) and name:
                names.add(name)
    return names if found_any else None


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
    """Validate pyproject.toml, setup.py, and MANIFEST.in packaging metadata."""
    if tomllib is None:
        print("skipped: pyproject.toml check needs tomllib (Python 3.11+) or tomli")
        return []
    base = root or route.REPO_ROOT
    pyproject_path = base / PYPROJECT
    if not pyproject_path.is_file():
        return []
    try:
        data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return [
            route.Finding("critical", PYPROJECT, None, "robots/packaging", str(exc))
        ]
    findings: list[route.Finding] = []

    project_section = data.get("project", {})
    core_deps = (
        project_section.get("dependencies", [])
        if isinstance(project_section, dict)
        else []
    )
    if isinstance(core_deps, list):
        for dep in core_deps:
            if not isinstance(dep, str):
                continue
            match = GIT_URL.search(dep)
            if match and not GIT_PIN.search(match.group(0)):
                findings.append(
                    route.Finding(
                        "major",
                        PYPROJECT,
                        None,
                        "robots/packaging",
                        f"[project].dependencies has unpinned git dependency {dep!r}; "
                        "pin to @<commit|tag|branch>",
                    )
                )

    extras = (
        project_section.get("optional-dependencies", {})
        if isinstance(project_section, dict)
        else {}
    )
    if not isinstance(extras, dict):
        extras = {}
    for extra_name, deps in extras.items():
        if not isinstance(deps, list):
            continue
        for dep in deps:
            if not isinstance(dep, str):
                continue
            match = GIT_URL.search(dep)
            if match and not GIT_PIN.search(match.group(0)):
                findings.append(
                    route.Finding(
                        "major",
                        PYPROJECT,
                        None,
                        "robots/packaging",
                        f"extra {extra_name!r} has unpinned git dependency {dep!r}; "
                        "pin to @<commit|tag|branch>",
                    )
                )

    conflicts = data.get("tool", {}).get("uv", {}).get("conflicts", [])
    for group in conflicts:
        for item in group:
            extra_name = item.get("extra") if isinstance(item, dict) else None
            if extra_name and extra_name not in extras:
                findings.append(
                    route.Finding(
                        "major",
                        PYPROJECT,
                        None,
                        "robots/packaging",
                        f"[tool.uv] conflicts references unknown extra {extra_name!r}",
                    )
                )

    pkg_data = data.get("tool", {}).get("setuptools", {}).get("package-data", {})
    if isinstance(pkg_data, dict) and any(
        (base / d).is_dir() for d in ("rpent", "robots", "components")
    ):
        for pkg_name in pkg_data:
            if pkg_name == "*":
                continue
            pkg_dir = base.joinpath(*pkg_name.split("."))
            if not pkg_dir.is_dir():
                findings.append(
                    route.Finding(
                        "major",
                        PYPROJECT,
                        None,
                        "robots/packaging",
                        f"[tool.setuptools.package-data] references missing package directory {pkg_name!r}",
                    )
                )

    setup_path = base / SETUP_PY
    find_section = (
        data.get("tool", {}).get("setuptools", {}).get("packages", {}).get("find")
    )
    if find_section is not None or not setup_path.is_file():
        includes = set((find_section or {}).get("include", []))
        for required in ("rpent*", "robots", "robots.*"):
            if required not in includes:
                findings.append(
                    route.Finding(
                        "major",
                        PYPROJECT,
                        None,
                        "robots/packaging",
                        f"[tool.setuptools.packages.find] include is missing {required!r}",
                    )
                )
    else:
        setup_text = setup_path.read_text(encoding="utf-8")
        for token in ('"rpent"', '"robots"', '"components"', "RPENT_WHEEL_SCOPE"):
            if token not in setup_text:
                findings.append(
                    route.Finding(
                        "major",
                        SETUP_PY,
                        None,
                        "robots/packaging",
                        f"setup.py is missing expected package discovery token {token}",
                    )
                )

    manifest_in = base / MANIFEST_IN
    if manifest_in.is_file():
        manifest_text = manifest_in.read_text(encoding="utf-8")
        for required_line in (
            "rpent-install.sh",
            "requirements/install.sh",
            "recursive-include cli",
            "recursive-include rpent",
            "recursive-include robots",
            "recursive-include components",
        ):
            if required_line not in manifest_text:
                findings.append(
                    route.Finding(
                        "major",
                        MANIFEST_IN,
                        None,
                        "robots/packaging",
                        f"MANIFEST.in is missing {required_line!r}",
                    )
                )
    return findings


def check_e2e_syntax(rel: str, root: Path | None = None) -> list[route.Finding]:
    """Verify changed shell scripts parse cleanly under bash -n."""
    base = root or route.REPO_ROOT
    result = subprocess.run(
        ["bash", "-n", rel], cwd=base, capture_output=True, text=True
    )
    if result.returncode == 0:
        return []
    return [
        route.Finding("critical", rel, None, "robots/e2e-syntax", result.stderr.strip())
    ]


def _iter_strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        out: list[str] = []
        for item in value.values():
            out.extend(_iter_strings(item))
        return out
    if isinstance(value, list):
        out = []
        for item in value:
            out.extend(_iter_strings(item))
        return out
    return []


def check_e2e_targets(root: Path | None = None) -> list[route.Finding]:
    """Validate declarative E2E suite TOMLs under tests/e2e_tests/suites/."""
    if tomllib is None:
        return []
    base = root or route.REPO_ROOT
    suites_dir = base / "tests/e2e_tests/suites"
    if not suites_dir.is_dir():
        return []

    findings: list[route.Finding] = []
    toml_files = sorted(suites_dir.glob("*.toml"))
    if not toml_files:
        findings.append(
            route.Finding(
                "major",
                "tests/e2e_tests/suites",
                None,
                "robots/e2e-targets",
                "no declarative E2E suite *.toml files found",
            )
        )
        return findings

    known_components = _discover_component_names(base)

    for path in toml_files:
        rel = path.relative_to(base).as_posix()
        try:
            data = tomllib.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            findings.append(
                route.Finding("critical", rel, None, "robots/e2e-targets", str(exc))
            )
            continue
        component = data.get("component")
        if not component:
            findings.append(
                route.Finding(
                    "major",
                    rel,
                    None,
                    "robots/e2e-targets",
                    "suite TOML is missing required 'component' field",
                )
            )
        elif known_components is not None and component not in known_components:
            findings.append(
                route.Finding(
                    "major",
                    rel,
                    None,
                    "robots/e2e-targets",
                    f"suite component {component!r} matches no component.toml manifest",
                )
            )

        cases = data.get("cases")
        if not isinstance(cases, list) or not cases:
            findings.append(
                route.Finding(
                    "major",
                    rel,
                    None,
                    "robots/e2e-targets",
                    "suite TOML must define a non-empty list of [[cases]] entries",
                )
            )
            continue

        suite_strings = (
            _iter_strings(data.get("base_args"))
            + _iter_strings(data.get("env"))
            + _iter_strings(data.get("setup"))
            + _iter_strings(data.get("require_paths"))
        )
        for text in suite_strings:
            if SUITE_PLACEHOLDER.search(text):
                findings.append(
                    route.Finding(
                        "major",
                        rel,
                        None,
                        "robots/e2e-targets",
                        f"suite contains placeholder value {text!r}",
                    )
                )

        seen_names: set[str] = set()
        for idx, case in enumerate(cases, 1):
            if not isinstance(case, dict):
                findings.append(
                    route.Finding(
                        "major",
                        rel,
                        None,
                        "robots/e2e-targets",
                        f"cases[{idx}] must be a table",
                    )
                )
                continue
            cname = case.get("name")
            if not isinstance(cname, str) or not cname.strip():
                findings.append(
                    route.Finding(
                        "major",
                        rel,
                        None,
                        "robots/e2e-targets",
                        f"cases[{idx}] is missing a non-empty 'name'",
                    )
                )
            elif cname in seen_names:
                findings.append(
                    route.Finding(
                        "major",
                        rel,
                        None,
                        "robots/e2e-targets",
                        f"duplicate case name {cname!r}",
                    )
                )
            else:
                seen_names.add(cname)

            raw_models = case.get("models")
            if raw_models is not None and not isinstance(raw_models, list):
                findings.append(
                    route.Finding(
                        "major",
                        rel,
                        None,
                        "robots/e2e-targets",
                        f"case {cname or idx!r} 'models' must be a list of component names",
                    )
                )
            else:
                for model in raw_models or ():
                    if not isinstance(model, str):
                        findings.append(
                            route.Finding(
                                "major",
                                rel,
                                None,
                                "robots/e2e-targets",
                                f"case {cname or idx!r} model entry must be a string, got {model!r}",
                            )
                        )
                    elif known_components is not None and model not in known_components:
                        findings.append(
                            route.Finding(
                                "major",
                                rel,
                                None,
                                "robots/e2e-targets",
                                f"case {cname or idx!r} references unknown model component {model!r}",
                            )
                        )

            raw_gpus = case.get("gpus", 1)
            if (
                not isinstance(raw_gpus, int)
                or isinstance(raw_gpus, bool)
                or raw_gpus < 1
            ):
                findings.append(
                    route.Finding(
                        "major",
                        rel,
                        None,
                        "robots/e2e-targets",
                        f"case {cname or idx!r} 'gpus' must be a positive integer, got {raw_gpus!r}",
                    )
                )
                gpus: int | None = None
            else:
                gpus = raw_gpus

            case_only_strings = (
                _iter_strings(case.get("args"))
                + _iter_strings(case.get("env"))
                + _iter_strings(case.get("sidecar"))
                + _iter_strings(case.get("require_paths"))
            )
            if gpus is not None:
                for text in suite_strings + case_only_strings:
                    for m in GPU_INDEX_PLACEHOLDER.finditer(text):
                        gpu_idx = int(m.group(1))
                        if gpu_idx >= gpus:
                            findings.append(
                                route.Finding(
                                    "major",
                                    rel,
                                    None,
                                    "robots/e2e-targets",
                                    f"case {cname or idx!r} uses {{gpu{gpu_idx}}} but declares gpus={gpus}",
                                )
                            )
            for text in case_only_strings:
                if SUITE_PLACEHOLDER.search(text):
                    findings.append(
                        route.Finding(
                            "major",
                            rel,
                            None,
                            "robots/e2e-targets",
                            f"case {cname or idx!r} contains placeholder value {text!r}",
                        )
                    )
    return findings


def run_ci_static(root: Path | None = None) -> list[route.Finding]:
    """Run zero-false-positive repo-wide static checks for CI (no git diff required).

    Covers checks not already executed by ``tests/tooling/run.sh layout`` or
    ``rpent-install.sh check --all``: robot exports, lazy robot entry imports,
    packaging metadata, declarative E2E suite TOMLs, and shell script syntax.
    """
    base = root or route.REPO_ROOT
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

    _, install_files = _install_scope(base)
    shell_scripts: set[str] = {
        rel for rel in install_files if rel.endswith(".sh") and (base / rel).is_file()
    }
    for rel_dir in ("tests/e2e_tests", "tests/tooling"):
        target_dir = base / rel_dir
        if target_dir.is_dir():
            for sh in sorted(target_dir.rglob("*.sh")):
                shell_scripts.add(sh.relative_to(base).as_posix())
    for rel in sorted(shell_scripts):
        findings += check_e2e_syntax(rel, base)

    return findings


def main(argv: list[str] | None = None) -> int:
    parser = route.check_parser(__doc__.splitlines()[0])
    parser.add_argument(
        "--ci-static",
        action="store_true",
        help="Run repo-wide static checks for CI (exports, lazy imports, packaging, e2e suites, shell syntax)",
    )
    args = parser.parse_args(argv)
    if args.ci_static:
        return route.report("robots", run_ci_static())

    selection = route.select("robots", args)
    findings: list[route.Finding] = []
    install_prefixes, install_files = _install_scope()
    packaging_files = {PYPROJECT, SETUP_PY, MANIFEST_IN} | {
        p for p in install_files if not p.startswith((".github/", "tests/"))
    }
    bootstrap_scripts = {p for p in install_files if p.endswith(".sh")}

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
