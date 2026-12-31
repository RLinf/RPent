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

"""Authoritative repo-wide static checks for exports, lazy imports, packaging, E2E suites, and scripts."""

from __future__ import annotations

import argparse
import ast
import importlib.util
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
    try:
        import tomli as tomllib  # type: ignore[no-redef]
    except ModuleNotFoundError:
        tomllib = None  # type: ignore[assignment]

try:
    from tests.tooling.ci_paths import INSTALL_GLOBAL_FILES
except ModuleNotFoundError:
    _tooling_dir = str(Path(__file__).resolve().parent)
    if _tooling_dir not in sys.path:
        sys.path.insert(0, _tooling_dir)
    from ci_paths import INSTALL_GLOBAL_FILES

REPO_ROOT = Path(__file__).resolve().parents[2]
PYPROJECT = "pyproject.toml"
SETUP_PY = "setup.py"
MANIFEST_IN = "MANIFEST.in"
GPU_RUNNER = "tests/e2e_tests/run_gpu_suite.sh"
GPU_TARGETS = "tests/tooling/ci_targets.py"
GPU_SUITES_PREFIX = "tests/e2e_tests/suites/"

REQUIRED_EXPORTS: tuple[str, ...] = ("get_robot_spec", "open_session")

# Heavyweight optional dependencies that must be imported lazily inside
# functions/branches rather than at top level in robot entry modules.
OPTIONAL_ROOTS: frozenset[str] = frozenset(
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

_SEVERITY_RANK = {"critical": 0, "major": 1, "minor": 2}
_GIT_URL = re.compile(r"git\+https?://[^\s;]+")
_GIT_PIN = re.compile(r"@[^\s;]+$")
_GPU_INDEX_PLACEHOLDER = re.compile(r"\{gpu([0-9]+)\}")
_SUITE_PLACEHOLDER = re.compile(r"/path/to(?:/|$)|\b(?:TODO|TBD|FIXME)\b")


@dataclass(frozen=True)
class StaticFinding:
    """A single finding produced by a repository static check."""

    severity: str
    path: str
    line: int | None
    rule: str
    message: str

    def __str__(self) -> str:
        loc = f"{self.path}:{self.line}" if self.line is not None else self.path
        return f"{self.severity} {loc} {self.rule}: {self.message}"


def _is_type_checking_guard(test: ast.expr) -> bool:
    if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
        return True
    return isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"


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
    """Names directly defined, imported, or declared in ``__all__`` (with ``__getattr__``)."""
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


def check_exports(robot_dir: str, root: Path) -> list[StaticFinding]:
    """Check that ``robots/<name>/__init__.py`` exposes ``get_robot_spec`` and ``open_session``."""
    robot_path = root / robot_dir
    init_rel = f"{robot_dir}/__init__.py"
    init_path = root / init_rel
    if not init_path.is_file():
        # Manifest-only robot components (e.g. robots/libero_plus) declare
        # dependencies without owning a Python package.
        if (robot_path / "component.toml").is_file() and not any(
            robot_path.glob("*.py")
        ):
            return []
        return [
            StaticFinding(
                "major",
                robot_dir,
                None,
                "robots/exports",
                "robot package is missing __init__.py exposing get_robot_spec and open_session",
            )
        ]
    try:
        tree = ast.parse(init_path.read_text(encoding="utf-8"), filename=init_rel)
    except SyntaxError as exc:
        return [
            StaticFinding("critical", init_rel, exc.lineno, "robots/exports", str(exc))
        ]
    exported = _exported_names(tree)
    missing = [name for name in REQUIRED_EXPORTS if name not in exported]
    if not missing:
        return []
    return [
        StaticFinding(
            "major",
            init_rel,
            None,
            "robots/exports",
            f"robot package __init__.py does not expose {', '.join(missing)}; "
            "rpent.robots.base requires both factories",
        )
    ]


def check_lazy_imports(rel: str, root: Path) -> list[StaticFinding]:
    """Flag top-level imports of optional simulator/VLA/hardware packages in entry modules."""
    path = root / rel
    if not path.is_file():
        return []
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
    except SyntaxError:
        return []
    findings: list[StaticFinding] = []
    for lineno, pkg in _top_level_imports(tree):
        if pkg in OPTIONAL_ROOTS:
            findings.append(
                StaticFinding(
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
    """Return all declared component names under ``base``, or ``None`` when no manifests exist."""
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


def check_packaging(root: Path) -> list[StaticFinding]:
    """Validate ``pyproject.toml``, ``setup.py``, and ``MANIFEST.in`` packaging metadata."""
    if tomllib is None:
        print("skipped: pyproject.toml check needs tomllib (Python 3.11+) or tomli")
        return []
    pyproject_path = root / PYPROJECT
    if not pyproject_path.is_file():
        return []
    try:
        data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return [
            StaticFinding("critical", PYPROJECT, None, "robots/packaging", str(exc))
        ]
    findings: list[StaticFinding] = []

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
            match = _GIT_URL.search(dep)
            if match and not _GIT_PIN.search(match.group(0)):
                findings.append(
                    StaticFinding(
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
            match = _GIT_URL.search(dep)
            if match and not _GIT_PIN.search(match.group(0)):
                findings.append(
                    StaticFinding(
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
                    StaticFinding(
                        "major",
                        PYPROJECT,
                        None,
                        "robots/packaging",
                        f"[tool.uv] conflicts references unknown extra {extra_name!r}",
                    )
                )

    pkg_data = data.get("tool", {}).get("setuptools", {}).get("package-data", {})
    if isinstance(pkg_data, dict) and any(
        (root / d).is_dir() for d in ("rpent", "robots", "components")
    ):
        for pkg_name in pkg_data:
            if pkg_name == "*":
                continue
            pkg_dir = root.joinpath(*pkg_name.split("."))
            if not pkg_dir.is_dir():
                findings.append(
                    StaticFinding(
                        "major",
                        PYPROJECT,
                        None,
                        "robots/packaging",
                        f"[tool.setuptools.package-data] references missing package directory {pkg_name!r}",
                    )
                )

    setup_path = root / SETUP_PY
    find_section = (
        data.get("tool", {}).get("setuptools", {}).get("packages", {}).get("find")
    )
    if find_section is not None or not setup_path.is_file():
        includes = set((find_section or {}).get("include", []))
        for required in ("rpent*", "robots", "robots.*"):
            if required not in includes:
                findings.append(
                    StaticFinding(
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
                    StaticFinding(
                        "major",
                        SETUP_PY,
                        None,
                        "robots/packaging",
                        f"setup.py is missing expected package discovery token {token}",
                    )
                )

    manifest_in = root / MANIFEST_IN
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
                    StaticFinding(
                        "major",
                        MANIFEST_IN,
                        None,
                        "robots/packaging",
                        f"MANIFEST.in is missing {required_line!r}",
                    )
                )
    return findings


def check_shell_syntax(
    rel: str, root: Path, *, rule: str = "robots/e2e-syntax"
) -> list[StaticFinding]:
    """Verify a shell script parses cleanly under ``bash -n``."""
    result = subprocess.run(
        ["bash", "-n", rel], cwd=root, capture_output=True, text=True
    )
    if result.returncode == 0:
        return []
    return [StaticFinding("critical", rel, None, rule, result.stderr.strip())]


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


def check_e2e_targets(root: Path) -> list[StaticFinding]:
    """Validate declarative E2E suite TOMLs under ``tests/e2e_tests/suites/``."""
    if tomllib is None:
        print("skipped: e2e suite check needs tomllib (Python 3.11+) or tomli")
        return []
    suites_dir = root / "tests/e2e_tests/suites"
    if not suites_dir.is_dir():
        return []

    findings: list[StaticFinding] = []
    toml_files = sorted(suites_dir.glob("*.toml"))
    if not toml_files:
        findings.append(
            StaticFinding(
                "major",
                "tests/e2e_tests/suites",
                None,
                "robots/e2e-targets",
                "no declarative E2E suite *.toml files found",
            )
        )
        return findings

    known_components = _discover_component_names(root)

    for path in toml_files:
        rel = path.relative_to(root).as_posix()
        try:
            data = tomllib.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            findings.append(
                StaticFinding("critical", rel, None, "robots/e2e-targets", str(exc))
            )
            continue
        component = data.get("component")
        if not component:
            findings.append(
                StaticFinding(
                    "major",
                    rel,
                    None,
                    "robots/e2e-targets",
                    "suite TOML is missing required 'component' field",
                )
            )
        elif known_components is not None and component not in known_components:
            findings.append(
                StaticFinding(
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
                StaticFinding(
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
            if _SUITE_PLACEHOLDER.search(text):
                findings.append(
                    StaticFinding(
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
                    StaticFinding(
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
                    StaticFinding(
                        "major",
                        rel,
                        None,
                        "robots/e2e-targets",
                        f"cases[{idx}] is missing a non-empty 'name'",
                    )
                )
            elif cname in seen_names:
                findings.append(
                    StaticFinding(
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
                    StaticFinding(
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
                            StaticFinding(
                                "major",
                                rel,
                                None,
                                "robots/e2e-targets",
                                f"case {cname or idx!r} model entry must be a string, got {model!r}",
                            )
                        )
                    elif known_components is not None and model not in known_components:
                        findings.append(
                            StaticFinding(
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
                    StaticFinding(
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
                    for match in _GPU_INDEX_PLACEHOLDER.finditer(text):
                        gpu_idx = int(match.group(1))
                        if gpu_idx >= gpus:
                            findings.append(
                                StaticFinding(
                                    "major",
                                    rel,
                                    None,
                                    "robots/e2e-targets",
                                    f"case {cname or idx!r} uses {{gpu{gpu_idx}}} but declares gpus={gpus}",
                                )
                            )
            for text in case_only_strings:
                if _SUITE_PLACEHOLDER.search(text):
                    findings.append(
                        StaticFinding(
                            "major",
                            rel,
                            None,
                            "robots/e2e-targets",
                            f"case {cname or idx!r} contains placeholder value {text!r}",
                        )
                    )
    return findings


def _load_root_ci_paths(root: Path) -> ModuleType | None:
    """Load ``root/tests/tooling/ci_paths.py`` when the checked tree ships one."""
    path = root / "tests" / "tooling" / "ci_paths.py"
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location(
        f"_rpent_static_ci_paths_{abs(hash(path.resolve()))}", path
    )
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def collect_static_shell_scripts(root: Path) -> list[str]:
    """Collect bootstrap, E2E, and tooling shell scripts relative to ``root``."""
    ci_paths = _load_root_ci_paths(root)
    install_files = (
        frozenset(ci_paths.INSTALL_GLOBAL_FILES)
        if ci_paths is not None
        else frozenset(INSTALL_GLOBAL_FILES)
    )
    scripts: set[str] = {
        rel for rel in install_files if rel.endswith(".sh") and (root / rel).is_file()
    }
    for rel_dir in ("tests/e2e_tests", "tests/tooling"):
        target_dir = root / rel_dir
        if target_dir.is_dir():
            for sh in sorted(target_dir.rglob("*.sh")):
                scripts.add(sh.relative_to(root).as_posix())
    return sorted(scripts)


def run_all(root: Path) -> list[StaticFinding]:
    """Run all repo-wide static checks against ``root``."""
    findings: list[StaticFinding] = []

    robots_root = root / "robots"
    if robots_root.is_dir():
        for child in sorted(robots_root.iterdir()):
            if child.is_dir() and not child.name.startswith(("_", ".")):
                robot_dir = f"robots/{child.name}"
                findings.extend(check_exports(robot_dir, root))
                for entry in (f"{robot_dir}/__init__.py", f"{robot_dir}/robot_spec.py"):
                    if (root / entry).is_file():
                        findings.extend(check_lazy_imports(entry, root))

    findings.extend(check_packaging(root))
    findings.extend(check_e2e_targets(root))
    for rel in collect_static_shell_scripts(root):
        findings.extend(check_shell_syntax(rel, root))
    return findings


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for ``python -m tests.tooling.static_checks``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--root",
        type=Path,
        default=REPO_ROOT,
        help="Repository root to check (default: checkout holding this module)",
    )
    args = parser.parse_args(argv)
    findings = sorted(
        run_all(args.root.resolve()),
        key=lambda f: (
            _SEVERITY_RANK.get(f.severity, 99),
            f.path,
            f.line or 0,
            f.rule,
            f.message,
        ),
    )
    for finding in findings:
        print(finding)
    blocking = [f for f in findings if f.severity in {"critical", "major"}]
    if blocking:
        return 1
    print("static checks ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
