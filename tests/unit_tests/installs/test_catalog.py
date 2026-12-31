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

"""Contracts over the checked-in component manifests and repository layout."""

import pytest

from rpent.install.installer import probe_modules
from rpent.install.manifest import KINDS
from rpent.install.resolve import (
    SUPPORTED_PYTHONS,
    read_core_dependencies,
    read_planner_dependencies,
    resolve,
)


def test_every_component_manifest_lives_where_its_name_declares_it(catalog):
    for name, component in sorted(catalog.components.items()):
        assert component.name == name
        assert name.startswith(f"{component.kind}-")
        assert component.manifest == component.path / "component.toml"


def test_every_kind_has_at_least_one_component(catalog):
    assert {c.kind for c in catalog.components.values()} == set(KINDS)


def test_every_component_resolves_with_its_requires_closure(catalog):
    core = read_core_dependencies(catalog.root)
    planner = read_planner_dependencies(catalog.root)
    for name in sorted(catalog.components):
        resolution = resolve(
            [name], catalog, core_dependencies=core, planner_dependencies=planner
        )
        assert resolution.ok, f"component {name!r}: {'; '.join(resolution.errors)}"
        assert name in resolution.components


def test_documented_multi_component_and_variant_installs_resolve(catalog):
    core = read_core_dependencies(catalog.root)
    planner = read_planner_dependencies(catalog.root)

    # Standalone OpenPI server requires infra-rlinf alongside model-openpi.
    openpi = resolve(
        ["model-openpi", "infra-rlinf"],
        catalog,
        core_dependencies=core,
        planner_dependencies=planner,
    )
    assert openpi.ok, openpi.errors

    # LIBERO-plus provides a single-environment robot component.
    libero_plus = resolve(
        ["robot-libero_plus"],
        catalog,
        core_dependencies=core,
        planner_dependencies=planner,
    )
    assert libero_plus.ok, libero_plus.errors
    assert "sim-libero_plus" in libero_plus.components
    assert "sim-libero" not in libero_plus.components

    # sim-robodojo pins an upstream RLinf commit and declares its own overrides.
    sim_robodojo = catalog.components["sim-robodojo"]
    assert "infra-rlinf" in sim_robodojo.env_conflicts
    assert any(
        dep.startswith("rlinf @ git+https://github.com/RLinf/RLinf.git@")
        for dep in sim_robodojo.dependencies
    )
    assert sim_robodojo.overrides


def test_mapping_lingbot_includes_the_base_tools_with_one_opencv(catalog):
    base = resolve(["tool-mapping"], catalog)
    full = resolve(["tool-mapping_lingbot"], catalog)
    assert base.ok, base.errors
    assert full.ok, full.errors
    assert set(base.components) == {"tool-mapping"}
    assert set(full.components) == {"tool-mapping", "tool-mapping_lingbot"}
    assert "scipy" in base.dependencies()
    assert not any(dep.startswith("mdm") for dep in base.dependencies())
    assert any(dep.startswith("mdm @ ") for dep in full.dependencies())
    for resolution in (base, full):
        opencv = [dep for dep in resolution.dependencies() if dep.startswith("opencv-")]
        assert opencv == ["opencv-python>=4.10,<5"]


@pytest.mark.parametrize(
    "targets",
    [
        ["model-molmo", "sim-robotwin"],
        ["model-molmo", "model-lingbot"],
        ["sim-robocasa", "sim-libero"],
        ["sim-robocasa", "sim-libero_plus"],
        ["robot-robocasa", "robot-libero"],
        ["robot-robocasa", "robot-libero_plus"],
    ],
)
def test_incompatible_simulator_and_model_pairs_conflict(catalog, targets):
    core = read_core_dependencies(catalog.root)
    planner = read_planner_dependencies(catalog.root)
    resolution = resolve(
        targets, catalog, core_dependencies=core, planner_dependencies=planner
    )
    assert not resolution.ok
    assert any("env_conflicts" in err for err in resolution.errors)


@pytest.mark.parametrize("kind", ["robot", "sim", "model", "tool"])
def test_every_probe_names_modules_the_install_can_import(catalog, kind):
    for component in catalog.components.values():
        if component.kind != kind:
            continue
        modules = probe_modules(component.probe, component.kind, source=component.path)
        if component.probe.split(".")[0] not in {"robots", "components"}:
            assert modules == (component.probe,)
            continue
        for module in modules:
            path = catalog.root / module.replace(".", "/")
            assert path.is_dir() or path.with_suffix(".py").is_file(), (
                f"{component.name}: probe {component.probe!r} imports missing {module!r}"
            )
            assert path.is_relative_to(component.path)


def test_core_and_planner_dependencies_are_disjoint(catalog):
    core = read_core_dependencies(catalog.root)
    planner = read_planner_dependencies(catalog.root)
    assert core and planner
    assert not set(core) & set(planner)


def test_supported_pythons_mirrors_requires_python(catalog):
    from packaging.specifiers import SpecifierSet

    try:
        import tomllib
    except ImportError:
        import tomli as tomllib

    with (catalog.root / "pyproject.toml").open("rb") as file:
        spec = SpecifierSet(tomllib.load(file)["project"]["requires-python"])
    minors = {f"3.{m}" for m in range(8, 14) if spec.contains(f"3.{m}")}
    assert set(SUPPORTED_PYTHONS) == minors


def test_empty_model_manifests_declare_external_runtime(catalog):
    for component in catalog.components.values():
        if component.kind == "model" and not component.dependencies:
            assert component.external_runtime is True, (
                f"{component.name} has empty dependencies without external_runtime = true"
            )
