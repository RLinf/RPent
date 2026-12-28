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

"""Unit tests for ``tests.tooling.layout``."""

from pathlib import Path

from tests.tooling import layout


def _write(root: Path, relative: str, text: str = "") -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_real_checkout_passes_layout():
    assert layout.main(["--root", str(layout.REPO_ROOT)]) == 0


def test_same_named_sim_cannot_import_robot_layer(tmp_path):
    _write(tmp_path, "robots/__init__.py")
    _write(tmp_path, "robots/alpha/__init__.py", "__all__ = []\n")
    _write(
        tmp_path,
        "robots/alpha/component.toml",
        'schema = 2\nname = "robot-alpha"\nprobe = "robots.alpha"\n',
    )
    _write(tmp_path, "components/__init__.py")
    _write(tmp_path, "components/sim/__init__.py")
    _write(tmp_path, "components/sim/alpha/__init__.py")
    _write(
        tmp_path,
        "components/sim/alpha/component.toml",
        'schema = 2\nname = "sim-alpha"\nprobe = "components.sim.alpha"\n',
    )
    _write(
        tmp_path,
        "components/sim/alpha/env_server.py",
        "from robots.alpha import robot_spec\n",
    )

    findings = layout.check_imports(tmp_path)
    assert any(
        "sim 'alpha' must not import robot 'alpha'" in f.message for f in findings
    )


def test_check_imports_ignores_venv_and_blocks_core_to_component(tmp_path):
    _write(tmp_path, ".venv-demo/lib/bad.py", "import robots.alpha\n")
    _write(tmp_path, "rpent/bad.py", "import components.models.openpi\n")

    findings = layout.check_imports(tmp_path)
    assert len(findings) == 1
    assert "core must not import components.models" in findings[0].message


def test_spatial_imports_are_isolated_even_inside_functions(tmp_path):
    init = _write(tmp_path, "rpent/spatial/__init__.py", "import numpy\n")
    module = _write(
        tmp_path,
        "rpent/spatial/transforms.py",
        "import math\n"
        "from numpy.linalg import norm\n"
        "from .orientation import to_wxyz\n"
        "def convert():\n"
        "    from scipy.spatial.transform import Rotation\n"
        "    from ..tools import Tool\n",
    )
    findings = layout.check_imports(tmp_path)
    assert {(finding.path, finding.line) for finding in findings} == {
        (init, 1),
        (module, 5),
        (module, 6),
    }


def test_lazy_entries_reject_type_checking_else_and_dynamic_model_import(tmp_path):
    _write(
        tmp_path,
        "robots/alpha/__init__.py",
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    import os\n"
        "else:\n"
        "    import torch\n",
    )
    _write(
        tmp_path,
        "components/models/demo/__init__.py",
        "import importlib\nimportlib.import_module('torch')\n",
    )

    findings = layout.check_lazy_entries(tmp_path)
    assert any("robot __init__.py must stay lazy" in f.message for f in findings)
    assert any("third-party 'torch'" in f.message for f in findings)


def test_check_components_flags_missing_init_manifests_and_invalid_toml(tmp_path):
    _write(
        tmp_path,
        "robots/alpha/component.toml",
        'schema = 2\nname = "robot-alpha"\nprobe = "robots.alpha"\n',
    )
    _write(tmp_path, "robots/orphan/robot_spec.py", "")
    _write(tmp_path, "robots/.hidden/skip.py", "")
    _write(tmp_path, "components/__init__.py", "")
    _write(tmp_path, "components/models/__init__.py", "")
    _write(tmp_path, "components/models/with_code/server.py", "")
    _write(tmp_path, "components/models/assets_only/weights.bin", "")

    findings = layout.check_components(tmp_path)
    messages = [f.message for f in findings]
    assert "package group robots/ needs __init__.py" in messages
    assert any(
        f.path == tmp_path / "robots/orphan/component.toml"
        and "robot directory has no component.toml" in f.message
        for f in findings
    )
    assert any(
        f.path == tmp_path / "components/models/with_code/component.toml"
        and "model directory has no component.toml" in f.message
        for f in findings
    )
    assert not any("assets_only" in str(f.path) for f in findings)
    assert not any(".hidden" in str(f.path) for f in findings)

    _write(tmp_path, "robots/__init__.py", "")
    _write(
        tmp_path,
        "components/infra/broken/component.toml",
        'schema = 99\nname = "infra-broken"\nprobe = "json"\n',
    )
    invalid = layout.check_components(tmp_path)
    assert any("unsupported schema" in f.message for f in invalid)


def test_check_imports_enforces_declared_cross_robot_imports(tmp_path):
    _write(
        tmp_path,
        "robots/a/component.toml",
        'schema = 2\nname = "robot-a"\nprobe = "robots.a"\n',
    )
    _write(
        tmp_path,
        "robots/b/component.toml",
        'schema = 2\nname = "robot-b"\nprobe = "robots.b"\n',
    )
    _write(tmp_path, "robots/b/helper.py", "")
    _write(
        tmp_path,
        "robots/a/tool.py",
        "import importlib\n"
        "import robots.b\n"
        "from ..b import helper\n"
        "importlib.import_module('robots.b.helper')\n",
    )

    findings = layout.check_imports(tmp_path)
    undeclared = [
        f
        for f in findings
        if "robot 'a' must not import robot 'b' without declaring it" in f.message
    ]
    assert len(undeclared) >= 3

    _write(
        tmp_path,
        "robots/a/component.toml",
        'schema = 2\nname = "robot-a"\nprobe = "robots.a"\n'
        'requires = ["robot-b"]\nimports = ["robot-b"]\n',
    )
    assert layout.check_imports(tmp_path) == []


def test_check_imports_enforces_model_tool_and_core_layer_boundaries(tmp_path):
    _write(
        tmp_path,
        "components/models/m1/server.py",
        "import robots.alpha\n"
        "import components.models.m2\n"
        "import components.tools.t1\n"
        "import components.sim.s1\n",
    )
    _write(
        tmp_path,
        "components/tools/t1/cli.py",
        "import robots.alpha\n"
        "import components.sim.s1\n"
        "import components.tools.t2\n"
        "import components.models.m1\n",
    )
    _write(
        tmp_path,
        "rpent/other.py",
        "import components.sim.s1\nimport components.tools.t1\nimport robots.alpha\n",
    )
    _write(
        tmp_path,
        "rpent/cli/flywheel.py",
        "import components.tools.flywheel\n",
    )

    messages = {f.message for f in layout.check_imports(tmp_path)}
    assert {
        "model 'm1' must not import robot 'alpha'",
        "model 'm1' must not import model 'm2'",
        "model 'm1' must not import tool 't1'",
        "tool 't1' must not import robot 'alpha'",
        "tool 't1' must not import sim 's1'",
        "tool 't1' must not import tool 't2'",
        "core must not import components.sim",
        "core must not import components.tools",
        "core must not import concrete robot 'alpha'",
    } == messages


def test_lazy_entries_reject_model_self_import_and_allow_lazy_patterns(tmp_path):
    _write(tmp_path, "components/models/demo/server.py", "")
    _write(
        tmp_path,
        "components/models/demo/__init__.py",
        "from . import server\nfrom components.models.demo.server import serve\n",
    )
    _write(
        tmp_path,
        "components/models/clean/__init__.py",
        '"""Clean model package."""\n'
        "from __future__ import annotations\n"
        "import os\n"
        "import numpy\n"
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    from .server import Server\n"
        "DEFAULT_PORT = 8000\n"
        '__all__ = ["Server"]\n'
        "def __getattr__(name: str):\n"
        "    raise AttributeError(name)\n",
    )
    _write(
        tmp_path,
        "robots/clean/__init__.py",
        '"""Clean robot package."""\n'
        "from __future__ import annotations\n"
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    from .robot_spec import Spec\n"
        '__all__ = ["Spec"]\n'
        "def __getattr__(name: str):\n"
        "    raise AttributeError(name)\n",
    )

    findings = layout.check_lazy_entries(tmp_path)
    assert len(findings) == 2
    assert all(
        "model __init__.py must not eagerly import its own runtime module" in f.message
        for f in findings
    )


def test_check_core_top_level_packages_allows_registered_and_rejects_unregistered(
    tmp_path,
):
    _write(tmp_path, "rpent/cli/__init__.py", "")
    _write(tmp_path, "rpent/code_policy/__init__.py", "")
    _write(tmp_path, "rpent/spatial/__init__.py", "")
    _write(tmp_path, "rpent/utils/__init__.py", "")
    _write(tmp_path, "rpent/__pycache__/junk.pyc", "")
    _write(tmp_path, "rpent/stateless/__pycache__/loop.cpython-311.pyc", "")
    _write(tmp_path, "rpent/.hidden/skip.py", "")
    _write(tmp_path, "rpent/__init__.py", "")

    assert layout.check_core_top_level_packages(tmp_path) == []

    _write(tmp_path, "rpent/proj_v1/__init__.py", "")
    findings = layout.check_core_top_level_packages(tmp_path)
    assert len(findings) == 1
    assert findings[0].path == tmp_path / "rpent/proj_v1"
    assert "unregistered core top-level package rpent/proj_v1/" in findings[0].message
    assert "CORE_TOP_LEVEL_PACKAGES" in findings[0].message
    assert "architecture.rst" in findings[0].message


def test_layout_main_returns_nonzero_on_unregistered_core_package(tmp_path, capsys):
    _write(tmp_path, "rpent/proj_v1/__init__.py", "")

    assert layout.main(["--root", str(tmp_path)]) == 1
    captured = capsys.readouterr()
    assert "unregistered core top-level package rpent/proj_v1/" in captured.out
    assert "1 layout violation(s)" in captured.err


def test_layout_main_returns_nonzero_on_violation(tmp_path, capsys):
    _write(tmp_path, "rpent/bad.py", "import robots.alpha\n")

    assert layout.main(["--root", str(tmp_path)]) == 1
    captured = capsys.readouterr()
    assert "core must not import concrete robot 'alpha'" in captured.out
    assert "1 layout violation(s)" in captured.err


def test_check_imports_forbids_pydantic_ai_in_tools_sim_and_robots(tmp_path):
    _write(tmp_path, "rpent/tools/bad.py", "from pydantic_ai import Tool\n")
    _write(
        tmp_path,
        "components/sim/alpha/env_server.py",
        "import pydantic_ai_harness\n",
    )
    _write(
        tmp_path,
        "robots/alpha/toolkit.py",
        "import pydantic_ai\n",
    )
    _write(
        tmp_path,
        "rpent/planner/ok.py",
        "from pydantic_ai import Agent\n",
    )
    _write(
        tmp_path,
        "rpent/session/planner_capture.py",
        "from pydantic_ai import ModelRetry\n",
    )

    messages = {f.message for f in layout.check_imports(tmp_path)}
    assert messages == {
        "rpent/tools/ must not import pydantic_ai",
        "sim 'alpha' must not import pydantic_ai",
        "robot 'alpha' must not import pydantic_ai",
    }


def test_check_imports_forbids_env_servers_from_importing_tools_prompts_or_planners(
    tmp_path,
):
    _write(
        tmp_path,
        "components/sim/demo/env_server.py",
        "from rpent.components.env.action_spec import box_action_spec\n"
        "from rpent.tools import direct_action\n"
        "import rpent.prompt.workflow\n"
        "import rpent.planner.base\n",
    )
    _write(
        tmp_path,
        "robots/demo/env_server.py",
        "from rpent.components.env.action_spec import box_action_spec\n"
        "from rpent.tools.base import tool\n"
        "import rpent.prompt\n"
        "from rpent.planner import api_loop\n",
    )
    _write(
        tmp_path,
        "robots/demo/rlinf_env.py",
        "from rpent.tools import direct_action\n",
    )
    _write(
        tmp_path,
        "robots/demo/rpent_env.py",
        "import rpent.prompt\n",
    )
    _write(
        tmp_path,
        "robots/demo/toolkit.py",
        "from rpent.tools import Toolkit\nimport rpent.prompt\n",
    )

    messages = {f.message for f in layout.check_imports(tmp_path)}
    assert messages == {
        "sim 'demo' must not import rpent.tools",
        "sim 'demo' must not import rpent.prompt",
        "sim 'demo' must not import rpent.planner",
        "robot 'demo' env_server must not import rpent.tools",
        "robot 'demo' env_server must not import rpent.prompt",
        "robot 'demo' env_server must not import rpent.planner",
        "robot 'demo' rlinf_env must not import rpent.tools",
        "robot 'demo' rpent_env must not import rpent.prompt",
    }


def test_check_imports_enforces_planner_context_boundaries(tmp_path):
    _write(
        tmp_path,
        "rpent/planner/context/bad.py",
        "from rpent.tools import observation\n"
        "from rpent.prompt import stateless_code\n"
        "import rpent.session\n"
        "import rpent.spatial\n"
        "import rpent.cli\n"
        "import rpent.dashboard\n"
        "import rpent.code_policy\n",
    )

    messages = {f.message for f in layout.check_imports(tmp_path)}
    assert messages == {
        "rpent/planner/context/ must not import rpent.tools",
        "rpent/planner/context/ must not import rpent.prompt",
        "rpent/planner/context/ must not import rpent.session",
        "rpent/planner/context/ must not import rpent.spatial",
        "rpent/planner/context/ must not import rpent.cli",
        "rpent/planner/ must not import rpent.cli",
        "rpent/planner/context/ must not import rpent.dashboard",
        "rpent/planner/context/ must not import rpent.code_policy",
    }


def test_check_imports_enforces_planner_cli_boundary(tmp_path):
    _write(
        tmp_path,
        "rpent/planner/other.py",
        "import rpent.cli\n",
    )

    messages = {f.message for f in layout.check_imports(tmp_path)}
    assert messages == {
        "rpent/planner/ must not import rpent.cli",
    }


def test_check_imports_bans_top_level_pydantic_ai_in_context_and_rollout(tmp_path):
    _write(
        tmp_path,
        "rpent/planner/context/adapters.py",
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    from pydantic_ai.messages import ModelMessage\n"
        "def convert():\n"
        "    from pydantic_ai.messages import BinaryContent\n"
        "    return BinaryContent\n",
    )
    _write(
        tmp_path,
        "rpent/planner/context/bad_top.py",
        "import pydantic_ai\n",
    )
    _write(
        tmp_path,
        "rpent/planner/rollout/bad.py",
        "from pydantic_ai import Agent\n",
    )

    messages = {f.message for f in layout.check_imports(tmp_path)}
    assert messages == {
        "rpent/planner/context/bad_top.py must not have top-level import of pydantic_ai",
        "rpent/planner/rollout/bad.py must not have top-level import of pydantic_ai",
    }
