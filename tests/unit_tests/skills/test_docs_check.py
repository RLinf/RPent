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

from __future__ import annotations

import runpy
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
build_docs = runpy.run_path(str(REPO_ROOT / ".agents/skills/docs/build_docs.py"))
docs_check = runpy.run_path(str(REPO_ROOT / ".agents/skills/docs/check.py"))
doc_symbols = runpy.run_path(
    str(REPO_ROOT / ".agents/skills/docs/check_doc_symbols.py")
)
route = runpy.run_path(str(REPO_ROOT / ".agents/skills/route.py"))


def _load_writing():
    pytest.importorskip("docutils")
    return runpy.run_path(str(REPO_ROOT / ".agents/skills/docs/check_writing.py"))


def test_check_doc_symbols_passes_on_repository_development_docs():
    assert doc_symbols["main"]([]) == 0


def test_check_parity_and_toctrees(tmp_path):
    Change = route["Change"]
    en_dir = tmp_path / "docs" / "source-en" / "rst_source" / "simulators"
    zh_dir = tmp_path / "docs" / "source-zh" / "rst_source" / "simulators"
    en_dir.mkdir(parents=True)
    zh_dir.mkdir(parents=True)

    (en_dir / "index.rst").write_text(
        "Simulators\n==========\n\n.. toctree::\n   :hidden:\n\n   libero\n   robocasa\n",
        encoding="utf-8",
    )
    (zh_dir / "index.rst").write_text(
        "仿真环境\n========\n\n.. toctree::\n   :hidden:\n\n   libero\n",
        encoding="utf-8",
    )
    (en_dir / "only_en.rst").write_text("Only EN\n=======\n", encoding="utf-8")

    parity = docs_check["check_parity"](
        [
            Change("A", "docs/source-en/rst_source/simulators/only_en.rst"),
            Change("M", "docs/source-en/rst_source/simulators/index.rst"),
        ],
        tmp_path,
    )
    assert any(f.severity == "major" and "does not exist" in f.message for f in parity)
    assert any(f.severity == "minor" and "changed while" in f.message for f in parity)

    toctrees = docs_check["check_toctrees"](
        ["docs/source-en/rst_source/simulators/index.rst"], tmp_path
    )
    assert len(toctrees) == 1
    assert "only in EN: robocasa" in toctrees[0].message


def test_check_hard_wrap_allows_escaped_newline_and_flags_bare_cjk_wrap(tmp_path):
    pytest.importorskip("docutils")
    escaped = tmp_path / "escaped.rst"
    escaped.write_text(
        "标题\n====\n\n评测模式读取已有记忆，\\\n按环境规定判断任务结果。\n",
        encoding="utf-8",
    )
    assert docs_check["check_hard_wrap"](escaped, "docs/source-zh/escaped.rst") == []

    bare = tmp_path / "bare.rst"
    bare.write_text(
        "标题\n====\n\n评测模式读取已有记忆，\n按环境规定判断任务结果。\n",
        encoding="utf-8",
    )
    findings = docs_check["check_hard_wrap"](bare, "docs/source-zh/bare.rst")
    assert len(findings) == 1
    assert findings[0].rule == "docs/zh-hard-wrap"
    assert findings[0].line == 5


def test_check_writing_catches_internal_code_names_missing_sections_and_style(tmp_path):
    writing = _load_writing()
    sim = tmp_path / "sim.rst"
    sim.write_text(
        "NewSim\n======\n\n"
        "This simply calls ``rpent/cli/main.py`` and ``ProcessDaemon``.\n",
        encoding="utf-8",
    )
    names = frozenset({"ProcessDaemon"})
    findings = writing["check_page"](
        sim, "docs/source-en/rst_source/simulators/newsim.rst", names, True
    )
    rules = {f.rule for f in findings}
    assert "docs/code-name" in rules
    assert "docs/structure" in rules
    assert "docs/en-style" in rules

    zh_guide = tmp_path / "zh.rst"
    zh_guide.write_text(
        "指南\n====\n\n值得注意的是，您需要对模型进行评测，这不是A而是B。\n",
        encoding="utf-8",
    )
    zh_findings = writing["check_page"](
        zh_guide, "docs/source-zh/rst_source/guides/demo.rst", names, False
    )
    assert any(f.rule == "docs/zh-style" for f in zh_findings)


def test_check_page_flags_hardcoded_rpent_rtd_links(tmp_path):
    pytest.importorskip("docutils")
    page = tmp_path / "guide.rst"
    page.write_text(
        "Guide\n=====\n\nSee https://rpent.readthedocs.io/en/latest/rst_source/guides/cli.html.\n",
        encoding="utf-8",
    )
    findings = docs_check["check_page"](
        page, "docs/source-en/rst_source/guides/demo.rst", set()
    )
    assert any(f.rule == "docs/rtd-link" and f.severity == "major" for f in findings)


def test_code_names_excludes_registered_user_facing_tools():
    writing = _load_writing()
    extracted_tools = writing["_tool_names"](REPO_ROOT)
    names = writing["code_names"](REPO_ROOT)
    for tool_name in (
        "view_env_state",
        "view_camera_meta",
        "move_delta",
        "rotate_delta",
        "open_gripper",
        "close_gripper",
        "move_pose",
        "rotate_wrist",
        "sample_world_xyz",
        "query_world_map",
        "world_xyz",
        "vla_grasp",
        "efe_spec",
        "efe_observe",
        "efe_status",
        "efe_recover",
        "execute_action",
        "read_image",
    ):
        assert tool_name not in names
    for tool_name in (
        "pi05_act",
        "vpp2_act",
        "awomo05_act",
        "vla_right_grasp",
        "vla_handoff",
        "vla_left_place",
        "rldx_skill",
        "rldx_arm",
    ):
        assert tool_name in extracted_tools
        assert tool_name not in names
    assert "ProcessDaemon" in names
    assert "try_spawn_server" in names


def test_extract_python_tool_names_action_model_and_loop_bindings(tmp_path):
    writing = _load_writing()
    extract = writing["_extract_python_code_and_tool_names"]
    source = (
        "class Spec:\n"
        "    def __init__(self, *, name, label):\n"
        "        self.name = name\n"
        "        self.label = label\n\n"
        "_MODULE_SPECS: tuple[Spec, ...] = (\n"
        '    Spec(name="spec_alpha", label="a"),\n'
        '    Spec(name="spec_beta", label="b"),\n'
        ")\n\n"
        "def literal_decl():\n"
        '    ActionModelProvider(tool_name="direct_act")\n'
        '    ToolSpec.from_args_schema(name="schema_tool")\n'
        '    tools.ToolSpec.from_args_schema(name="qual_schema_tool")\n'
        '    OtherClass.from_args_schema(name="ignored_other_factory")\n'
        "    ToolSpec.from_args_schema(name=self._tool_name)\n\n"
        "def genexpr_decl():\n"
        "    return tuple(\n"
        "        ActionModelProvider(tool_name=spec.name)\n"
        "        for spec in _MODULE_SPECS\n"
        "    )\n\n"
        "def func_spec_loop():\n"
        "    local_specs = [\n"
        '        Spec(name="local_spec_tool", label="x"),\n'
        "    ]\n"
        "    for item in local_specs:\n"
        "        ActionModelProvider(tool_name=item.name)\n\n"
        "def tuple_unpack_loop():\n"
        "    configs = (\n"
        '        ("tuple_first", 1),\n'
        '        ("tuple_second", 2),\n'
        "    )\n"
        "    for tool_name, _idx in configs:\n"
        "        def _helper(other):\n"
        "            return other\n"
        "        ActionModelProvider(tool_name=tool_name)\n"
        "        def _shadow(tool_name):\n"
        "            ActionModelProvider(tool_name=tool_name)\n\n"
        "def unbound_param(spec, tool_name):\n"
        "    ActionModelProvider(tool_name=spec.name)\n"
        "    ActionModelProvider(tool_name=tool_name)\n\n"
        "def internal_shadow_test():\n"
        "    configs = make_dynamic()\n"
        "    for tool_name, _idx in configs:\n"
        "        ActionModelProvider(tool_name=tool_name)\n"
    )
    defined, tools = extract(source, "synthetic.py")
    assert {
        "direct_act",
        "schema_tool",
        "qual_schema_tool",
        "spec_alpha",
        "spec_beta",
        "local_spec_tool",
        "tuple_first",
        "tuple_second",
    } <= tools
    for non_tool in (
        "ignored_other_factory",
        "_tool_name",
        "name",
        "tool_name",
        "spec",
        "label",
    ):
        assert non_tool not in tools
    assert "internal_shadow_test" in defined

    # Verify code_names() subtracts extracted tool names while keeping helpers.
    comp_file = tmp_path / "components" / "synthetic.py"
    comp_file.parent.mkdir(parents=True)
    comp_file.write_text(
        "def direct_act():\n    pass\ndef private_helper():\n    pass\n" + source,
        encoding="utf-8",
    )
    names = writing["code_names"](tmp_path)
    assert "direct_act" not in names
    assert "private_helper" in names


def test_build_docs_falls_back_to_stderr_when_sphinx_fails_without_warning_prefix(
    tmp_path, monkeypatch
):
    captured_cmd: list[str] = []

    def fake_run(cmd, *a, **kw):
        captured_cmd.extend(cmd)
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=2,
            stdout="",
            stderr="Extension error (sphinx_sitemap): boom\n",
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    records = build_docs["build"](Path(sys.executable), tmp_path, tmp_path / "out")
    assert len(records) == 1
    assert "sphinx-build exited 2" in records[0]
    assert "Extension error (sphinx_sitemap): boom" in records[0]
    for flag in ("-E", "-N", "-W", "--keep-going"):
        assert flag in captured_cmd


def test_check_writing_allows_robot_config_and_eval_data_paths(tmp_path):
    writing = _load_writing()
    guide = tmp_path / "franka.rst"
    guide.write_text(
        "Franka\n======\n\n"
        "Edit ``robots/franka/config/example.yaml``, ``robots/yam/config/example.yml``, "
        "and ``robots/robocasa/eval/target50.json``.\n\n"
        "Do not open ``robots/franka/env_server.py``.\n",
        encoding="utf-8",
    )
    findings = writing["check_page"](
        guide,
        "docs/source-en/rst_source/real_world_robots/franka.rst",
        frozenset(),
        False,
    )
    code_hits = [f for f in findings if f.rule == "docs/code-name"]
    assert len(code_hits) == 1
    assert "robots/franka/env_server.py" in code_hits[0].message


def test_check_writing_allows_paths_in_page_command_block_directories(tmp_path):
    writing = _load_writing()
    guide = tmp_path / "dual_franka.rst"
    guide.write_text(
        "Dual Franka\n===========\n\n"
        ".. code-block:: bash\n\n"
        "   cmake -S robots/dual_franka/calibration -B robots/dual_franka/calibration/build\n"
        "   python robots/dual_franka/calibration/collect.py --output robots/dual_franka/calibration/sessions/base-to-right\n\n"
        "The build produces ``robots/dual_franka/calibration/build/read_franka_state``.\n"
        "Set ``--output`` to ``robots/dual_franka/calibration/sessions/d455-to-right``.\n"
        "Do not cite ``robots/dual_franka/calibration/internal_helper.py``.\n",
        encoding="utf-8",
    )
    findings = writing["check_page"](
        guide,
        "docs/source-en/rst_source/real_world_robots/dual_franka.rst",
        frozenset(),
        False,
    )
    code_hits = [f for f in findings if f.rule == "docs/code-name"]
    assert len(code_hits) == 1
    assert "robots/dual_franka/calibration/internal_helper.py" in code_hits[0].message


def test_docs_check_skips_docutils_and_repo_scans_for_non_rst_changes(
    tmp_path, monkeypatch
):
    Change = route["Change"]
    Selection = route["Selection"]
    # Use a non-existent base ref so any eager git merge-base lookup fails like
    # detached GitHub Actions checkouts without a local `main` branch.
    selection = Selection("nonexistent-ci-base", (Change("M", "README.md"),), False)

    def fail(*args, **kwargs):
        raise AssertionError("must not run when no .rst page changed")

    monkeypatch.setitem(
        docs_check["main"].__globals__["route"].__dict__,
        "select",
        lambda area, args: selection,
    )
    monkeypatch.setitem(docs_check["main"].__globals__, "_ensure_docutils", fail)
    monkeypatch.setitem(
        docs_check["main"].__globals__["check_doc_symbols"].__dict__,
        "vocabulary",
        fail,
    )
    assert docs_check["main"]([]) == 0


def test_docs_check_help_does_not_provision_docs_venv(monkeypatch):
    def fail_venv(*args, **kwargs):
        raise AssertionError("ensure_venv must not run on --help")

    monkeypatch.setitem(docs_check["main"].__globals__, "ensure_venv", fail_venv)
    with pytest.raises(SystemExit) as exc:
        docs_check["main"](["--help"])
    assert exc.value.code == 0


def test_check_writing_scans_toolkits_json_keys_sphinx_roles_and_allows_cli_entries(
    tmp_path,
):
    writing = _load_writing()
    assert writing["page_type"]("docs/source-en/rst_source/toolkits/mcp.rst") == "guide"

    # Synthetic tree verifies components/ Python definitions and *.json keys.
    (tmp_path / "components" / "tools" / "demo_tool").mkdir(parents=True)
    (tmp_path / "components" / "tools" / "demo_tool" / "internal_helper.py").write_text(
        "class InternalGeometryHelper:\n    pass\n\ndef json_config_key():\n    pass\n",
        encoding="utf-8",
    )
    (tmp_path / "robots" / "demo").mkdir(parents=True)
    (tmp_path / "robots" / "demo" / "spec.json").write_text(
        '{"nested": {"json_config_key": 16}}\n',
        encoding="utf-8",
    )
    names = writing["code_names"](tmp_path)
    assert "InternalGeometryHelper" in names
    assert "json_config_key" not in names

    repo_names = writing["code_names"](REPO_ROOT)
    assert "RPentEfeAgent" not in repo_names
    assert "history_length" not in repo_names

    page = tmp_path / "mcp.rst"
    page.write_text(
        "MCP Tools\n=========\n\n"
        "See ``components/tools/demo_tool/back_project.py``, ``InternalGeometryHelper``, "
        ":class:`rpent.tools.toolkit.Toolkit`, "
        ":meth:`~robots.libero.toolkit.get_toolkit`, "
        ":mod:`Label <components.tools.rgbd>`, "
        "and ``RPentEfeAgent`` with ``history_length``.\n",
        encoding="utf-8",
    )
    findings = writing["check_page"](
        page, "docs/source-en/rst_source/toolkits/mcp.rst", names, False
    )
    hits = [f.message for f in findings if f.rule == "docs/code-name"]
    assert any("components/tools/demo_tool/back_project.py" in m for m in hits)
    assert any("InternalGeometryHelper" in m for m in hits)
    assert any("rpent.tools.toolkit.Toolkit" in m for m in hits)
    assert any("robots.libero.toolkit.get_toolkit" in m for m in hits)
    assert any("components.tools.rgbd" in m for m in hits)
    assert not any("RPentEfeAgent" in m or "history_length" in m for m in hits)


def test_check_doc_symbols_uses_cwd_git_toplevel(tmp_path, monkeypatch):
    subprocess.run(
        ["git", "init", "-b", "main"], cwd=tmp_path, check=True, capture_output=True
    )
    (tmp_path / "rpent").mkdir()
    (tmp_path / "rpent" / "demo.py").write_text(
        "class WorktreeOnlySymbol:\n    pass\n", encoding="utf-8"
    )
    dev_dir = tmp_path / "docs" / "source-en" / "rst_source" / "development"
    dev_dir.mkdir(parents=True)
    (dev_dir / "demo.rst").write_text(
        "Demo\n====\n\nUse ``WorktreeOnlySymbol``.\n", encoding="utf-8"
    )

    monkeypatch.chdir(tmp_path)
    assert doc_symbols["main"]([]) == 0

    (dev_dir / "demo.rst").write_text(
        "Demo\n====\n\nUse ``MissingWorktreeSymbol``.\n", encoding="utf-8"
    )
    assert doc_symbols["main"]([]) == 1


def test_docs_check_expands_directories_and_checks_tabs_headings_and_image_urls(
    tmp_path,
):
    pytest.importorskip("docutils")
    en_dir = tmp_path / "docs" / "source-en" / "rst_source" / "guides"
    zh_dir = tmp_path / "docs" / "source-zh" / "rst_source" / "guides"
    en_dir.mkdir(parents=True)
    zh_dir.mkdir(parents=True)

    (en_dir / "demo.rst").write_text(
        "Demo\n====\n\n"
        ".. image:: https://github.com/RLinf/misc/raw/main/pic/logo.png\n\n"
        "Section One\n-----------\n\n"
        ".. tab-set::\n\n"
        "   .. tab-item:: A\n\n"
        "      Hi\n\n"
        "   .. tab-item:: B\n\n"
        "      Bye\n",
        encoding="utf-8",
    )
    (zh_dir / "demo.rst").write_text(
        "示例\n====\n\n.. tab-set::\n\n   .. tab-item:: A\n\n      你好\n",
        encoding="utf-8",
    )

    expanded = docs_check["_expand_file_args"](["docs/source-en"], tmp_path)
    assert expanded == ["docs/source-en/rst_source/guides/demo.rst"]

    tabs = docs_check["check_tabs"](expanded, tmp_path)
    assert len(tabs) == 1
    assert tabs[0].rule == "docs/tab-parity"

    headings = docs_check["check_heading_parity"](expanded, tmp_path)
    assert len(headings) == 1
    assert headings[0].rule == "docs/heading-consistency"

    sel = route["Selection"]("main", (route["Change"]("A", expanded[0]),), True)
    urls = docs_check["check_image_urls"](
        sel.changes, sel, check_http=False, root=tmp_path
    )
    assert len(urls) == 1
    assert urls[0].rule == "docs/image-url"


def test_check_writing_catches_todo_nested_tabset_legacy_install_path_and_jargon(
    tmp_path,
):
    writing = _load_writing()
    (tmp_path / "rpent").mkdir()
    (tmp_path / "rpent" / "real.py").write_text("x = 1\n", encoding="utf-8")

    page = tmp_path / "demo.rst"
    page.write_text(
        "Demo\n====\n\n"
        ".. contents::\n\n"
        "TODO: finish this section and run a smoke test.\n\n"
        "See ``rpent/real.py`` and ``rpent/ghost.py``.\n\n"
        ".. code-block:: bash\n\n"
        '   uv pip install -e ".[libero]"\n\n'
        ".. tab-set::\n\n"
        "   .. tab-item:: Outer\n\n"
        "      .. tab-set::\n\n"
        "         .. tab-item:: Inner\n\n"
        "            Nested.\n",
        encoding="utf-8",
    )
    findings = writing["check_page"](
        page,
        "docs/source-en/rst_source/guides/demo.rst",
        frozenset(),
        False,
        root=tmp_path,
    )
    rules = {f.rule for f in findings}
    assert "docs/heading-consistency" in rules
    assert "docs/no-todo" in rules
    assert "docs/jargon" in rules
    assert "docs/legacy-install" in rules
    assert "docs/nested-tabset" in rules
    assert "docs/path-exists" in rules
    path_hits = [f.message for f in findings if f.rule == "docs/path-exists"]
    assert len(path_hits) == 1
    assert "rpent/ghost.py" in path_hits[0]


def test_docs_checks_ignore_code_blocks_and_multiline_rst_comments(tmp_path):
    writing = _load_writing()
    en_dir = tmp_path / "docs" / "source-en" / "rst_source" / "development"
    zh_dir = tmp_path / "docs" / "source-zh" / "rst_source" / "development"
    en_dir.mkdir(parents=True)
    zh_dir.mkdir(parents=True)

    en_page = en_dir / "example.rst"
    en_page.write_text(
        "Example\n"
        "=======\n\n"
        "..\n"
        "   TODO: comment continuation must be ignored\n"
        "   .. contents::\n"
        "   .. tab-set::\n"
        "   .. image:: https://github.com/RLinf/misc/raw/main/pic/commented.png\n\n"
        "Section\n"
        "-------\n\n"
        ".. code-block:: python\n\n"
        "   # TODO: placeholder inside code example\n"
        "   '''\n"
        "   Header\n"
        "   ======\n"
        "   '''\n\n"
        ".. code-block:: rst\n\n"
        "   .. contents::\n"
        "   .. image:: https://github.com/RLinf/misc/raw/main/pic/example.png\n"
        "   .. tab-set::\n\n"
        "      .. tab-item:: Outer\n\n"
        "         .. tab-set::\n",
        encoding="utf-8",
    )
    zh_page = zh_dir / "example.rst"
    zh_page.write_text("示例\n====\n\n章节\n----\n", encoding="utf-8")

    rel = "docs/source-en/rst_source/development/example.rst"
    # Heading parity, tab parity, and RST image URL checks all skip comments & code blocks.
    assert docs_check["check_heading_parity"]([rel], tmp_path) == []
    assert docs_check["check_tabs"]([rel], tmp_path) == []
    sel = route["Selection"]("main", (route["Change"]("A", rel),), True)
    assert (
        docs_check["check_image_urls"](
            sel.changes, sel, check_http=False, root=tmp_path
        )
        == []
    )

    findings = writing["check_page"](
        en_page,
        rel,
        frozenset(),
        False,
        root=tmp_path,
    )
    rules = {f.rule for f in findings}
    assert "docs/no-todo" not in rules
    assert "docs/heading-consistency" not in rules
    assert "docs/nested-tabset" not in rules


def test_expand_file_args_templates_empty_dir_and_non_root_cwd(tmp_path, monkeypatch):
    tpl_dir = tmp_path / "docs" / "source-en" / "_templates"
    tpl_dir.mkdir(parents=True)
    (tpl_dir / "layout.html").write_text("<html></html>\n", encoding="utf-8")
    (tpl_dir / "other.html").write_text("<html></html>\n", encoding="utf-8")

    expanded = docs_check["_expand_file_args"](["docs/source-en/_templates"], tmp_path)
    assert expanded == ["docs/source-en/_templates/layout.html"]

    # Non-root CWD resolves relative directory arguments to absolute paths.
    monkeypatch.chdir(REPO_ROOT / "docs")
    cwd_expanded = docs_check["_expand_file_args"](["source-en/_templates"])
    assert any(
        p.endswith("docs/source-en/_templates/layout.html") for p in cwd_expanded
    )
    assert all(Path(p).is_absolute() for p in cwd_expanded)

    # Explicit directory with zero matching files must NOT fall back to git diff.
    empty_dir = tmp_path / "empty_docs"
    empty_dir.mkdir()

    def fail_select(*args, **kwargs):
        raise AssertionError("route.select must not fall back to git diff on empty dir")

    monkeypatch.setitem(
        docs_check["main"].__globals__["route"].__dict__, "select", fail_select
    )
    assert docs_check["main"](["--no-build", str(empty_dir)]) == 0


def test_check_image_urls_http_errors_offline_and_private_host_blocking(
    tmp_path, monkeypatch, capsys
):
    validate = docs_check["_validate_public_http_url"]
    assert validate("http://127.0.0.1/img.png")[0] is not None
    assert validate("http://169.254.169.254/latest/meta-data/")[0] is not None
    assert validate("http://localhost/img.png")[0] is not None
    assert validate("file:///etc/passwd")[0] is not None
    assert "invalid port" in (validate("https://example.com:badport/img.png")[0] or "")

    # Definitive DNS NXDOMAIN (EAI_NONAME) is a hard error, not a transient skip.
    def fake_nxdomain(*args, **kwargs):
        raise docs_check["socket"].gaierror(
            docs_check["socket"].EAI_NONAME, "Name or service not known"
        )

    monkeypatch.setattr(docs_check["socket"], "getaddrinfo", fake_nxdomain)
    hard_err, transient_err = validate("https://no-such-domain.invalid/img.png")
    assert hard_err is not None and "DNS lookup failed" in hard_err
    assert transient_err is None

    single_dead = tmp_path / "README.zh-CN.md"
    single_dead.write_text(
        "![dead](https://no-such-domain.invalid/img.png)\n", encoding="utf-8"
    )
    dead_sel = route["Selection"](
        "main", (route["Change"]("A", "README.zh-CN.md"),), True
    )
    dead_findings = docs_check["check_image_urls"](
        dead_sel.changes, dead_sel, check_http=True, root=tmp_path
    )
    assert len(dead_findings) == 1
    assert dead_findings[0].rule == "docs/image-url"
    assert "DNS lookup failed" in dead_findings[0].message

    handler = docs_check["_PublicRedirectHandler"]()
    req = docs_check["urllib"].request.Request("https://example.com/a.png")
    with pytest.raises(docs_check["_BlockedURL"]):
        handler.redirect_request(
            req, None, 302, "Found", {}, "http://127.0.0.1/secret.png"
        )

    readme = tmp_path / "README.md"
    readme.write_text(
        "![bad](https://bad-host.invalid/a.png)\n"
        "![ok](https://good-host.example/b.png)\n",
        encoding="utf-8",
    )
    sel = route["Selection"]("main", (route["Change"]("A", "README.md"),), True)

    # Mixed results: first URL unreachable, second returns 200 -> report first URL.
    def fake_probe_mixed(url: str):
        if "bad-host" in url:
            return None, None, "name resolution failed"
        return 200, None, None

    monkeypatch.setitem(
        docs_check["check_image_urls"].__globals__, "_probe_url", fake_probe_mixed
    )
    mixed_findings = docs_check["check_image_urls"](
        sel.changes, sel, check_http=True, root=tmp_path
    )
    assert len(mixed_findings) == 1
    assert mixed_findings[0].rule == "docs/image-url"
    assert "bad-host.invalid" in mixed_findings[0].message

    # All URLs fail with transient network error -> offline skip with 0 findings.
    monkeypatch.setitem(
        docs_check["check_image_urls"].__globals__,
        "_probe_url",
        lambda url: (None, None, "network unreachable"),
    )
    offline_findings = docs_check["check_image_urls"](
        sel.changes, sel, check_http=True, root=tmp_path
    )
    assert offline_findings == []
    assert "skipped:" in capsys.readouterr().out


def test_real_world_robot_templates_use_robot_config_and_pass_code_name(tmp_path):
    writing = _load_writing()
    for tpl_name in ("real_world_robot.rst", "real_world_robot.zh.rst"):
        tpl = REPO_ROOT / ".agents/skills/docs/templates" / tpl_name
        text = tpl.read_text(encoding="utf-8")
        assert "--robot-config" in text
        assert "--config " not in text

    guide = tmp_path / "franka_like.rst"
    guide.write_text(
        "Demo Robot\n"
        "==========\n\n"
        "Edit YAML files under ``robots/demo/config/``.\n\n"
        ".. code-block:: bash\n\n"
        "   rpent --robot demo --robot-config robots/demo/config/example.yaml --planner api\n",
        encoding="utf-8",
    )
    rel = "docs/source-en/rst_source/real_world_robots/demo.rst"
    findings = writing["check_page"](guide, rel, frozenset(), False)
    assert [f for f in findings if f.rule == "docs/code-name"] == []

    # Non-vacuous check: an internal non-config robot dir on the same page IS flagged.
    guide.write_text(
        guide.read_text(encoding="utf-8")
        + "\nDo not reference ``robots/demo/internal/`` directly.\n",
        encoding="utf-8",
    )
    flagged = [
        f
        for f in writing["check_page"](guide, rel, frozenset(), False)
        if f.rule == "docs/code-name"
    ]
    assert len(flagged) == 1
    assert "robots/demo/internal/" in flagged[0].message


def test_check_writing_jargon_avoids_false_positives_and_catches_plurals(tmp_path):
    writing = _load_writing()
    clean_zh = tmp_path / "clean_zh.rst"
    clean_zh.write_text(
        "指南\n====\n\n"
        "该参数采用默认值。\n\n"
        "使用高斯函数采样动作序列。\n\n"
        "多数采用离线评测流程。\n\n"
        "开启遥操作控制回路。\n",
        encoding="utf-8",
    )
    clean_findings = writing["check_page"](
        clean_zh, "docs/source-zh/rst_source/guides/clean.rst", frozenset(), False
    )
    assert [f for f in clean_findings if f.rule == "docs/jargon"] == []

    jargon_page = tmp_path / "jargon.rst"
    jargon_page.write_text(
        "Guide\n=====\n\n"
        "离线数采脚本。\n\n"
        "运行遥操脚本。\n\n"
        "Run smoke tests before merge.\n\n"
        "Run smoke checks locally.\n",
        encoding="utf-8",
    )
    jargon_findings = [
        f
        for f in writing["check_page"](
            jargon_page,
            "docs/source-en/rst_source/guides/jargon.rst",
            frozenset(),
            False,
        )
        if f.rule == "docs/jargon"
    ]
    assert len(jargon_findings) == 4


def test_code_names_ignores_property_accessors_but_keeps_internal_functions(tmp_path):
    writing = _load_writing()
    mod = tmp_path / "components" / "demo.py"
    mod.parent.mkdir(parents=True)
    mod.write_text(
        "from functools import cached_property\n\n"
        "class DemoObs:\n"
        "    @property\n"
        "    def surface_points(self):\n"
        "        return []\n\n"
        "    @cached_property\n"
        "    def cached_bounds(self):\n"
        "        return ()\n\n"
        "    def internal_helper(self):\n"
        "        return None\n",
        encoding="utf-8",
    )
    names = writing["code_names"](tmp_path)
    assert "surface_points" not in names
    assert "cached_bounds" not in names
    assert "DemoObs" in names
    assert "internal_helper" in names


def test_default_docs_venv_reuses_main_worktree_and_lists_extra_candidates(
    tmp_path, monkeypatch
):
    main_repo = tmp_path / "main_repo"
    shared_venv = main_repo / ".docs-venv"
    (shared_venv / "bin").mkdir(parents=True)
    (shared_venv / "bin" / "python").write_text("", encoding="utf-8")
    worktree = tmp_path / "linked_wt"
    worktree.mkdir()
    # A directory without bin/python is not a usable venv and must be ignored.
    (worktree / ".docs-venv").mkdir()

    monkeypatch.delenv("DOCS_VENV", raising=False)
    monkeypatch.setattr(
        build_docs["subprocess"],
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args[0], 0, stdout=f"{main_repo / '.git'}\n", stderr=""
        ),
    )
    assert build_docs["default_docs_venv"](worktree) == shared_venv
    assert docs_check["_default_docs_venv"](worktree) == shared_venv
    candidates = build_docs["docs_venv_candidates"](worktree)
    assert candidates[0] == shared_venv
    assert worktree / ".venv-dev" in candidates
    assert main_repo / ".venv" in candidates


def test_errors_only_filters_minors(tmp_path, monkeypatch, capsys):
    pytest.importorskip("docutils")
    # --errors-only suppresses minor style warnings while keeping exit 0 on clean pages.
    minor_doc = tmp_path / "docs" / "source-en" / "rst_source" / "guides" / "demo.rst"
    minor_doc.parent.mkdir(parents=True)
    minor_doc.write_text(
        "Guide\n=====\n\nThis simply works.\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(docs_check["route"], "REPO_ROOT", tmp_path)
    monkeypatch.setattr(
        docs_check["route"],
        "select",
        lambda area, args: docs_check["route"].Selection(
            "main",
            (
                docs_check["route"].Change(
                    "A", "docs/source-en/rst_source/guides/demo.rst"
                ),
            ),
            True,
        ),
    )
    monkeypatch.setitem(
        docs_check["main"].__globals__, "check_parity", lambda changes: []
    )
    monkeypatch.setitem(
        docs_check["main"].__globals__, "check_toctrees", lambda pages: []
    )
    rc = docs_check["main"](
        ["--no-build", "--all-lines", "--errors-only", str(minor_doc)]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "docs/en-style" not in out
    assert "docs: no findings" in out


def test_docs_check_offline_missing_docutils_skips_without_creating_venv(
    tmp_path, monkeypatch, capsys
):
    doc = tmp_path / "docs" / "source-en" / "rst_source" / "guides" / "demo.rst"
    doc.parent.mkdir(parents=True)
    doc.write_text("Guide\n=====\n\nHello.\n", encoding="utf-8")

    def fail_ensure_venv(*args, **kwargs):
        raise AssertionError("ensure_venv must not run without --provision-venv")

    monkeypatch.delenv("DOCS_VENV", raising=False)
    monkeypatch.setattr(docs_check["route"], "REPO_ROOT", tmp_path)
    monkeypatch.setattr(
        docs_check["route"],
        "select",
        lambda area, args: docs_check["route"].Selection(
            "main",
            (
                docs_check["route"].Change(
                    "A", "docs/source-en/rst_source/guides/demo.rst"
                ),
            ),
            True,
        ),
    )
    monkeypatch.setitem(docs_check["main"].__globals__, "ensure_venv", fail_ensure_venv)
    monkeypatch.setitem(
        docs_check["main"].__globals__, "find_docs_python", lambda *a, **kw: None
    )
    monkeypatch.setitem(
        docs_check["main"].__globals__, "check_parity", lambda changes: []
    )
    monkeypatch.setitem(
        docs_check["main"].__globals__, "check_toctrees", lambda pages: []
    )
    import builtins

    real_import = builtins.__import__

    def block_docutils(name, *args, **kwargs):
        if name == "docutils" or name.startswith("docutils."):
            raise ModuleNotFoundError("No module named 'docutils'", name="docutils")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block_docutils)

    rc = docs_check["main"](["--no-build", str(doc)])
    assert rc == 0
    assert not (tmp_path / ".docs-venv").exists()
    out = capsys.readouterr().out
    assert "skipped:" in out
    assert "docutils" in out

    rc_required = docs_check["main"](["--no-build", "--require-tools", str(doc)])
    assert rc_required == 1
    out_required = capsys.readouterr().out
    assert "critical docs/requirements.txt docs/tools:" in out_required


def test_check_build_require_tools_reports_missing_sphinx(monkeypatch):
    monkeypatch.delenv("DOCS_VENV", raising=False)
    monkeypatch.setitem(
        docs_check["check_build"].__globals__,
        "find_docs_python",
        lambda *args, **kwargs: None,
    )
    findings = docs_check["check_build"](require=True)
    assert [(f.severity, f.rule) for f in findings] == [("critical", "docs/tools")]
    assert "Sphinx" in findings[0].message


def test_check_doc_symbols_scope_keeps_public_symbols_and_skips_function_locals(
    tmp_path,
):
    source = (
        "__all__ = ['PublicExport']\n"
        "import imported_mod\n"
        "MODULE_CONST = 1\n"
        "class Demo:\n"
        "    CLASS_ATTR = 2\n"
        "    def __init__(self, arg_name):\n"
        "        self.instance_attr = arg_name\n"
        "        local_only = 3\n"
        "        plain_attr = 4\n"
        "        payload = {'dict_key': 1}\n"
        "        payload.get('dict_get_key')\n"
        "        t: Literal['literal_value']\n"
        "        self.other_attr, local_tuple = (1, 2)\n"
        "        if arg_name:\n"
        "            nested_local = 5\n"
        "if True:\n"
        "    module_if_const = 6\n"
    )
    known = doc_symbols["_python_symbols"](tmp_path / "demo.py", source)
    kept = {
        "PublicExport",
        "imported_mod",
        "MODULE_CONST",
        "module_if_const",
        "Demo",
        "CLASS_ATTR",
        "__init__",
        "arg_name",
        "instance_attr",
        "other_attr",
        "dict_key",
        "dict_get_key",
        "literal_value",
    }
    dropped = {
        "local_only",
        "plain_attr",
        "payload",
        "local_tuple",
        "nested_local",
    }
    assert kept <= known
    assert not (dropped & known)


def test_docs_check_ci_mode_expands_docs_and_root_guides(tmp_path, monkeypatch, capsys):
    en_dir = tmp_path / "docs" / "source-en" / "rst_source" / "guides"
    zh_dir = tmp_path / "docs" / "source-zh" / "rst_source" / "guides"
    en_dir.mkdir(parents=True)
    zh_dir.mkdir(parents=True)
    (en_dir / "a.rst").write_text("Guide\n=====\n\nText.\n", encoding="utf-8")
    (zh_dir / "a.rst").write_text("指南\n====\n\n文本。\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("# RPent\n", encoding="utf-8")
    (tmp_path / "README.zh-CN.md").write_text("# RPent\n", encoding="utf-8")

    captured_files: list[str] = []

    def fake_select(area, args):
        captured_files.extend(args.files)
        return docs_check["route"].Selection("main", (), True)

    monkeypatch.setattr(docs_check["route"], "REPO_ROOT", tmp_path)
    monkeypatch.setattr(docs_check["route"], "select", fake_select)
    monkeypatch.setitem(
        docs_check["main"].__globals__,
        "_expand_file_args",
        lambda files: docs_check["_expand_file_args"](files, tmp_path),
    )

    rc = docs_check["main"](["--ci"])
    assert rc == 0
    assert "docs/source-en/rst_source/guides/a.rst" in captured_files
    assert "docs/source-zh/rst_source/guides/a.rst" in captured_files
    assert "README.md" in captured_files
    assert "README.zh-CN.md" in captured_files
    assert "docs: no findings" in capsys.readouterr().out


def test_check_doc_symbols_catches_symbol_only_in_comments_or_tests(
    tmp_path, monkeypatch
):
    subprocess.run(
        ["git", "init", "-b", "main"], cwd=tmp_path, check=True, capture_output=True
    )
    (tmp_path / "rpent").mkdir()
    (tmp_path / "rpent" / "real.py").write_text(
        "# Historical note: DeletedCommentOnlySymbol was removed.\n"
        '"""Docstring mentioning DeletedDocstringSymbol."""\n'
        "class RealDefinedSymbol:\n    pass\n",
        encoding="utf-8",
    )
    (tmp_path / "tests" / "unit_tests").mkdir(parents=True)
    (tmp_path / "tests" / "unit_tests" / "test_old.py").write_text(
        "class TestOnlySymbol:\n    pass\n",
        encoding="utf-8",
    )
    dev_dir = tmp_path / "docs" / "source-en" / "rst_source" / "development"
    dev_dir.mkdir(parents=True)
    page = dev_dir / "demo.rst"
    page.write_text(
        "Demo\n====\n\n"
        "Use ``RealDefinedSymbol``.\n"
        "Old ``DeletedCommentOnlySymbol``, ``DeletedDocstringSymbol``, and ``TestOnlySymbol``.\n",
        encoding="utf-8",
    )

    monkeypatch.chdir(tmp_path)
    vocab = doc_symbols["vocabulary"](tmp_path)
    assert "RealDefinedSymbol" in vocab
    assert "DeletedCommentOnlySymbol" not in vocab
    assert "DeletedDocstringSymbol" not in vocab
    assert "TestOnlySymbol" not in vocab
    assert doc_symbols["main"]([]) == 1


def test_illustrative_path_does_not_exempt_demo_substring_and_legacy_extra_install(
    tmp_path,
):
    writing = _load_writing()
    (tmp_path / "rpent").mkdir()
    page = tmp_path / "guide.rst"
    page.write_text(
        "Guide\n=====\n\n"
        "Broken ``rpent/demobot_missing.py`` and ``rpent/real_demo_helper.py``.\n"
        "Illustrative ``rpent/demo.py`` and ``rpent/demo_example.py``.\n",
        encoding="utf-8",
    )
    findings = writing["check_page"](
        page,
        "docs/source-en/rst_source/guides/guide.rst",
        frozenset(),
        False,
        root=tmp_path,
    )
    path_hits = [f.message for f in findings if f.rule == "docs/path-exists"]
    assert any("rpent/demobot_missing.py" in m for m in path_hits)
    assert any("rpent/real_demo_helper.py" in m for m in path_hits)
    assert not any("rpent/demo.py" in m for m in path_hits)
    assert not any("rpent/demo_example.py" in m for m in path_hits)

    find_legacy = writing["find_legacy_extra_install"]
    assert find_legacy('uv pip install -e ".[libero]"') == "libero"
    assert find_legacy('pip install -e ".[planner]"') is None
    assert (
        find_legacy(
            'pip install -e ".[libero]"',
            "docs/source-en/rst_source/get_started/installation.rst",
        )
        is None
    )
