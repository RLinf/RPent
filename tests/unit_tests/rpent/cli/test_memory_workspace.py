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

"""CLI and Dashboard bind prompts, tools and merges to the selected workspace."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from rpent.cli import dashboard
from rpent.cli import main as cli
from rpent.dashboard.server import DashboardServer
from rpent.dashboard.state import ClaimedTask
from rpent.memory import MemoryManager
from rpent.planner.base import PlannerResult
from rpent.robots import PromptBundle, RobotSpec, RunConfig


@pytest.mark.parametrize("entrypoint", ["cli", "dashboard"])
@pytest.mark.parametrize("mode", ["auto", "in-place", "copy"])
def test_workspace_routes_merge_to_active_root_and_keeps_source_argument(
    tmp_path, monkeypatch, entrypoint, mode
):
    source = tmp_path / "source"
    source.mkdir()
    (source / "MEMORY.md").write_text("original seed")
    (source / "global").mkdir()
    (source / "global" / "note.md").write_text("existing hand-written strategy")
    run = tmp_path / "run"
    active = run / "memory" if mode == "copy" else source
    configs = []

    def add_args(parser, use_dashboard):
        parser.add_argument("--auto-merge-memory", action="store_true")
        parser.add_argument("--explore-sessions", type=int, default=2)

    def parse_config(args):
        config = RunConfig(
            recipe_tag="cell",
            output_dir=run,
            prompt_vars={"memory_dir": args.memory_dir},
            task_desc={},
        )
        configs.append(config)
        return config

    def init_runtime(args, *unused):
        assert args.memory_dir == str(source)
        assert Path(configs[-1].prompt_vars["memory_dir"]) == active
        return [], {}

    spec = RobotSpec(
        name="testrobot",
        prompts=PromptBundle(
            system=lambda variables: str(variables["memory_dir"]),
            user=lambda variables: "task",
        ),
        add_cli_args=add_args,
        parse_config=parse_config,
        init_runtime=init_runtime,
        supports_exploration=True,
        resolve_dashboard=lambda args: {
            "task": {
                "command": "/task",
                "usage": "/task",
                "fields": (),
                "display": "task",
                "output_slug": "task",
            },
            "runtime_components": (),
            "primitives": (),
        },
    )

    class Toolkit:
        def __init__(self, config):
            self.memory = MemoryManager(config.prompt_vars["memory_dir"])

        def solved(self):
            return False

        def close(self):
            pass

        def cancel_active_and_wait(self):
            pass

    def solve(**kwargs):
        assert kwargs["system_prompt"].splitlines() == [str(active)]
        inbox = kwargs["toolkit"].memory.root / "_internal" / "inbox" / "cell"
        inbox.mkdir(parents=True, exist_ok=True)
        (inbox / "new_note.md").write_text(
            "---\nscope: global\nkind: strategy\ntitle: Note\napplies_when: testing\n"
            "confidence: single-shot\nevidence:\n  cells: [cell]\n  attempts: 1\n"
            "---\nA new candidate.\n"
        )
        return PlannerResult(stop_reason="completed")

    monkeypatch.setattr(cli, "enumerate_robots", lambda: ("testrobot",))
    monkeypatch.setattr(cli, "get_robot_spec", lambda name: spec)
    roots = []

    def build(*args, memory_dir, **kwargs):
        roots.append(Path(memory_dir))
        return SimpleNamespace(solve=solve)

    for module in (cli, dashboard):
        monkeypatch.setattr(module, "build_planner", build)
        monkeypatch.setattr(
            module, "get_toolkit", lambda *a, config, **kw: Toolkit(config)
        )
    options = [
        "--robot",
        "testrobot",
        "--planner",
        "api",
        "--model",
        "test",
        "--explore",
        "--auto-merge-memory",
        "--memory-profile",
        "local",
        "--memory-dir",
        str(source),
        "--memory-workspace",
        mode,
        "--output-dir",
        str(run),
    ]
    if entrypoint == "dashboard":

        def run_one_task(controller):
            assert (
                controller._run_task(
                    ClaimedTask(number=1, request={}, output_dir=run), {}
                )
                is None
            )

        monkeypatch.setattr(DashboardServer, "start", lambda self: "http://localhost")
        monkeypatch.setattr(dashboard.DashboardSessionController, "run", run_one_task)
        options.append("--dashboard")
    monkeypatch.setattr(sys, "argv", ["rpent", *options])
    assert cli.main() == 0
    receipt = json.loads((run / "memory-merge.json").read_text())
    assert roots == [active, active]
    assert receipt["result"]["conflicts"] == 1
    assert (
        "A new candidate"
        in (active / "_internal" / "conflicts" / "note__from_cell.md").read_text()
    )
    assert (
        source / "global" / "note.md"
    ).read_text() == "existing hand-written strategy"
    assert receipt["status"] == "completed"
    assert (active / "global" / "note.md").is_file()
    assert (run / "memory-source.json").exists() is (mode == "copy")
    if mode == "copy":
        assert (source / "MEMORY.md").read_text() == "original seed"
        assert sorted(path.name for path in source.iterdir()) == ["MEMORY.md", "global"]


@pytest.mark.parametrize("mode", ["copy", "in-place"])
@pytest.mark.parametrize(
    "entry",
    [["--suite", "libero_10_task", "--task", "0"], ["--dashboard"]],
    ids=["cli", "dashboard"],
)
def test_memory_workspace_requires_exploration(monkeypatch, capsys, mode, entry):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rpent",
            "--robot",
            "libero",
            "--planner",
            "codex",
            *entry,
            "--memory-workspace",
            mode,
        ],
    )
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2
    assert "--memory-workspace requires --explore" in capsys.readouterr().err


@pytest.mark.parametrize("destination", ["nested", "existing"])
def test_cli_rejects_invalid_copy_before_opening_run_log(
    tmp_path, monkeypatch, capsys, destination
):
    source = tmp_path / "source"
    source.mkdir()
    (source / "MEMORY.md").write_text("seed")
    run = source / "run" if destination == "nested" else tmp_path / "run"
    if destination == "existing":
        (run / "memory").mkdir(parents=True)
        (run / "run.log").write_text("previous run\n")

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rpent",
            "--robot",
            "libero",
            "--suite",
            "libero_10_task",
            "--task",
            "0",
            "--explore",
            "--memory-dir",
            str(source),
            "--memory-workspace",
            "copy",
            "--output-dir",
            str(run),
        ],
    )
    monkeypatch.setattr(
        cli, "init_output_dir", lambda *a, **kw: pytest.fail("opened run log")
    )
    with pytest.raises(SystemExit) as caught:
        cli.main()
    assert caught.value.code == 2
    assert (
        "outside the source" if destination == "nested" else "already exists"
    ) in capsys.readouterr().err
    assert list(source.iterdir()) == [source / "MEMORY.md"]
    if destination == "existing":
        assert (run / "run.log").read_text() == "previous run\n"


@pytest.mark.parametrize(
    "layout", ["inside-source", "source-under-tasks", "tasks-alias"]
)
@pytest.mark.parametrize("direct", [False, True])
def test_dashboard_rejects_copy_overlap_before_startup(
    tmp_path, monkeypatch, capsys, layout, direct
):
    root = tmp_path / "session"
    source = tmp_path / "source"
    if layout == "inside-source":
        root = source / "session"
    elif layout == "source-under-tasks":
        source = root / "tasks" / "corpus"
    else:
        root.mkdir()
        (root / "tasks").symlink_to(source, target_is_directory=True)
    source.mkdir(parents=True)
    (source / "MEMORY.md").write_text("original")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rpent",
            "--robot",
            "libero",
            "--planner",
            "codex",
            "--dashboard",
            "--explore",
            "--memory-workspace",
            "copy",
            "--memory-dir",
            str(source),
            "--output-dir",
            str(root),
        ],
    )
    monkeypatch.setattr(
        dashboard, "init_output_dir", lambda *a, **kw: pytest.fail("opened session log")
    )
    with pytest.raises(SystemExit) as caught:
        if direct:
            from robots.libero.robot_spec import get_robot_spec

            spec = get_robot_spec()
            parser = cli._build_argparser()
            spec.add_cli_args(parser, use_dashboard=True)
            dashboard.run_dashboard_session(parser.parse_args(), spec, parser=parser)
        else:
            cli.main()
    assert caught.value.code == 2
    assert "outside the source" in capsys.readouterr().err
    assert list(source.iterdir()) == [source / "MEMORY.md"]
    assert not (root / "run.log").exists()
