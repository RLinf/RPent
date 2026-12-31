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

"""``rpent-mapping`` delegates to the ``tool-mapping`` component."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from rpent.cli import mapping as mapping_cli
from rpent.install.require import MissingComponentError


def test_mapping_entry_runs_the_component_cli(monkeypatch: pytest.MonkeyPatch):
    calls: list[tuple] = []

    def component_main(*args):
        calls.append(args)
        return 3

    monkeypatch.setattr(sys, "argv", ["rpent-mapping", "init-template"])
    monkeypatch.setattr(
        mapping_cli,
        "require",
        lambda component, module: SimpleNamespace(main=component_main),
    )

    assert mapping_cli.main() == 3
    assert calls == [()]


@pytest.mark.parametrize("args", [[], ["refine-depth"]])
def test_help_works_without_the_component_environment(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], args: list[str]
):
    monkeypatch.setattr(sys, "argv", ["rpent-mapping", *args, "--help"])
    for name in ("torch", "mdm", "xformers"):
        monkeypatch.setitem(sys.modules, name, None)

    def unexpected(component, module):
        raise AssertionError("help must not consult the environment")

    monkeypatch.setattr(mapping_cli, "require", unexpected)

    with pytest.raises(SystemExit) as exit_info:
        mapping_cli.main()

    assert exit_info.value.code == 0
    output = capsys.readouterr().out
    assert "usage: rpent mapping" in output
    assert "refine-depth" in output


def test_help_survives_a_wheel_without_the_component(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    import builtins

    real_import = builtins.__import__

    def guarded(name, *args, **kwargs):
        if name.split(".")[0] == "components":
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    monkeypatch.setattr(sys, "argv", ["rpent-mapping", "--help"])

    assert mapping_cli.main() == 0

    output = capsys.readouterr().out
    assert "usage: rpent mapping" in output
    assert "rpent install --tool mapping --venv .venv-mapping" in output
    assert "refine-depth" in output
    assert "rpent install --tool mapping_lingbot --venv .venv-mapping\n" in output


@pytest.mark.parametrize(
    ("command", "target"),
    [("init-template", "tool-mapping"), ("refine-depth", "tool-mapping_lingbot")],
)
def test_mapping_entry_reports_a_missing_component(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], command, target
):
    monkeypatch.setattr(sys, "argv", ["rpent-mapping", command])

    def missing(component, module):
        raise MissingComponentError(
            f"component {component!r} requires {module!r}, which is not importable"
        )

    monkeypatch.setattr(mapping_cli, "require", missing)

    assert mapping_cli.main() == 1
    assert f"component {target!r} requires" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("command", "dependency", "component", "options"),
    [
        (
            "prepare-stereo",
            "scipy",
            "tool-mapping",
            ["--calibration", "stereo.yaml", "--camera-pose", *["0"] * 6],
        ),
        ("raft-to-rgbd", "cv2", "tool-mapping", ["--flow-dir", "flow"]),
        ("refine-depth", "cv2", "tool-mapping_lingbot", []),
    ],
)
def test_mapping_dependency_hint_uses_environment_fingerprint(
    tmp_path, monkeypatch, caplog, command, dependency, component, options
):
    import logging

    from rpent.install.installer import write_fingerprint

    (tmp_path / "pyvenv.cfg").touch()
    write_fingerprint(tmp_path, {"targets": [component], "components": {component: {}}})
    monkeypatch.setenv("VIRTUAL_ENV", str(tmp_path))
    monkeypatch.setattr(logging.getLogger("rpent"), "propagate", True)
    if dependency == "scipy":
        monkeypatch.setitem(sys.modules, "cv2", SimpleNamespace())
    monkeypatch.setitem(sys.modules, dependency, None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rpent-mapping",
            command,
            "--input",
            "source",
            "--output",
            "result",
            *options,
        ],
    )
    assert mapping_cli.main() == 1
    assert f"requires '{dependency}'" in caplog.text
    assert (
        f"rpent install --tool {component.removeprefix('tool-')} --venv {tmp_path}"
        in caplog.text
    )


def test_mapping_template_needs_no_vision_dependencies(tmp_path, monkeypatch):
    for name in ("cv2", "scipy", "torch", "mdm"):
        monkeypatch.setitem(sys.modules, name, None)
    output = tmp_path / "map.ini"
    args = [
        "rpent-mapping",
        "init-template",
        "--kind",
        "rtabmap",
        "--output",
        str(output),
    ]
    monkeypatch.setattr(
        sys,
        "argv",
        [
            *args,
            "--camera-pose",
            "0",
            "0",
            "0.5",
            "0",
            "90",
            "0",
        ],
    )
    assert mapping_cli.main() == 0
    assert "localTransform=0.0 0.0 0.5 0.0 1.5707963267948966 0.0" in output.read_text()


@pytest.mark.parametrize(
    "pose", ["1 2 3 4 5", "0 0 0 0 inf 0", "0 0 0 0 0 0\nkey=extra"]
)
def test_template_rejects_malformed_prepared_pose(tmp_path, pose):
    import json

    from components.tools.mapping.cli import init_template

    (tmp_path / "stereo.json").write_text(json.dumps({"local_transform": pose}))
    output = tmp_path / "map.ini"
    with pytest.raises(ValueError, match="local_transform.*stereo.json"):
        init_template(kind="rtabmap", output=output, prepared=tmp_path)
    assert not output.exists()


def test_mapping_ini_preserves_special_characters_in_paths(tmp_path):
    import json
    import re

    from components.tools.mapping.cli import init_template

    rgbd = tmp_path / 'left, "cam";raw\\frame'
    output = tmp_path / "相机📷" / "map.ini"
    init_template(kind="rtabmap", output=output, rgbd=rgbd)
    settings = dict(
        line.split("=", 1)
        for line in output.read_text().splitlines()
        if line and line[0] not in "#["
    )
    for key, child in (
        ("calibrationName", "camera.yaml"),
        (r"RGBDImages\path_rgb", "rgb"),
        (r"RGBDImages\path_depth", "depth"),
    ):
        assert json.loads(settings[key]) == str(rgbd.resolve() / child)
    work_dir = settings[r"Rtabmap\WorkingDirectory"]
    units = re.findall(r"\\x([0-9a-f]{4})", work_dir)
    assert bytes.fromhex("".join(units)).decode("utf-16-be") == str(
        output.parent.resolve()
    )
