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

"""Verify every declarative GPU E2E suite's CLI args parse against its RobotSpec."""

from __future__ import annotations

import re

import pytest

from rpent.cli.main import _build_argparser
from rpent.robots.base import get_robot_spec
from tests.e2e_tests.suite import discover_suites

_ENV_RE = re.compile(r"\{env:[A-Za-z_][A-Za-z0-9_]*\}")
_GPU_N_RE = re.compile(r"\{gpu([0-9]+)\}")


def _materialize_arg(raw: str) -> str:
    """Replace suite placeholders with syntactically valid dummy values."""
    text = (
        raw.replace("{gpu}", "0")
        .replace("{output_dir}", "/tmp/rpent-e2e-out")
        .replace("{sidecar_endpoint}", "http://127.0.0.1:18080")
        .replace("{python}", "/usr/bin/python3")
    )
    text = _GPU_N_RE.sub(r"\1", text)
    return _ENV_RE.sub("http://127.0.0.1:18080", text)


def _iter_suite_cases() -> list[tuple[str, str, str, list[str]]]:
    """Collect (suite_name, case_name, robot_name, argv) tuples for all suites."""
    cases: list[tuple[str, str, str, list[str]]] = []
    for suite_name, suite in discover_suites().items():
        robot_name = str(suite.get("robot") or suite_name)
        base_args = [str(a) for a in (suite.get("base_args") or ())]
        for case in suite.get("cases") or ():
            case_name = str(case["name"])
            case_args = [str(a) for a in (case.get("args") or ())]
            argv = [
                "--robot",
                robot_name,
                *(_materialize_arg(a) for a in (*base_args, *case_args)),
            ]
            cases.append((suite_name, case_name, robot_name, argv))
    return cases


_SUITE_CASES = _iter_suite_cases()


@pytest.mark.parametrize(
    ("suite_name", "case_name", "robot_name", "argv"),
    _SUITE_CASES,
    ids=[f"{s}:{c}" for s, c, _, _ in _SUITE_CASES],
)
def test_e2e_suite_cli_args_parse(
    suite_name: str,
    case_name: str,
    robot_name: str,
    argv: list[str],
) -> None:
    """Every suite case's CLI flags must be accepted by the robot's argparser."""
    parser = _build_argparser()
    spec = get_robot_spec(robot_name)
    spec.add_cli_args(parser, False)
    parsed = parser.parse_args(argv)
    assert parsed.robot_name == robot_name, f"{suite_name}:{case_name}"
