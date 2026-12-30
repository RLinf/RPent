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

"""Local, operator-confirmed Dashboard for one native Franka session.

Run python -m robots.franka.native.panel --robot-config /path/to/franka.yaml
on the controller host. Keep the terminal open. Ending the terminal session
releases the native runtime. No planner or model service is started.
"""

from __future__ import annotations

import argparse
import sys
from contextlib import ExitStack
from pathlib import Path

from robots.franka.robot_spec import FRANKA_DASHBOARD_SPEC, get_robot_spec
from rpent.dashboard.events import RunStartedEvent
from rpent.dashboard.server import DashboardServer
from rpent.dashboard.state import DashboardState
from rpent.utils.logging import init_output_dir


def panel_state(output: Path) -> DashboardState:
    """Limit the native session to commands implemented by the manual panel."""
    return DashboardState(
        output_dir=output,
        dashboard_spec={
            **FRANKA_DASHBOARD_SPEC,
            "runtime_components": tuple(
                c
                for c in FRANKA_DASHBOARD_SPEC["runtime_components"]
                if c["name"] == "env"
            ),
            "primitives": ("move_pose", "move_delta", "rotate_delta", "set_gripper"),
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot-config", type=Path, required=True)
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args()
    if not sys.stdin.isatty():
        parser.error("A local operator terminal is required")
    if not 0 <= args.port <= 65535:
        parser.error("Invalid port")
    from robots.franka.stateless import StatelessFrankaToolkit

    spec = get_robot_spec()
    options = argparse.Namespace(
        planner="stateless",
        franka_native=True,
        no_am=True,
        am_endpoint=None,
        env_endpoint=None,
        robot_config=str(args.robot_config.expanduser().resolve(strict=True)),
        franka_task="Manual native Franka control",
        output_dir=None,
        franka_pen_calibration=None,
        franka_board_z_m=None,
    )
    config = spec.parse_config(options)
    output = init_output_dir(config.output_dir)
    state = panel_state(output)
    server = DashboardServer(
        state=state, port=args.port, cua_panel=True, planner="Manual"
    )
    print(f"Panel (disconnected): {server.start()}/cua", flush=True)
    print(f"Native Franka configuration: {options.robot_config}")
    if (
        input("Clear the workspace. Type FR3 to enable real robot control: ").strip()
        != "FR3"
    ):
        return
    with ExitStack() as stack:
        daemons, runtime = spec.init_runtime(options, output, state, {"env"})
        for daemon in daemons:
            stack.callback(daemon.stop)
        if runtime["env"].meta.get("backend") != "native_fr3":
            raise RuntimeError("Expected the native FR3 backend")
        toolkit = StatelessFrankaToolkit(
            runtime_kwargs=runtime,
            dashboard_events=state,
            memory=None,
            state_output_dir=output,
        )
        stack.callback(toolkit.close)
        state.bind_toolkit(toolkit)
        stack.callback(state.unbind_toolkit, toolkit)
        state.emit(RunStartedEvent())
        state.set_planner_activity("idle", accepting_input=False)
        print("Native control enabled.", flush=True)
        try:
            input("Press Enter to disconnect and stop the panel. ")
        except (EOFError, KeyboardInterrupt):
            pass


if __name__ == "__main__":
    main()
