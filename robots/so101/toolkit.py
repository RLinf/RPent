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

"""SO-101 toolkit integrated with RPent's centralized environment state."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from robots.so101 import calibration as so101_calibration
from robots.so101 import policy_mask
from robots.so101 import tools as so101_tools
from rpent.dashboard.events import DashboardEventSink
from rpent.session import EnvState
from rpent.tools import ToolResult, iter_tools
from rpent.tools.toolkit import Toolkit
from rpent.utils.logging import get_logger, get_output_dir
from rpent.utils.rpc import RpcError

if TYPE_CHECKING:
    from rpent.memory.manager import MemoryManager


logger = get_logger(__name__)


class SO101Toolkit(Toolkit):
    """Common RPent tools plus joint-space SO-101 primitives."""

    _tools_module = so101_tools
    _primitives_cls = so101_tools.SO101Primitives

    def __init__(
        self,
        *,
        runtime_kwargs: dict[str, Any],
        dashboard_events: DashboardEventSink,
        memory: MemoryManager | None,
        state_output_dir: Path | str | None = None,
        wrist_calibration: so101_calibration.WristCalibration | None = None,
        carry_height_floor_m: float | None = None,
        carry_cross_min_m: float | None = None,
        mask_policy_image: bool = False,
        gripper_empty_opening: float = 0.045,
        gripper_certain_opening: float = 0.09,
    ) -> None:
        """Register the SO-101 tools and record step 0.

        ``wrist_calibration`` adds ``locate_pixel``; without it the planner
        has no pixel-to-table tool.
        """
        state = EnvState(Path(state_output_dir or get_output_dir()))
        super().__init__(
            dashboard_events=dashboard_events,
            state=state,
            memory=memory,
            action_model_available=runtime_kwargs.get("model") is not None,
        )
        self._primitives = self._primitives_cls(
            check_cancelled=self.raise_if_cancelled,
            carry_height_floor_m=carry_height_floor_m,
            carry_cross_min_m=carry_cross_min_m,
            mask_policy_image=mask_policy_image,
            gripper_empty_opening=gripper_empty_opening,
            gripper_certain_opening=gripper_certain_opening,
            calibration=wrist_calibration,
            table_height_m=(
                0.0
                if wrist_calibration is None
                else float(wrist_calibration.table_height_m)
            ),
            **runtime_kwargs,
        )
        self.add_tools(_softened(iter_tools(self._primitives)))
        for definition in iter_tools(self._tools_module):
            self.add_tool(
                _soften(definition.with_handler(partial(definition, state=self._state)))
            )
        if wrist_calibration is not None:
            self.add_tool(
                _soften(
                    so101_calibration.locate_pixel.with_handler(
                        partial(
                            so101_calibration.locate_pixel,
                            state=self._state,
                            calibration=wrist_calibration,
                            kinematics=self._primitives.kinematics,
                        )
                    )
                )
            )
        masker = runtime_kwargs.get("policy_masker")
        if masker is not None and mask_policy_image:
            self.add_tool(
                _soften(
                    policy_mask.set_policy_target.with_handler(
                        partial(policy_mask.set_policy_target, masker=masker)
                    )
                )
            )
        if masker is not None:
            if wrist_calibration is not None:
                self.add_tool(
                    _soften(
                        policy_mask.remember_container.with_handler(
                            partial(
                                policy_mask.remember_container,
                                masker=masker,
                                state=self._state,
                            )
                        )
                    )
                )
        self._state.reset()
        record = self._tools_module.dump_state(
            self._primitives,
            self._state,
            command=None,
            result=None,
            elapsed_s=None,
        )
        self._publish_step(record)

    def get_env_state(
        self,
        *,
        command: dict[str, Any],
        result: dict[str, Any],
        elapsed_s: float,
    ) -> ToolResult:
        """Record the step that follows ``command`` and return its observation."""
        record = self._tools_module.dump_state(
            self._primitives,
            self._state,
            command=command,
            result=result,
            elapsed_s=elapsed_s,
        )
        output = self._tools_module.view_env_state(record.step_idx, state=self._state)
        output.data["agent_elapsed_s"] = elapsed_s
        return output


def _soften(definition: Any) -> Any:
    """Turn a tool refusal into a result the planner can act on.

    A refusal -- the tip cannot follow, the pixel is not on a container, the
    jaws hold something -- tells the planner what to do next, which is more
    useful as data than as a traceback that costs the turn. The exception is
    what carries the explanation, so it is kept as the result's text.
    """
    handler = definition.handler

    def refusing(*args: Any, **kwargs: Any) -> ToolResult:
        try:
            return handler(*args, **kwargs)
        except RpcError:
            # A transport or server failure is not a refusal: the command may
            # have been applied. Let the toolkit record it as an error with
            # execution_uncertain so the planner does not retry a relative move.
            raise
        except (ValueError, RuntimeError) as exc:
            # The masker raises RuntimeError for "no fresh frame" and "gripper
            # point not segmented"; both are refusals the planner can act on.
            logger.warning("refused: %s", exc)
            return ToolResult(data={"ok": False, "refused": str(exc)})

    return definition.with_handler(refusing)


def _softened(definitions: Any) -> Any:
    return [_soften(definition) for definition in definitions]
