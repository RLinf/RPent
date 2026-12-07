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

"""Franka toolkit integrated with RPent's centralized environment state."""

from __future__ import annotations

import io
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from robots.franka import perception as franka_perception
from robots.franka import tools as franka_tools
from robots.franka.flash.common import fingerprint
from rpent.dashboard.events import DashboardEventSink
from rpent.session import EnvState
from rpent.tools import ToolResult, iter_tools
from rpent.tools.toolkit import Toolkit
from rpent.utils.logging import get_logger, get_output_dir

logger = get_logger("franka_toolkit")


def _encode_rgb_png(frame: Any) -> bytes:
    from PIL import Image

    arr = np.ascontiguousarray(np.asarray(frame, dtype=np.uint8))
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


if TYPE_CHECKING:
    from rpent.memory.manager import MemoryManager


class FrankaToolkit(Toolkit):
    """Common RPent tools plus safe single-Franka planner primitives."""

    _tools_module = franka_tools
    _primitives_cls = franka_tools.FrankaPrimitives

    def __init__(
        self,
        *,
        runtime_kwargs: dict[str, Any],
        dashboard_events: DashboardEventSink,
        memory: MemoryManager | None,
        state_output_dir: Path | str | None = None,
    ) -> None:
        runtime_kwargs = dict(runtime_kwargs)
        self.flash_options = runtime_kwargs.pop("flash_options", None)
        self._flash_solved = False
        recording_fingerprint = fingerprint()
        state = EnvState(Path(state_output_dir or get_output_dir()))
        super().__init__(
            dashboard_events=dashboard_events,
            state=state,
            memory=memory,
            action_model_available=runtime_kwargs.get("model") is not None,
        )
        self._primitives = self._primitives_cls(
            check_cancelled=self.raise_if_cancelled,
            **runtime_kwargs,
        )
        self._register_tools()
        self._state.reset()
        self._state.save("recording_fingerprint.json", recording_fingerprint, step=None)
        record = self._tools_module.dump_state(
            self._primitives,
            self._state,
            command=None,
            result=None,
            elapsed_s=None,
        )
        self._publish_step(record)

    def _register_tools(self) -> None:
        self.add_tools(iter_tools(self._primitives))
        for definition in iter_tools(self._tools_module, franka_perception):
            self.add_tool(
                definition.with_handler(partial(definition, state=self._state))
            )

    def solved(self) -> bool:
        """Return the operator-confirmed Flash replay outcome."""
        return self._flash_solved

    def capture_live_observation_images(
        self,
    ) -> tuple[list[dict[str, Any]], list[bytes]]:
        """Return live [agentview, wrist] PNGs without triggering Franka horizontal flip."""
        env = self._primitives.env
        get_live = getattr(env, "get_live_frames", None)
        obs = get_live() if callable(get_live) else env.get_observation()
        if not isinstance(obs, dict):
            return [], []
        metas: list[dict[str, Any]] = []
        pngs: list[bytes] = []
        extra = obs.get("extra_view_images")
        if extra is not None:
            extra_arr = np.asarray(extra)
            if extra_arr.ndim == 4:
                extra_arr = extra_arr[0]
            metas.append({"camera": "agentview"})
            pngs.append(_encode_rgb_png(extra_arr))
        main = obs.get("main_images")
        if main is not None:
            metas.append({"camera": "wrist"})
            pngs.append(_encode_rgb_png(np.asarray(main)))
        return metas, pngs

    def cancel_active_and_wait(self) -> None:
        """Issue out-of-band soft abort before draining active Franka tool calls."""
        abort = getattr(self._primitives.env, "abort_motion", None)
        if callable(abort):
            try:
                abort()
            except Exception as exc:
                logger.warning("Franka soft abort RPC failed: %s", exc)
        super().cancel_active_and_wait()

    def refresh_flash_state(self) -> None:
        """Capture current cameras and TCP without a reset or motion."""
        record = self._tools_module.dump_state(
            self._primitives,
            self._state,
            command={"action": "flash_observe"},
            result={"ok": True},
            elapsed_s=0.0,
        )
        self._publish_step(record)

    def get_env_state(
        self,
        *,
        command: dict[str, Any],
        result: dict[str, Any],
        elapsed_s: float,
    ) -> ToolResult:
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
