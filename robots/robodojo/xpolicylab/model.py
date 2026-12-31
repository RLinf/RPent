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

"""RPent episode lifecycle exposed through the XPolicyLab policy server."""

from __future__ import annotations

import asyncio
import re
import time
from copy import deepcopy
from pathlib import Path
from queue import Empty
from threading import Thread
from typing import Any

from robots.robodojo.env_client import RoboDojoEnvClient
from robots.robodojo.xpolicylab.bridge import Bridge, ExternalEnvironment
from robots.robodojo.xpolicylab.config import deployment_config
from robots.robodojo.xpolicylab.motion import MotionPlanner
from robots.robodojo.xpolicylab.session import build_xpolicylab_session
from rpent.evaluation import write_json_atomic
from rpent.planner.base import PlannerCancellation
from rpent.planner.stop import resolve_stop_info
from rpent.utils.logging import get_logger, init_output_dir
from rpent.utils.teardown import merge_interrupt

logger = get_logger(__name__)


class Model:
    """Attach a fresh RPent session to each official evaluator episode."""

    def __init__(self, model_cfg: dict[str, Any]) -> None:
        self.cfg = deployment_config(model_cfg)
        self.output_root = Path(self.cfg["output_dir"]).resolve()
        init_output_dir(self.output_root)
        self.motion = MotionPlanner(self.cfg.get("runtime_root"))
        self.worker: Thread | None = None
        self.bridge: Bridge | None = None
        self.cancellation = PlannerCancellation()
        self.context: dict | None = None
        self.report = {"status": "waiting"}

    def reset(self) -> None:
        """Stop the previous session and clear its observation and action state."""
        if self.bridge is not None:
            self.abort()
        if self.worker is not None:
            self.worker.join(timeout=130)
            if self.worker.is_alive():
                raise RuntimeError(
                    "Previous planner did not stop; refusing to start another episode"
                )
        self.bridge = Bridge()
        self.worker = None
        self.cancellation = PlannerCancellation()
        self.context = None
        self.report = {"status": "waiting"}

    def update_obs(self, obs: dict) -> None:
        """Acknowledge an observation and start the planner at step zero."""
        if self.bridge is None:
            raise RuntimeError("reset must precede observations")
        receipt = obs["episode_status"]
        context = obs["rpent_episode"]
        if self.context is not None and context != self.context:
            raise ValueError("Episode identity changed without reset")
        self.bridge.observe(obs)
        if self.worker is None:
            if receipt["step"] != 0:
                raise ValueError("A new planner must attach at action step zero")
            if not re.fullmatch(r"[A-Za-z0-9_]+", context["task"]):
                raise ValueError("Invalid task identifier")
            for field in ("seed", "layout"):
                if type(context[field]) is not int or context[field] < 0:
                    raise ValueError(f"Invalid {field}")
            self.context = dict(context)
            tag = f"{context['task']}_s{context['seed']}_l{context['layout']}"
            self.output = self.output_root / "episodes" / tag
            if attempt := context.get("attempt"):
                if (
                    not isinstance(attempt, str)
                    or attempt == ".."
                    or Path(attempt).name != attempt
                    or "\0" in attempt
                ):
                    raise ValueError(
                        f"Expected an attempt directory name, got {attempt!r}"
                    )
                self.output /= attempt
            self.output.mkdir(parents=True, exist_ok=False)
            self.report = {
                "status": "running",
                "episode": self.context,
                "output_dir": str(self.output),
            }
            self.worker = Thread(target=self._run_episode, daemon=True)
            self.worker.start()

    def get_action(self) -> list[dict]:
        """Return one queued action, or no action while the planner is thinking."""
        if self.bridge is None:
            return []
        try:
            action = self.bridge.actions.get(timeout=1)
        except Empty:
            return []
        return [] if action is None else [action]

    def episode_report(self) -> dict:
        """Return planner execution status without advancing simulation."""
        return {**deepcopy(self.report), "timeout_s": self.cfg["timeout"]}

    def abort(self) -> None:
        """Stop the episode handshake and the planner loop."""
        if self.bridge is not None:
            self.bridge.stop()
        self.cancellation.cancel()

    def _run_episode(self) -> None:
        started = time.monotonic()
        bridge = self.bridge
        env = None
        session = None
        capture = None
        result = None
        solve_error: BaseException | None = None
        report = dict(self.report)
        try:
            init_output_dir(self.output)
            write_json_atomic(self.output / "episode.json", self.context)
            instruction = bridge.obs["instruction"]
            write_json_atomic(
                self.output / "task-instruction.json",
                {"instruction": instruction, "source": "observation.instruction"},
            )
            env = RoboDojoEnvClient(
                ExternalEnvironment(bridge, self.motion.plan_arm_path),
                expected_meta={"mode": "xpolicylab"},
            )
            session, solve = build_xpolicylab_session(
                config=self.cfg,
                episode=self.context,
                output=self.output,
                env=env,
                cancellation=self.cancellation,
            )
            if self.cfg.get("record_trajectory"):
                from rpent.session.planner_capture import start_planner_task

                capture = start_planner_task(
                    session.toolkit.state,
                    instruction=instruction,
                    system_prompt=(self.output / "system_prompt.txt").read_text(),
                    tools=session.toolkit.list_tools(),
                    config={
                        **self.context,
                        "planner": self.cfg["planner"],
                        "model": self.cfg["model"],
                        "reasoning_effort": self.cfg["reasoning_effort"],
                        "max_turns": self.cfg["max_turns"],
                        "timeout": self.cfg["timeout"],
                        "am_endpoint": self.cfg.get("am_endpoint"),
                        "sam3_endpoint": self.cfg.get("sam3_endpoint"),
                        "memory_dir": self.cfg.get("memory_dir"),
                    },
                )
            result = solve()
            stop = resolve_stop_info(
                result.stop_info,
                reason=result.stop_reason,
                stats=result.stats,
                error=result.error,
                finish_result=result.finish_result,
            )
            completed = (
                stop["category"] == "budget"
                or (
                    stop["category"] == "completed"
                    and (bridge.terminated or bridge.truncated)
                )
                or (
                    result.finish_result is not None
                    and stop["category"] not in {"error", "cancelled", "timeout"}
                )
            )
            report = dict(
                report,
                status="completed" if completed else "failed",
                stop_reason=stop["reason"],
                finish=result.finish_result,
                error=result.error,
                stats=result.stats,
                native_steps=bridge.status["step"],
                history_steps=env.history_step,
                inference_count=env.inference_count,
                elapsed_s=time.monotonic() - started,
            )
        except asyncio.CancelledError as exc:
            solve_error = exc
            report = dict(
                report,
                status="failed",
                stop_reason="cancelled",
                error=str(exc) or "Planner cancelled",
            )
        except BaseException as exc:
            solve_error = exc
            logger.exception("XPolicyLab planner episode failed")
            report = dict(report, status="failed", error=f"{type(exc).__name__}: {exc}")
        finally:
            cleanup_exc: BaseException | None = None
            if session is not None:
                try:
                    session.close()
                except BaseException as exc:
                    cleanup_exc = merge_interrupt(cleanup_exc, exc)
                    if not isinstance(exc, Exception):
                        logger.warning(
                            "XPolicyLab session close interrupted",
                            exc_info=True,
                        )
            if env is not None:
                try:
                    env.close()
                except BaseException as exc:
                    if cleanup_exc is not None and isinstance(exc, Exception):
                        logger.warning(
                            "Failed to close XPolicyLab env after session cleanup error",
                            exc_info=True,
                        )
                    elif not isinstance(exc, Exception):
                        logger.warning(
                            "XPolicyLab env close interrupted",
                            exc_info=True,
                        )
                    cleanup_exc = merge_interrupt(cleanup_exc, exc)
            if isinstance(cleanup_exc, Exception):
                report = dict(report, status="failed", cleanup_error=str(cleanup_exc))
            elif cleanup_exc is not None:
                report = dict(
                    report,
                    status="failed",
                    cleanup_error=f"{type(cleanup_exc).__name__}: {cleanup_exc}",
                )
            if capture is not None:
                try:
                    from rpent.session.planner_capture import end_planner_task

                    end_planner_task(
                        capture,
                        result,
                        finish_result=result.finish_result if result else None,
                        environment_success=None,
                        exception=solve_error,
                    )
                except Exception as exc:
                    report = dict(report, status="failed", cleanup_error=str(exc))
            try:
                write_json_atomic(self.output / "report.json", report)
            except Exception as exc:
                report = dict(
                    report,
                    status="failed",
                    error=f"Could not save episode report: {exc}",
                )
                logger.exception("Failed to save episode report")
            self.report = report
            bridge.actions.put(None)
            if cleanup_exc is not None and not isinstance(cleanup_exc, Exception):
                raise cleanup_exc
