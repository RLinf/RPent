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

"""RPent planner hosted by the official XPolicyLab policy server."""

from __future__ import annotations

import asyncio
import re
import time
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from queue import Empty
from threading import Thread
from typing import Any
from uuid import uuid4

from robots.robodojo.env_client import RoboDojoEnvClient
from robots.robodojo.primitives import RoboDojoPrimitives
from robots.robodojo.robot_spec import get_robot_spec
from robots.robodojo.toolkit import RoboDojoToolkit
from robots.robodojo.xpolicylab.bridge import Bridge, PublicPrimitives
from robots.robodojo.xpolicylab.planner import build_planner
from robots.robodojo.xpolicylab.task_step_limits import TASK_STEP_LIMITS
from rpent.dashboard.events import NullDashboardEventSink
from rpent.evaluation import write_json_atomic
from rpent.memory import MemoryManager
from rpent.tools import ToolResult
from rpent.tools.common import CommonTools
from rpent.tools.toolkit import ToolCancelled
from rpent.utils.config import get_repo_root
from rpent.utils.logging import get_logger, init_output_dir
from rpent.utils.rpc import make_rpc_client
from rpent.utils.templates import substitute

logger = get_logger(__name__)


class EpisodeFiles(MemoryManager):
    """Expose the guide, published reference files and the current audit directory."""

    GUIDE = Path("robots/robodojo/guides/GUIDE_RPENT.md")

    def __init__(self, memory: Path, output: Path, task: str) -> None:
        super().__init__(memory)
        self.references = {
            Path("references/current/audit.json"): self.root
            / f"task-specific/{task}_s0_l0.json",
            Path("references/current/recipe.jsonl"): self.root
            / f"task-specific/{task}_s0_l0_recipe.jsonl",
            Path("references/current/family.md"): self.root
            / f"task-family/task-family_robodojo_arx_x5_t{task}.md",
        }
        self.audit = output / "audit"
        self.audit.mkdir()
        self.guide = get_repo_root() / self.GUIDE

    def _authorize(self, path: str | Path, *, write: bool) -> Path:
        name = Path(path)
        if name == self.GUIDE and not write and self.guide.resolve() == self.guide:
            return self.guide
        if name.is_relative_to("episode"):
            resolved = (self.audit / name.relative_to("episode")).resolve()
            if resolved.is_relative_to(self.audit):
                return resolved
        if not write and name.is_relative_to("references"):
            resolved = self.references.get(
                name, self.root / name.relative_to("references")
            ).resolve()
            if resolved.is_relative_to(self.root):
                return super()._authorize(resolved, write=False)
        raise PermissionError("Path outside the evaluation file allowlist")

    def list_directory(self, path: str | Path) -> tuple[Path, list[str] | None]:
        name = Path(path)
        if name == Path("references/current"):
            visible = sorted(
                alias.name
                for alias in self.references
                if self.authorize_read(alias).is_file()
            )
            return name, visible
        resolved = self.authorize_read(name)
        if not resolved.is_dir():
            return resolved, None
        visible = []
        for entry in resolved.iterdir():
            try:
                self.authorize_read(name / entry.name)
            except PermissionError:
                continue
            visible.append(entry.name)
        if name == Path("references") and "current" not in visible:
            visible.append("current")
        return resolved, sorted(visible)

    def file_tool(self, declaration):
        def call(path="", **kwargs):
            path = path or "episode"
            try:
                result = declaration(path=path, **kwargs)
            except OSError as exc:
                if isinstance(exc, PermissionError):
                    raise PermissionError(
                        "Path outside the evaluation file allowlist"
                    ) from None
                return ToolResult(data={"error": f"{path}: {exc.strerror}"})
            if result.is_error:
                result.data["error"] = (
                    result.data["error"].split(": ", 1)[0] + ": " + path
                )
            else:
                result.data["path"] = str(Path(path))
            return result

        return declaration.with_handler(call)


class ExternalToolkit(RoboDojoToolkit):
    """Use public controller feedback while retaining RPent's existing tools."""

    def _register_common_tools(self) -> None:
        super()._register_common_tools()
        for name in ("read_text_file", "write_text_file", "list_dir"):
            self.add_tool(self._memory.file_tool(self._tools[name]), replace=True)
        listing = self._tools["list_dir"]
        aliases = {"output_dir": "episode"}
        self.add_tool(
            replace(
                listing,
                description=substitute(listing.description, aliases),
                _input_schema=substitute(listing.input_schema, aliases),
            ),
            replace=True,
        )

    def init_primitives(self, *, primitives_kwargs: dict[str, Any]) -> None:
        self._pending_perception = []
        self._state.reset()
        self._primitives = PublicPrimitives(
            **primitives_kwargs,
            check_cancelled=self.raise_if_cancelled,
        )

    def _register_robodojo_tools(self, vla_backend: str) -> None:
        super()._register_robodojo_tools(vla_backend)
        finish = CommonTools(memory=self._memory).finish
        self.add_tool(
            replace(
                finish, description="Record the observed outcome and finish planning."
            ),
            replace=True,
        )
        declaration = RoboDojoPrimitives.set_gripper.with_handler(
            self._primitives.set_gripper
        )
        self.add_tool(
            replace(
                declaration,
                description=(
                    "Move one gripper toward val (0 closed, 1 open) over steps native action targets. "
                    "Starts from the last requested/controller target, not measured opening. "
                    "gripper_target is the requested target; verify grasp through images. "
                    "After EE control, arm targets begin at measured joints."
                ),
            )
        )


class Model:
    """Single-environment XPolicyLab model; each episode gets a fresh planner."""

    def __init__(self, model_cfg: dict[str, Any]) -> None:
        if model_cfg.get("env_cfg_type") != "arx_x5":
            raise ValueError("RPent's XPolicyLab adapter requires dual ARX X5")
        if model_cfg.get("planner", "codex") not in {"codex", "api"}:
            raise ValueError("XPolicyLab supports restricted codex and api planners")
        self.task = model_cfg["task"]
        if not re.fullmatch(r"[A-Za-z0-9_]+", self.task):
            raise ValueError("Invalid task identifier")
        self.step_limit = TASK_STEP_LIMITS[self.task]
        self.rgb_only = model_cfg.get("rgb_only", True)
        self.cfg = model_cfg
        self.output_root = Path(model_cfg["output_dir"]).resolve()
        self.worker: Thread | None = None
        self.bridge: Bridge | None = None
        self.toolkit: ExternalToolkit | None = None
        self.report = {"status": "waiting"}

    def reset(self) -> None:
        """Discard per-episode observations, targets, action queues and history."""
        planner = None
        if self.bridge is not None:
            self.abort()
            planner = self.bridge.planner
        if self.worker is not None:
            self.worker.join(timeout=130)
            if self.worker.is_alive():
                raise RuntimeError(
                    "Previous planner did not stop; refusing to start another episode"
                )
        self.bridge = Bridge(self.step_limit, planner=planner)
        self.worker = None
        self.toolkit = None
        self.report = {"status": "waiting"}

    def update_obs(self, obs: dict) -> None:
        """Acknowledge an observation; the first observation starts the planner."""
        if self.bridge is None:
            raise RuntimeError("reset must precede observations")
        self.bridge.observe(obs)
        if self.worker is None:
            self.tag = f"episode-{uuid4().hex}"
            self.output = self.output_root / "episodes" / self.tag
            self.output.mkdir(parents=True, exist_ok=False)
            self.report = {
                "status": "running",
                "episode": {"task": self.task},
                "output_dir": str(self.output),
            }
            self.worker = Thread(target=self._run_episode, daemon=True)
            self.worker.start()

    def get_action(self) -> list[dict]:
        """Return one queued action, or no action while the planner is thinking."""
        if self.bridge is None:
            return []
        if self.report["status"] == "completed":
            self.report = dict(
                self.report,
                status="failed",
                error="Planner finished before the official episode ended",
            )
            write_json_atomic(self.output / "report.json", self.report)
        if self.report["status"] == "failed":
            raise RuntimeError(self.report.get("error") or "Planner failed")
        self.bridge.check()
        try:
            action = self.bridge.next_action(timeout=1)
        except Empty:
            return []
        return [] if action is None else [action]

    def episode_report(self) -> dict:
        """Return execution status to the evaluator, without advancing simulation."""
        return {**deepcopy(self.report), "timeout_s": self.cfg.get("timeout", 4800)}

    def abort(self) -> None:
        """Wake pending action waits and cancel current toolkit execution."""
        if self.bridge is not None:
            self.bridge.stop()
        if self.toolkit is not None:
            self.toolkit.cancel_active_and_wait()

    def _run_episode(self) -> None:
        started = time.monotonic()
        env = None
        report = dict(self.report)
        try:
            init_output_dir(self.output)
            write_json_atomic(self.output / "episode.json", {"task": self.task})
            env = RoboDojoEnvClient(self.bridge, expected_meta={"mode": "xpolicylab"})
            from robots.robodojo.vpp2_client import VPP2Client

            kwargs = {
                "env": env,
                "vla_client": VPP2Client(make_rpc_client(self.cfg["am_endpoint"])),
            }
            if endpoint := self.cfg.get("sam3_endpoint"):
                from rpent.robots.components.sam3_client import Sam3Client

                kwargs["sam3_client"] = Sam3Client(make_rpc_client(endpoint))
            memory = Path(self.cfg["memory_dir"])
            variables = {
                "env_cfg_type": "arx_x5",
                "recipe_tag": self.tag,
                "memory_dir": "references",
                "output_dir": "episode",
                "mode": "xpolicylab",
                "vla_backend": "vpp2",
                "rgb_only": self.rgb_only,
            }
            bundle = get_robot_spec().prompts
            system = bundle.render("system", variables=variables)
            user = bundle.render("user", variables=variables)
            user += "\n\nExecution interface: XPolicyLab."
            write_json_atomic(
                self.output / "task-instruction.json",
                {
                    "instruction": self.bridge.obs["instruction"],
                    "source": "observation.instruction",
                },
            )
            (self.output / "system_prompt.txt").write_text(system)
            (self.output / "user_prompt.txt").write_text(user)
            events = NullDashboardEventSink()
            self.toolkit = ExternalToolkit(
                primitives_kwargs=kwargs,
                dashboard_events=events,
                memory=EpisodeFiles(memory, self.output, self.task),
                state_output_dir=self.output,
                rgb_only=self.rgb_only,
            )
            planner = build_planner(
                self.cfg.get("planner", "codex"),
                output_dir=self.output,
                bridge=self.bridge,
                recipe_tag=self.tag,
                model=self.cfg.get("model"),
                reasoning_effort=self.cfg.get("reasoning_effort", "high"),
                timeout_s=self.cfg.get("timeout", 4800),
                dashboard_events=events,
            )
            self.bridge.check()
            result = planner.solve(
                system_prompt=system,
                user_message=user,
                toolkit=self.toolkit,
                max_turns=10000,
            )
            self.bridge.check()
            report = dict(
                report,
                status="failed"
                if result.error or result.finish_result is None
                else "completed",
                finish=result.finish_result,
                error=result.error,
                stats=result.stats,
                native_steps=self.bridge.status["step"],
                history_steps=env._history_step,
                inference_count=env._inference_index,
                elapsed_s=time.monotonic() - started,
            )
        except (ToolCancelled, asyncio.CancelledError) as exc:
            if self.bridge.feedback_error is not None:
                report = dict(report, status="failed", error=self.bridge.feedback_error)
            elif self.bridge.cancelled.is_set():
                report = dict(report, status="closed")
            else:
                report = dict(
                    report, status="failed", error=f"Planner cancelled: {exc}"
                )
        except Exception as exc:
            logger.exception("XPolicyLab planner episode failed")
            report = dict(report, status="failed", error=f"{type(exc).__name__}: {exc}")
        finally:
            try:
                if self.toolkit is not None:
                    self.toolkit.close()
                if env is not None:
                    env.close()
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
            self.bridge.actions.put(None)
