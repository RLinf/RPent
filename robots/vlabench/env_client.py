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

"""RPC client for one VLABench environment server with token-scoped cancellation."""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from components.sim.vlabench.contracts import check_env_meta, validate_motion_receipt
from rpent.components.env.client import BaseEnvClient

if TYPE_CHECKING:
    from rpent.utils.rpc import RpcClient


class VLABenchEnvClient(BaseEnvClient):
    """Client for one VLABench environment server with token-scoped motion cancellation."""

    _TIMEOUT_S = {
        **BaseEnvClient._TIMEOUT_S,
        "env.reset": 300.0,
        "env.execute_pose": 300.0,
        "env.execute_gripper": 300.0,
        "env.sensor_snapshot": 120.0,
    }

    def __init__(
        self,
        client: RpcClient,
        *,
        task_name: str,
        track: str,
        episode_index: int,
        seed: int,
        eval_unseen: bool = False,
        max_episode_steps: int | None = None,
    ) -> None:
        self._client = client
        self.terminated = self.truncated = False
        meta = client.call("env.get_env_meta", timeout_s=self._TIMEOUT_S["default"])
        kw = {
            "task_name": task_name,
            "track": track,
            "episode_index": episode_index,
            "seed": seed,
            "eval_unseen": eval_unseen,
        }
        self.server_meta = check_env_meta(meta, **kw)
        if max_episode_steps is not None:
            actual = self.server_meta.get("max_episode_steps")
            if type(actual) is not int or actual != int(max_episode_steps):
                exp = int(max_episode_steps)
                raise ValueError(
                    f"VLABench server max_episode_steps mismatch: expected {exp}, got {actual!r}"
                )
        self.reset()

    def close(self) -> None:
        """Close the underlying RPC client."""
        self._client.close()

    def reset(self) -> dict[str, Any]:
        """Start a new episode and clear the terminal flags."""
        self.last_obs = self._client.call("env.reset", timeout_s=300.0)
        self.terminated = self.truncated = False
        return self.last_obs

    def sensor_snapshot(
        self, *, cameras: list[str], height: int = 512, width: int = 512
    ) -> dict[str, Any]:
        """Render calibrated RGB-D frames and the robot state."""
        kw = {"cameras": cameras, "height": height, "width": width}
        return self._client.call("env.sensor_snapshot", kwargs=kw, timeout_s=120.0)

    def robot_model_state(self) -> dict[str, Any]:
        """Return Franka joint angles, finger widths, and world-from-EEF pose."""
        return self._client.call("env.robot_model_state", timeout_s=30.0)

    def task_status(self) -> dict[str, Any]:
        """Return native task success, terminal flags, and episode step budget."""
        return self._client.call("env.task_status", timeout_s=30.0)

    def execute_pose(
        self,
        *,
        xyz: list[float],
        quaternion_xyzw: list[float],
        gripper: Any,
        max_steps: int,
        tol: float,
        step_clip: float,
        ori_tol: float,
        allow_ik_symmetry_flip: bool = False,
        check_cancelled: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        """Servo the end effector toward a finite world pose."""
        kw = {
            "xyz": [float(v) for v in xyz],
            "quaternion_xyzw": [float(v) for v in quaternion_xyzw],
            "gripper": gripper,
            "max_steps": int(max_steps),
            "tol": float(tol),
            "step_clip": float(step_clip),
            "ori_tol": float(ori_tol),
            "allow_ik_symmetry_flip": bool(allow_ik_symmetry_flip),
        }
        return self._execute_motion("env.execute_pose", kw, check_cancelled)

    def execute_gripper(
        self,
        *,
        gripper: float,
        steps: int,
        check_cancelled: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        """Hold the arm and drive the fingers for a bounded number of steps."""
        kw = {"gripper": gripper, "steps": int(steps)}
        return self._execute_motion("env.execute_gripper", kw, check_cancelled)

    def _execute_motion(
        self,
        method: str,
        kwargs: dict[str, Any],
        check_cancelled: Callable[[], None] | None,
    ) -> dict[str, Any]:
        if check_cancelled is not None:
            check_cancelled()
        mid = self._client.call("env.begin_motion", timeout_s=30.0)
        if not isinstance(mid, str) or not mid:
            raise RuntimeError("invalid VLABench motion token")
        done, errors = threading.Event(), []

        def cancel() -> None:
            ack = self._client.call(
                "env.cancel_motion", kwargs={"motion_id": mid}, timeout_s=5.0
            )
            if ack != {"motion_id": mid, "cancel_requested": True}:
                raise RuntimeError("VLABench did not acknowledge cancellation")

        def monitor() -> None:
            while not done.wait(0.02):
                try:
                    check_cancelled()  # type: ignore[misc]
                except Exception:
                    try:
                        cancel()
                    except Exception as exc:
                        errors.append(exc)
                    return

        watcher = None
        if check_cancelled is not None:
            watcher = threading.Thread(
                target=monitor, name="vlabench-cancel", daemon=True
            )
            watcher.start()
        try:
            kw = {**kwargs, "motion_id": mid}
            res = self._client.call(
                method, kwargs=kw, timeout_s=self._TIMEOUT_S[method]
            )
            validate_motion_receipt(res, method, kwargs, mid)
        except Exception:
            try:
                cancel()
            except Exception:
                pass
            raise
        finally:
            done.set()
            if watcher is not None:
                watcher.join()
        if errors:
            msg = "VLABench cancellation failed; execution state unknown"
            raise RuntimeError(msg) from errors[0]
        self.terminated, self.truncated = res["terminated"], res["truncated"]
        return res
