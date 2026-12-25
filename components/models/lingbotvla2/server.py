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

"""Serve LingBot-VLA 2.0 over the native LingBot WebSocket protocol.

Use a Python environment with Robbyant/lingbot-vla-v2 and RPent core installed.
The exported hf_ckpt directory must retain its original checkpoint tree.
"""

import argparse
import os
from pathlib import Path
from typing import Any

import numpy as np

from components.models.lingbotvla2.contracts import (
    ROBOTWIN_CONFIG_RELPATH,
    ROBOTWIN_NORM_RELPATH,
    ROBOTWIN_USE_LENGTH,
    robotwin_runtime_contract,
    validate_robotwin_transform,
    vla_runtime_contract,
)
from rpent.components.models.facade import BaseVLAFacade
from rpent.utils.daemon import watch_parent_death


class LingBotVLA2Facade(BaseVLAFacade):
    """Adapt one configured policy to RPent's single-observation VLA interface."""

    def __init__(
        self,
        policy: Any,
        transform: Any,
        use_length: int | None = None,
        *,
        robotwin_eef: bool = False,
    ) -> None:
        horizon = policy.config.chunk_size
        default_length = ROBOTWIN_USE_LENGTH if robotwin_eef else horizon
        length = default_length if use_length is None else use_length
        if not 1 <= length <= horizon:
            raise ValueError(f"Expected use_length in [1, {horizon}], got {length}")
        metadata = vla_runtime_contract(transform, length)
        if robotwin_eef:
            validate_robotwin_transform(transform, metadata)
            metadata = robotwin_runtime_contract()
        super().__init__(model_meta=metadata)
        # The upstream reset method resolves only built-in robot names. Bind the
        # external transform once and request a fresh chunk for every observation.
        policy.vla.feature_transform = transform
        policy.action_key = list(metadata["action_dims"])
        policy.use_length = length
        self._policy = policy

    def infer(self, obs: dict[str, Any]) -> dict[str, Any]:
        """Serialize WebSocket predictions through the same lock as the V1 worker."""
        return self._dispatch("vla.predict", (obs, None), {})

    def predict(
        self, obs: dict[str, Any], options: dict | None = None
    ) -> dict[str, np.ndarray]:
        """Forward only configured features and the task to the native policy."""
        if options:
            raise ValueError(f"Expected no prediction options, got {list(options)}")
        instruction = obs.get("task")
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("Expected a non-empty task instruction")
        payload: dict[str, Any] = {"task": instruction}
        for key in self._model_meta["image_keys"]:
            rgb = np.asarray(obs.get(key))
            if (
                rgb.ndim != 3
                or rgb.shape[-1] != 3
                or 0 in rgb.shape
                or rgb.dtype != np.uint8
            ):
                raise ValueError(
                    f"Expected {key} as [H, W, 3] uint8 RGB, got {rgb.shape} {rgb.dtype}"
                )
            # Msgpack returns read-only buffers. PyTorch needs writable NumPy storage.
            payload[key] = rgb.copy() if not rgb.flags.writeable else rgb
        for key, width in self._model_meta["state_dims"].items():
            state = np.asarray(obs.get(key))
            if state.shape != (width,) or state.dtype.kind not in "iuf":
                raise ValueError(
                    f"Expected numeric {key} with shape ({width},), got {state.shape} {state.dtype}"
                )
            state = state.astype(np.float32, copy=not state.flags.writeable)
            if not np.isfinite(state).all():
                raise ValueError(f"Expected finite {key} values, got NaN or Inf")
            payload[key] = state
        return self._policy.infer(payload)


def _load_facade(args: argparse.Namespace) -> LingBotVLA2Facade:
    checkpoint = args.model_path.expanduser().absolute()
    robot_config = args.robot_config.expanduser().resolve()
    norm_path = args.norm_path.expanduser().resolve()
    training_config = checkpoint.parent.parent.parent / "lingbotvla_cli.yaml"
    for path in (robot_config, norm_path, training_config):
        if not path.is_file():
            raise FileNotFoundError(f"Missing LingBot-VLA 2.0 file: {path}")
    if not any(checkpoint.glob("*.safetensors")):
        raise FileNotFoundError(f"Expected safetensors weights in {checkpoint}")
    if args.qwen_path:
        qwen_path = args.qwen_path.expanduser().resolve()
        if not qwen_path.is_dir():
            raise NotADirectoryError(f"Expected a Qwen3-VL directory, got {qwen_path}")
        os.environ["QWEN3VL_PATH"] = str(qwen_path)

    from deploy.lingbot_vla_v2_policy import LingbotVLAv2Server
    from lingbotvla.data.vla_data.utils import FeatureTransform

    policy = LingbotVLAv2Server(
        str(checkpoint),
        robot_norm_path=str(norm_path),
        chunk_ret=True,
        use_bf16=False,
        use_fp32=True,
        use_compile=False,
    )
    transform = FeatureTransform(
        str(robot_config),
        policy.data_config,
        policy.config,
        policy.processor,
        chunk_size=policy.config.chunk_size,
        norm_stats_path=str(norm_path),
    )
    return LingBotVLA2Facade(
        policy, transform, args.use_length, robotwin_eef=args.robotwin_eef
    )


def main() -> None:
    """Launch an FP32 model worker for standalone or RoboTwin inference."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path", type=Path, required=True, help="Exported hf_ckpt directory"
    )
    parser.add_argument(
        "--robot-config",
        type=Path,
        help=f"FeatureTransform YAML (--robotwin-eef defaults to MODEL_PATH/{ROBOTWIN_CONFIG_RELPATH})",
    )
    parser.add_argument(
        "--robotwin-eef",
        action="store_true",
        help="Require the RoboTwin absolute EEF16 policy and three RGB views",
    )
    parser.add_argument(
        "--norm-path",
        type=Path,
        help=f"Normalization JSON (--robotwin-eef defaults to MODEL_PATH/{ROBOTWIN_NORM_RELPATH})",
    )
    parser.add_argument(
        "--qwen-path",
        type=Path,
        help="Local Qwen3-VL directory, overrides QWEN3VL_PATH",
    )
    parser.add_argument(
        "--use-length",
        type=int,
        help="Return this many steps (50 for RoboTwin EEF16, otherwise the checkpoint horizon)",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--parent-watch", action="store_true")
    args = parser.parse_args()
    if args.robotwin_eef:
        args.robot_config = (
            args.robot_config or args.model_path / ROBOTWIN_CONFIG_RELPATH
        )
        args.norm_path = args.norm_path or args.model_path / ROBOTWIN_NORM_RELPATH
    elif args.robot_config is None or args.norm_path is None:
        parser.error(
            "--robot-config and --norm-path are required without --robotwin-eef"
        )
    watcher = watch_parent_death(lambda: os._exit(0)) if args.parent_watch else None
    try:
        policy = _load_facade(args)
        from deploy.websocket_policy_server import WebsocketPolicyServer

        WebsocketPolicyServer(
            policy,
            host=args.host,
            port=args.port,
            metadata=policy.get_model_meta(),
        ).serve_forever()
    finally:
        if watcher is not None:
            watcher.close()


if __name__ == "__main__":
    main()
