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

"""RPent RPC adapter for the official RoboDojo VPP2 history8 policy."""

from __future__ import annotations

import argparse
import contextlib
import inspect
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from rpent.components.models.facade import BaseVLAFacade
from rpent.utils.logging import get_logger

logger = get_logger("vpp2_server")

_FULL_RESIDENT_MIN_VRAM_BYTES = 60 * 1024**3
_OFFLOAD_MODES = ("auto", "cpu", "none")


def model_paths(model_path: str | Path | None) -> dict[str, Path]:
    """Resolve one resource root, retaining the official weight directory layout."""
    if not model_path:
        raise ValueError("Set --am-checkpoint / VPP2_MODEL_PATH or --am-endpoint")
    root = Path(model_path).expanduser().resolve()
    bundle = root / "checkpoints" / "joint2b_s100000"
    paths = {
        "policy_dir": root / "policy" / "src",
        "checkpoint_path": bundle / "action.pt",
        "video_checkpoint_path": bundle / "video.pt",
        "dataset_stats_path": bundle / "dataset_stats.json",
        "wan_model_dir": root / "checkpoints" / "Wan2.1-I2V-14B-480P",
    }
    for path in (*paths.values(), paths["policy_dir"] / "vpp2" / "policy.py"):
        if not path.exists():
            raise FileNotFoundError(f"VPP2 resource missing: {path}")
    return paths


class VPP2Facade(BaseVLAFacade):
    """Share weights, not episode caches; each request owns its history and seed."""

    def __init__(self, policy):
        self._policy = policy
        super().__init__()

    def predict(self, obs: dict, options=None) -> np.ndarray:
        """Use official preprocessing and inference under the RPC write lock."""
        import torch
        from vpp2.data import DEFAULT_PROMPT
        from vpp2.policy import _normalized_to_uint8, _uint8_to_normalized

        if options is not None:
            raise ValueError("VPP2 predict does not accept options")
        instruction = obs["instruction"]
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("instruction must be a nonempty subtask string")
        index = obs["inference_index"]
        if type(index) is not int or index < 0:
            raise ValueError("inference_index must be a nonnegative integer")
        state = np.asarray(obs["state"], dtype=np.float32)
        if state.shape != (16,) or not np.isfinite(state).all():
            raise ValueError("state must be finite EE16 proprioception")
        history = obs["history"]
        if len(history) != 9:
            raise ValueError("history must contain the anchor and eight sampled frames")
        policy = self._policy
        frames = []
        for views in history:
            if len(views) != 3:
                raise ValueError("each history frame requires head, left and right RGB")
            images = {}
            for name, rgb in zip(("head_camera", "left_camera", "right_camera"), views):
                rgb = np.asarray(rgb)
                if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
                    raise ValueError("history images must be uint8 HWC RGB")
                images[name] = {"rgb": rgb}
            image = policy._compose_observation_image({"observation": images})
            frames.append(_normalized_to_uint8(image))
        # Official history passes through CPU uint8, but the latest image does not.
        condition = _uint8_to_normalized(frames).unsqueeze(0).to(image)
        seed = policy.base_seed + index
        with torch.no_grad():
            prediction = policy.model.infer_action(
                prompt=DEFAULT_PROMPT.format(task=instruction),
                input_image=image,
                action_horizon=policy.action_horizon,
                proprio=policy._normalize_state(state),
                condition_video=condition.contiguous(),
                negative_prompt=policy.negative_prompt,
                text_cfg_scale=policy.text_cfg_scale,
                num_inference_steps=policy.num_inference_steps,
                sigma_shift=policy.sigma_shift,
                seed=seed,
                video_seed=seed + policy.video_seed_offset,
                rand_device=policy.rand_device,
                tiled=policy.tiled,
                num_video_frames=policy.num_video_frames,
                return_one_step_video=False,
                return_full_video=False,
                full_video_num_inference_steps=None,
            )
        return policy._denormalize_action(prediction["action"])[0]


def _should_cpu_offload(
    mode: str, *, cuda_available: bool, total_vram_bytes: int
) -> bool:
    """Decide whether to load VPP2 with CPU offload based on mode and GPU VRAM."""
    if mode not in _OFFLOAD_MODES:
        raise ValueError(
            f"Unsupported VPP2 offload mode: {mode!r} (expected {_OFFLOAD_MODES})"
        )
    if mode == "none":
        return False
    if mode == "cpu":
        return cuda_available
    return cuda_available and total_vram_bytes < _FULL_RESIDENT_MIN_VRAM_BYTES


@contextlib.contextmanager
def _meta_init_vpp2_loader():
    """Initialize large VPP2 backbones on the meta device to avoid redundant CPU allocation."""
    try:
        import vpp2.models.wan21_14b.helpers.loader as vpp2_loader
        from accelerate import init_empty_weights
    except ImportError:
        yield
        return

    orig_dit = vpp2_loader.WanVideoDiT
    orig_text = vpp2_loader.WanTextEncoder
    orig_clip = vpp2_loader.WanImageEncoderCLIP

    class _MetaWanVideoDiT(orig_dit):
        def __init__(self, *args, **kwargs):
            with init_empty_weights():
                super().__init__(*args, **kwargs)

    _MetaWanVideoDiT.__init__.__signature__ = inspect.signature(orig_dit.__init__)

    def _meta_text(*args, **kwargs):
        with init_empty_weights():
            return orig_text(*args, **kwargs)

    def _meta_clip(*args, **kwargs):
        with init_empty_weights():
            return orig_clip(*args, **kwargs)

    vpp2_loader.WanVideoDiT = _MetaWanVideoDiT
    vpp2_loader.WanTextEncoder = _meta_text
    vpp2_loader.WanImageEncoderCLIP = _meta_clip
    try:
        yield
    finally:
        vpp2_loader.WanVideoDiT = orig_dit
        vpp2_loader.WanTextEncoder = orig_text
        vpp2_loader.WanImageEncoderCLIP = orig_clip


def _configure_cpu_offload(model, exec_dev) -> None:
    """Attach accelerate AlignDevicesHook offloading so VPP2 fits on <=24 GiB GPUs."""
    import torch
    from accelerate.hooks import AlignDevicesHook, add_hook_to_module

    model.device = exec_dev
    model.vae.eval().requires_grad_(False).to(device=exec_dev, dtype=torch.float32)
    if model.proprio_encoder is not None:
        model.proprio_encoder.to(device=exec_dev, dtype=model.torch_dtype)
    model.action_expert.to(device=exec_dev, dtype=model.torch_dtype)

    for name, child in model.video_expert.named_children():
        if name != "blocks":
            child.to(device=exec_dev, dtype=model.torch_dtype)
    for name, buf in model.video_expert.named_buffers(recurse=False):
        setattr(model.video_expert, name, buf.to(device=exec_dev))
    if hasattr(model.video_expert, "freqs") and isinstance(
        model.video_expert.freqs, torch.Tensor
    ):
        model.video_expert.freqs = model.video_expert.freqs.to(device=exec_dev)
    if hasattr(model.action_expert, "freqs") and isinstance(
        model.action_expert.freqs, torch.Tensor
    ):
        model.action_expert.freqs = model.action_expert.freqs.to(device=exec_dev)

    if model.text_encoder is not None:
        add_hook_to_module(
            model.text_encoder,
            AlignDevicesHook(
                execution_device=exec_dev,
                offload=True,
                io_same_device=True,
                place_submodules=True,
            ),
        )
    if model.clip_encoder is not None:
        model.clip_encoder.eval().requires_grad_(False).to(dtype=torch.float16)
        add_hook_to_module(
            model.clip_encoder,
            AlignDevicesHook(
                execution_device=exec_dev,
                offload=True,
                io_same_device=True,
                place_submodules=True,
            ),
        )

    block_hooks = {}
    for block in model.video_expert.blocks:
        hook = AlignDevicesHook(
            execution_device=exec_dev,
            offload=True,
            io_same_device=False,
            place_submodules=True,
        )
        add_hook_to_module(block, hook)
        block_hooks[id(block)] = hook

    # Avoid calling .to() on offloaded meta tensors inside VPP2's auxiliary helper.
    model._restore_auxiliary_component_dtypes = lambda: None

    orig_prefill = model.mot.prefill_video_cache

    def _offloaded_prefill_video_cache(*p_args, **p_kwargs):
        orig_build = model.mot._build_expert_attention_io
        orig_post = model.mot._apply_post_with_optional_checkpoint
        active = {}

        def _wrapped_build(expert, block, *b_args, **b_kwargs):
            hook = block_hooks.get(id(block))
            if expert is model.video_expert and hook is not None:
                hook.pre_forward(block)
                active[block] = hook
            return orig_build(expert, block, *b_args, **b_kwargs)

        def _wrapped_post(*post_args, **post_kwargs):
            block = post_kwargs["block"] if "block" in post_kwargs else post_args[0]
            try:
                return orig_post(*post_args, **post_kwargs)
            finally:
                hook = active.pop(block, None)
                if hook is not None:
                    hook.post_forward(block, None)

        model.mot._build_expert_attention_io = _wrapped_build
        model.mot._apply_post_with_optional_checkpoint = _wrapped_post
        try:
            return orig_prefill(*p_args, **p_kwargs)
        finally:
            model.mot._build_expert_attention_io = orig_build
            model.mot._apply_post_with_optional_checkpoint = orig_post
            for block, hook in active.items():
                hook.post_forward(block, None)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    model.mot.prefill_video_cache = _offloaded_prefill_video_cache


def _load_policy(paths: dict[str, Path], offload: str = "auto"):
    """Load the official VPP2 policy, using meta-init + CPU offload on <60 GiB GPUs."""
    import torch
    from vpp2.policy import get_model

    cuda_available = torch.cuda.is_available()
    total_vram = (
        int(torch.cuda.get_device_properties(0).total_memory) if cuda_available else 0
    )
    use_offload = _should_cpu_offload(
        offload, cuda_available=cuda_available, total_vram_bytes=total_vram
    )
    model_args = {key: str(value) for key, value in paths.items()}
    if use_offload:
        try:
            import accelerate.hooks  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "VPP2 CPU offload requires 'accelerate' in the VPP2 environment; "
                "install accelerate or pass --offload none"
            ) from exc
        model_args["device"] = "cpu"

    t0 = time.monotonic()
    loader_ctx = _meta_init_vpp2_loader() if use_offload else contextlib.nullcontext()
    with loader_ctx:
        policy = get_model(model_args)
    if use_offload:
        _configure_cpu_offload(policy.model, torch.device("cuda:0"))
    logger.info(
        "loaded policy in %.1fs (offload=%s, vram=%.1f GiB)",
        time.monotonic() - t0,
        "cpu" if use_offload else "none",
        total_vram / (1024**3),
    )
    return policy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--parent-watch", action="store_true")
    parser.add_argument(
        "--offload",
        choices=_OFFLOAD_MODES,
        default=os.environ.get("RPENT_VPP2_OFFLOAD", "auto").strip().lower() or "auto",
        help="GPU memory offload policy: auto (<60 GiB -> cpu), cpu, or none.",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")
    paths = model_paths(args.model_path)
    sys.path.insert(0, str(paths.pop("policy_dir")))
    policy = _load_policy(paths, offload=args.offload)
    VPP2Facade(policy).serve(
        transport="socket",
        host=args.host,
        port=args.port,
        parent_watch=args.parent_watch,
    )


if __name__ == "__main__":
    main()
