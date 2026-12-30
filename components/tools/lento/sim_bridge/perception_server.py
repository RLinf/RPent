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

"""Standalone RUAInfer perception RPC gateway with mandatory Molmo2-8B self-tests.

Startup self-tests prevent two silent failure modes on external RGB-D benchmarks:
1. ``Molmo2-8B`` Grounder:
   - Applies official ``max_crops=6`` overlay and loads ``AutoProcessor`` with all
     ``Molmo2Processor.optional_attributes`` intact (preserving ``image_use_col_tokens``
     and ``use_single_crop_start_token``).
   - Verifies ``img_col`` (token 151939) == 23 and ``low_res_start`` (token 151940) == 1
     on a 512x512 image, and requires < 5.0 px localization error on two synthetic
     512x512 color-square benchmarks before serving requests.
2. ``FastSAM-x + SigLIP2`` Segmenter:
   - Enforces all official filtering parameters from ``RUAInfer``
     ``configs/lento/h100_8gpu.yaml`` (``include_unknown=False``,
     ``max_regions_per_frame=12``, ``max_mask_area_ratio=0.35``,
     ``mask_nms_iou=0.70``, ``label_policy="margin"``, ``reject_margin=0.02``,
     allowed object categories, and 7 background/arm negative prompts).
"""

from __future__ import annotations

import argparse
import math
import os
import signal
import sys
import time
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from rpent.utils.logging import get_logger

logger = get_logger(__name__)

OFFICIAL_FASTSEG_ALLOWED_CATEGORIES = [
    "bowl",
    "plate",
    "mug",
    "cup",
    "bottle",
    "can",
    "box",
    "basket",
    "unknown",
]

OFFICIAL_FASTSEG_NEGATIVE_PROMPTS = [
    "a photo of a robot arm.",
    "a photo of a robot gripper.",
    "a photo of an empty background.",
    "a photo of a flat table or counter surface.",
    "a photo of a wall or floor.",
    "a photo of a wooden cabinet or drawer.",
    "a close-up of printed text or a label.",
]


def _load_and_verify_molmo(adapter: Any, model_path: str, device: str) -> None:
    """Load Molmo2-8B with intact 2D column tokens and assert <5 px self-test error."""
    import torch
    from ruainfer.models.molmo.prompts import grounding_prompt
    from ruainfer.models.molmo.vllm_backend import prepare_max_crops_overlay
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if not torch.cuda.is_available():
        raise RuntimeError("Molmo2-8B Grounder requires a CUDA-capable GPU")

    checkpoint = prepare_max_crops_overlay(model_path, 6)
    processor = AutoProcessor.from_pretrained(
        checkpoint,
        trust_remote_code=True,
        local_files_only=True,
    )
    if getattr(processor, "image_use_col_tokens", None) is not True:
        raise RuntimeError(
            "Molmo2Processor.image_use_col_tokens must be True, got "
            f"{getattr(processor, 'image_use_col_tokens', None)!r}"
        )
    if getattr(processor, "use_single_crop_start_token", None) is not True:
        raise RuntimeError(
            "Molmo2Processor.use_single_crop_start_token must be True, got "
            f"{getattr(processor, 'use_single_crop_start_token', None)!r}"
        )

    im_green = Image.new("RGB", (512, 512), (0, 0, 0))
    ImageDraw.Draw(im_green).rectangle([350, 100, 410, 160], fill=(0, 255, 0))
    im_red = Image.new("RGB", (512, 512), (0, 0, 0))
    ImageDraw.Draw(im_red).rectangle([100, 200, 160, 260], fill=(255, 0, 0))

    tok_check = processor.apply_chat_template(
        [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": grounding_prompt(
                            "the center of the green square", mode="surface"
                        ),
                    },
                    {"type": "image", "image": im_green},
                ],
            }
        ],
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )
    ids = tok_check["input_ids"][0].tolist()
    n_img_col = ids.count(151939)
    n_low_res_start = ids.count(151940)
    if n_img_col != 23 or n_low_res_start != 1:
        raise RuntimeError(
            f"Molmo2-8B 2D token structure corrupted: img_col(151939)={n_img_col} "
            f"(expected 23), low_res_start(151940)={n_low_res_start} (expected 1)"
        )

    model = (
        AutoModelForImageTextToText.from_pretrained(
            checkpoint,
            trust_remote_code=True,
            local_files_only=True,
            dtype=torch.bfloat16,
        )
        .to(device)
        .eval()
    )
    adapter._processor = processor
    adapter._model = model
    adapter._torch = torch
    adapter._loaded = True

    checks = [
        (
            "green_sq",
            np.asarray(im_green, dtype=np.uint8),
            "the exact center of the bright green square",
            (380.0, 130.0),
        ),
        (
            "red_sq",
            np.asarray(im_red, dtype=np.uint8),
            "the exact center of the bright red square",
            (130.0, 230.0),
        ),
    ]
    diag = []
    for name, arr, query, (gx, gy) in checks:
        out = adapter.ground(arr, query, mode="surface")
        if not out.get("found") or out.get("point_xy") is None:
            raise RuntimeError(f"Molmo2-8B self-test {name} returned not found: {out}")
        px, py = float(out["point_xy"][0]), float(out["point_xy"][1])
        err = math.hypot(px - gx, py - gy)
        diag.append(f"{name}=({px:.1f},{py:.1f}|err={err:.2f}px)")
        if err >= 5.0:
            raise RuntimeError(
                f"Molmo2-8B self-test {name} exceeded 5 px gate: "
                f"pred=({px:.2f},{py:.2f}) vs gt=({gx},{gy}), err={err:.2f}px"
            )
    logger.info(
        "MOLMO_SELFTEST_OK img_col=%d low_res_start=%d %s",
        n_img_col,
        n_low_res_start,
        " ".join(diag),
    )


def main(argv: list[str] | None = None) -> None:
    """Start the RUAInfer grounder or segmenter HTTP RPC gateway."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--role", choices=["grounder", "segmenter"], required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument(
        "--model-path",
        default=os.environ.get("RPENT_MOLMO_MODEL_PATH", "Molmo2-8B"),
    )
    ap.add_argument(
        "--fastsam-path",
        default=os.environ.get("RPENT_FASTSAM_MODEL_PATH", "FastSAM-x.pt"),
    )
    ap.add_argument(
        "--siglip-path",
        default=os.environ.get("RPENT_SIGLIP2_MODEL_PATH", "siglip2-base-patch16-224"),
    )
    ap.add_argument("--ruainfer-repo", default=os.environ.get("RUAINFER_REPO", ""))
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args(argv)

    if args.ruainfer_repo and args.ruainfer_repo not in sys.path:
        sys.path.insert(0, args.ruainfer_repo)

    from ruainfer.core.config import ModelConfig
    from ruainfer.core.roles import ModelRole
    from ruainfer.gateways.grounder import GrounderGateway
    from ruainfer.gateways.segmenter import SegmenterGateway
    from ruainfer.models.fast_perception.adapter import FastPerceptionAdapter
    from ruainfer.models.molmo.adapter import MolmoAdapter

    t0 = time.time()
    if args.role == "grounder":
        cfg = ModelConfig(
            role=ModelRole.GROUNDER,
            adapter="molmo",
            model_id=args.model_path,
            engine="pytorch",
            host=args.host,
            port=args.port,
            engine_args={
                "device": args.device,
                "dtype": "bfloat16",
                "max_crops": 6,
                "local_files_only": True,
            },
        )
        adapter = MolmoAdapter(cfg)
        _load_and_verify_molmo(adapter, args.model_path, args.device)
        gw = GrounderGateway(adapter, host=args.host, port=args.port)
    else:
        cfg = ModelConfig(
            role=ModelRole.SEGMENTER,
            adapter="fast_perception",
            model_id=args.fastsam_path,
            engine="pytorch",
            host=args.host,
            port=args.port,
            engine_args={
                "device": args.device,
                "detector_checkpoint": args.fastsam_path,
                "matcher_checkpoint": args.siglip_path,
                "detector_dtype": "fp16",
                "prompt_mode": "sam3_replace",
                "include_unknown": False,
                "max_regions_per_frame": 12,
                "max_mask_area_ratio": 0.35,
                "mask_nms_iou": 0.70,
                "label_policy": "margin",
                "reject_margin": 0.02,
                "allowed_categories": OFFICIAL_FASTSEG_ALLOWED_CATEGORIES,
                "negative_prompts": OFFICIAL_FASTSEG_NEGATIVE_PROMPTS,
                "fastsam_cudagraph": True,
                "siglip_cudagraph": True,
            },
        )
        seg_adapter = FastPerceptionAdapter(cfg)
        seg_adapter.load()
        desc = seg_adapter.describe()
        if (
            desc.get("include_unknown") is not False
            or desc.get("max_regions_per_frame") != 12
            or desc.get("label_policy") != "margin"
        ):
            raise RuntimeError(
                f"FastPerceptionAdapter filter configuration mismatch: {desc}"
            )
        logger.info("FASTSEG_CONFIG_OK %s", desc)
        gw = SegmenterGateway(seg_adapter, host=args.host, port=args.port)

    gw.start()
    logger.info(
        "RUAINFER_PERCEPTION_READY role=%s url=%s load_s=%.2f",
        args.role,
        gw.url,
        time.time() - t0,
    )

    stop = False

    def _handle(*_: object) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, _handle)
    signal.signal(signal.SIGINT, _handle)
    try:
        while not stop:
            time.sleep(0.5)
    finally:
        gw.stop()


if __name__ == "__main__":
    main()
