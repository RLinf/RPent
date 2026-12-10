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

"""Read-only model observation of a saved YAM wrist exposure."""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rpent.inference import InferenceContext


def inspect_wrist(
    png: bytes, target: str, question: str, context: InferenceContext
) -> dict:
    """Ground and segment the target, and ask the configured observer about the same PNG."""
    import httpx
    from PIL import Image

    with Image.open(io.BytesIO(png)) as image:
        if image.format != "PNG":
            raise ValueError("expected a wrist PNG")
        image.verify()
        width, height = image.size
    grounder, segmenter, observer = (
        context.grounder,
        context.segmenter,
        context.observer,
    )
    if not (grounder and segmenter and observer and observer.url and observer.model_id):
        raise ValueError(
            "configure grounder, segmenter and observer endpoints and an observer model"
        )
    point = grounder.ground(png, target)
    result = {"sha256": hashlib.sha256(png).hexdigest(), "point_xy": None, "mask": None}
    if point.found and point.point_xy is not None:
        x, y = point.point_xy
        if not (0 <= x < width and 0 <= y < height):
            raise ValueError("grounder returned a point outside the wrist image")
        region = segmenter.segment(png, point_xy=(x, y), text_prompt=target)
        if region.found and region.mask is not None:
            if region.mask.shape != (height, width):
                raise ValueError("segmenter mask does not match wrist image dimensions")
            if region.mask[int(y), int(x)]:
                result.update(point_xy=[x, y], mask=region.mask)
    image_url = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
    headers = (
        {"Authorization": f"Bearer {observer.api_key}"} if observer.api_key else {}
    )
    response = httpx.post(
        observer.url.rstrip("/") + "/chat/completions",
        headers=headers,
        json={
            "model": observer.model_id,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": question},
                        {"type": "image_url", "image_url": {"url": image_url}},
                    ],
                }
            ],
        },
        timeout=observer.timeout_s or 60,
    )
    response.raise_for_status()
    answer = response.json()["choices"][0]["message"]["content"]
    if not answer or not answer.strip():
        raise ValueError("observer returned an empty answer")
    return {**result, "observation": answer}


def main() -> None:
    """Inspect a wrist PNG using the existing inference-role configuration."""
    from rpent.cli.inference import add_inference_cli_args
    from rpent.inference import InferenceConfig, build_inference_context

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("target")
    parser.add_argument("question")
    add_inference_cli_args(parser, include_observer_credentials=True)
    args = parser.parse_args()
    with closing(build_inference_context(InferenceConfig.from_args(args))) as context:
        result = inspect_wrist(
            args.image.read_bytes(), args.target, args.question, context
        )
    mask = result.pop("mask")
    print(
        json.dumps(
            {**result, "mask_pixels": int(mask.sum()) if mask is not None else None}
        )
    )


if __name__ == "__main__":
    main()
