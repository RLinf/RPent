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
"""RPC server owning the local Molmo visual-grounding model.

Run manually with::

    MOLMO_CHECKPOINT_PATH=/path/to/molmo \
        .venv-molmo/bin/python -m components.models.molmo.server \
        --transport http --host 127.0.0.1 --port 8115

``rpent-install install model-molmo`` installs the core checkout editable, so
the interpreter it creates imports both ``rpent`` and ``components``.

The ``molmo.ground`` RPC selects an open-vocabulary point over HTTP or socket.
Flash uses the manipulation prompt. Geometry requests a single native point and
uses ``molmo.verify`` on the same model to check the identity of a proposed region.
``molmo.ground_surface`` locates one visible surface point using strict single-point
rules.
"""

from __future__ import annotations

import argparse
import base64
import io
import logging
import os
import re
import threading
from dataclasses import dataclass
from typing import Any, Literal

from PIL import Image

from rpent.install import require
from rpent.utils.logging import get_logger
from rpent.utils.rpc import RpcFacade

logger = get_logger("molmo_server")

PointMode = Literal["manipulation", "native", "surface"]
SURFACE_PROMPT_VERSION = "rpent.surface_point_prompt.v1"

#: Molmo2 writes ``point-id x y`` triples, optionally preceded by an image ID;
#: x and y are thousandths zero-padded to three digits.
_COORDS = re.compile(r"<(?:point|points)\b[^>]*\bcoords=[\"']([^\"']+)[\"']", re.I)
_POINT = re.compile(r"[0-9]+[ \t]+([0-9]{3,4})[ \t]+([0-9]{3,4})")
_SINGLE_POINT = re.compile(r"(?:1[ \t]+)?[0-9]+[ \t]+([0-9]{3,4})[ \t]+([0-9]{3,4})")
_SURFACE_POINT = re.compile(r"\s*([0-9]+)\s+([0-9]{1,4})\s+([0-9]{1,4})\s*")


def surface_point_prompt(query: str) -> str:
    """Wrap a localization query as a visible surface depth-measurement anchor."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("surface grounding requires a nonempty query")
    return (
        "Point to ONE visible surface point matching this localization request: "
        + query.strip()
        + " Select the requested part/region, not merely the object's visual center. "
        "The point is a depth-measurement anchor, NOT a final gripper pose or an "
        "empty-space waypoint. Do not add approach or height offsets. Do not "
        "substitute the rim, another object, or the robot for a hidden target. "
        "If the requested surface cannot be identified, return no point. "
        "Return one point only, or none. Do not claim collision safety."
    )


def _identity_prompt(query: str | None, *, isolated: bool = False) -> str:
    """Ask the same local model to identify the candidate and its context."""
    if query is None and not isolated:
        return (
            "Read the visible packaging. What product is it? Give its product name "
            "and any brand or words you can make out. Use only this image. "
            "If the product cannot be identified, answer unknown."
        )
    if query is None:
        return (
            "What object is shown on the gray background? Give its specific common name "
            "in one short noun phrase. If its identity cannot be seen, answer unknown."
        )
    if isolated:
        return (
            f"Look at the isolated object on the gray background. Can you visually identify it as {query}? "
            "Answer yes only if the visible appearance identifies the target. If it is a different "
            "object, too blurry, or ambiguous, answer no. Answer yes or no."
        )
    return (
        "The left image isolates a measured surface. The right shows the same "
        f"surface with its surroundings. Is this surface part of {query}? "
        "Use visible shape, color and context. Answer yes or no."
    )


def _parse_point(
    answer: str, *, require_single: bool = False
) -> tuple[float, float] | None:
    """Read native Molmo2 coordinates, optionally requiring one point/image."""
    coords = list(_COORDS.finditer(answer))
    if not coords or (require_single and len(coords) != 1):
        return None
    point = (
        _SINGLE_POINT.fullmatch(coords[0].group(1).strip())
        if require_single
        else _POINT.search(coords[0].group(1))
    )
    if point is None:
        return None
    x, y = float(point.group(1)), float(point.group(2))
    if not (0 <= x <= 1000 and 0 <= y <= 1000):
        return None
    return x, y


def _parse_surface_point(answer: str) -> tuple[float, float] | None:
    """Decode one single-image Molmo2 surface point, allowing 1-4 digit coords.

    Accepts ``point-id x y`` or ``1 point-id x y`` (rejecting frame IDs other
    than ``1``, multiple tags/points, non-numeric tokens, or out-of-range
    coordinates outside ``[0, 1000]``).
    """
    matches = list(_COORDS.finditer(answer))
    if len(matches) != 1:
        return None
    fields = matches[0].group(1).split()
    if len(fields) == 4:
        if fields.pop(0) != "1":
            return None
    point = _SURFACE_POINT.fullmatch(" ".join(fields))
    if point is None:
        return None
    x, y = float(point.group(2)), float(point.group(3))
    if not (0 <= x <= 1000 and 0 <= y <= 1000):
        return None
    return x, y


@dataclass
class MolmoResult:
    """Wire response carrying at most one pixel."""

    point_xy: list[float] | None = None
    answer: str | None = None
    image_size: list[int] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if v is not None}


class MolmoFacade(RpcFacade):
    """RPC server wrapping the local Molmo visual-grounding model."""

    def __init__(self, checkpoint: str) -> None:
        super().__init__()
        self._load(checkpoint)
        self._register_rpc()

    def _load(self, checkpoint: str) -> None:
        torch = require("model-molmo", "torch")
        transformers = require("model-molmo", "transformers")
        AutoModelForImageTextToText = transformers.AutoModelForImageTextToText
        AutoProcessor = transformers.AutoProcessor

        if not torch.cuda.is_available():
            raise RuntimeError("local Molmo requires a CUDA-capable GPU")
        processor = AutoProcessor.from_pretrained(
            checkpoint, trust_remote_code=True, local_files_only=True
        )
        model = (
            AutoModelForImageTextToText.from_pretrained(
                checkpoint,
                trust_remote_code=True,
                local_files_only=True,
                dtype=torch.bfloat16,
            )
            .to("cuda")
            .eval()
        )
        self._torch = torch
        self._model = model
        self._processor = processor
        self._lock = threading.Lock()

    def _register_rpc(self) -> None:
        self._rpc["molmo.ground"] = self.ground
        self._readonly_methods.add("molmo.ground")
        self._rpc["molmo.ground_surface"] = self.ground_surface
        self._readonly_methods.add("molmo.ground_surface")
        self._rpc["molmo.verify"] = self.verify
        self._readonly_methods.add("molmo.verify")

    def _ground_bytes(
        self,
        image_bytes: bytes,
        prompt: str,
        *,
        point_mode: PointMode,
    ) -> MolmoResult:
        """Run one grounding prompt against the loaded model."""
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        width, height = image.size
        answer = self._generate(image, prompt, 48)
        if point_mode == "surface":
            normalized = _parse_surface_point(answer)
            clamp_to_image = True
        else:
            clamp_to_image = point_mode == "native"
            normalized = _parse_point(answer, require_single=clamp_to_image)
        point = None
        if normalized is not None:
            x, y = normalized
            point = [x / 1000 * width, y / 1000 * height]
            if clamp_to_image:
                point = [min(width - 1, point[0]), min(height - 1, point[1])]
        return MolmoResult(point_xy=point, answer=answer, image_size=[width, height])

    def _generate(self, image, prompt, tokens, *, skip_special_tokens=False):
        inputs = self._processor.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image", "image": image},
                    ],
                }
            ],
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )
        inputs = {key: value.to(self._model.device) for key, value in inputs.items()}
        with self._lock, self._torch.inference_mode():
            generated = self._model.generate(
                **inputs,
                max_new_tokens=tokens,
                do_sample=False,
            )
        return self._processor.tokenizer.decode(
            generated[0, inputs["input_ids"].shape[1] :],
            skip_special_tokens=skip_special_tokens,
        )

    def verify(
        self, image_base64: str, query: str | None, *, isolated: bool = False
    ) -> dict[str, str]:
        """Identify a candidate with the already loaded model."""
        if query is not None and (not isinstance(query, str) or not query.strip()):
            raise ValueError("verification requires a nonempty target")
        image = Image.open(
            io.BytesIO(base64.b64decode(image_base64, validate=True))
        ).convert("RGB")
        return {
            "answer": self._generate(
                image,
                _identity_prompt(query, isolated=isolated),
                32 if query is None and not isolated else 20 if query is None else 8,
                skip_special_tokens=True,
            )
        }

    def ground_surface(self, image_base64: str, query: str) -> dict[str, Any]:
        """Locate one visible surface depth-measurement anchor using strict single-point rules."""
        return self.ground(image_base64, query, point_mode="surface")

    def ground(
        self,
        image_base64: str,
        query: str,
        *,
        point_mode: PointMode = "manipulation",
    ) -> dict[str, Any]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("ground requires a non-empty query")
        query = query.strip()
        if point_mode == "manipulation":
            prompt = (
                f"Point to {query} in this robot camera image. Choose the final "
                "safe manipulation point yourself, on visible object surface and "
                "away from edges. Return one point only."
            )
        elif point_mode == "native":
            prompt = f"Point to {query.rstrip('.')}."
        elif point_mode == "surface":
            prompt = surface_point_prompt(query)
        else:
            raise ValueError("point_mode must be manipulation, native, or surface")
        if not isinstance(image_base64, str):
            raise ValueError("image_base64 must be a string")

        image_bytes = base64.b64decode(image_base64, validate=True)
        if not image_bytes:
            raise ValueError("image_base64 is empty")
        return self._ground_bytes(image_bytes, prompt, point_mode=point_mode).to_dict()


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="RPent local Molmo server")
    parser.add_argument("--transport", choices=["socket", "http"], default="http")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8115)
    parser.add_argument(
        "--cuda-device",
        type=int,
        default=None,
        help="GPU device exposed through CUDA_VISIBLE_DEVICES.",
    )
    parser.add_argument(
        "--parent-watch",
        action="store_true",
        help="watch parent process via stdin pipe and exit when it dies",
    )
    return parser


def main() -> None:
    """Load Molmo and serve until terminated."""
    args = _build_argparser().parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")
    if args.cuda_device is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.cuda_device)
    checkpoint = os.environ.get("MOLMO_CHECKPOINT_PATH")
    if not checkpoint:
        raise RuntimeError(
            "MOLMO_CHECKPOINT_PATH is not set; export the path to the Molmo "
            "weights before starting RPent"
        )
    facade = MolmoFacade(checkpoint)
    facade.serve(
        transport=args.transport,
        host=args.host,
        port=args.port,
        parent_watch=args.parent_watch,
    )


if __name__ == "__main__":
    main()
