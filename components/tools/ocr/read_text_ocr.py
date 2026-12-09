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

"""Read text from recorded RGB frames without a geometry provider."""

import io
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Annotated, Any, Literal

from numpy.typing import NDArray
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator
from typing_extensions import Self

from rpent.tools import ToolResult, tool

Layout = Literal["block", "line", "sparse"]
Box = tuple[int, int, int, int]
_MAX_EDGE = 2048
_MAX_WORDS = 64
_MAX_TEXT_CHARS = 1500


@dataclass(frozen=True)
class RGBFrame:
    """A native RGB frame and its resolved recording identity."""

    camera: str
    step: int
    rgb: NDArray


@dataclass(frozen=True)
class OCRWord:
    """One backend word, with confidence from 0 to 1 and half-open bounds."""

    text: str
    confidence: float
    box_rc: Box
    line_id: tuple[str, ...]


class TextRegion(BaseModel):
    """A rectangle specified on a full-frame camera image or its preview."""

    model_config = ConfigDict(extra="forbid")
    image_shape: Annotated[
        list[Annotated[int, Field(strict=True, gt=0)]],
        Field(
            min_length=2,
            max_length=2,
            description="Full inspected frame shape [height, width].",
        ),
    ]
    box_rc: Annotated[
        list[Annotated[int, Field(strict=True, ge=0)]],
        Field(
            min_length=4,
            max_length=4,
            description="Half-open box [top, left, bottom, right]; bottom and right are exclusive.",
        ),
    ]

    @model_validator(mode="after")
    def check_extent(self) -> Self:
        """Reject empty or out-of-frame rectangles."""
        h, w = self.image_shape
        top, left, bottom, right = self.box_rc
        if not (top < bottom <= h and left < right <= w):
            raise ValueError(
                f"box_rc must be nonempty and within image_shape {self.image_shape}."
            )
        return self

    def native(self, height: int, width: int) -> Box:
        """Map a preview rectangle to the native RGB frame."""
        h, w = self.image_shape
        if h * width != w * height:
            raise ValueError(
                "Select a region on the full frame at its original aspect ratio."
            )
        top, left, bottom, right = self.box_rc
        return (
            top * height // h,
            left * width // w,
            (bottom * height + h - 1) // h,
            (right * width + w - 1) // w,
        )


@tool(readonly=True, exclude=("get_frame", "recognize"))
def read_text_ocr(
    camera: Annotated[str, Field(min_length=1, max_length=128)],
    step: Annotated[int, Field(ge=-1)] = -1,
    region: TextRegion | None = None,
    layout: Layout = "block",
    upscale: Annotated[int, Field(strict=True, ge=1, le=4)] = 2,
    min_confidence: Annotated[FiniteFloat, Field(ge=0, le=1)] = 0.5,
    *,
    get_frame: Callable[[str, int], RGBFrame],
    recognize: Callable[[bytes, Layout], Iterable[OCRWord]],
) -> ToolResult:
    """Read printed text and digits in a recorded RGB image.

    Returns text, per-word confidence on a 0–1 scale, and half-open word boxes
    [top,left,bottom,right] in the native full-frame image. Inspect the image
    if the transcription is incomplete or ambiguous.

    Args:
        camera: Name of the recorded camera.
        step: Recorded step, or -1 for the latest record.
        region: Optional box_rc on a full-frame image of the given image_shape.
        layout: Block for a compact label, line for a single row of text,
            or sparse for scattered labels.
        upscale: Integer image enlargement, 2 by default. Keep each processed
            edge at most 2048 pixels by selecting a smaller region if needed.
        min_confidence: Minimum confidence for a returned word, 0.5 by default.
        get_frame: Source of recorded RGB frames.
        recognize: Backend that returns words in processed-image pixel coordinates.
    """
    try:
        crop = TextRegion.model_validate(region) if region is not None else None
        view = get_frame(camera, step)
        if view.camera != camera or (step >= 0 and view.step != step):
            raise ValueError("Provider returned a different camera or step.")

        height, width = view.rgb.shape[:2]
        box = (0, 0, height, width)
        if crop is not None:
            box = crop.native(height, width)
        top, left, bottom, right = box
        size = ((right - left) * upscale, (bottom - top) * upscale)
        if max(size) > _MAX_EDGE:
            raise ValueError(
                f"Processed image exceeds {_MAX_EDGE} pixels on an edge. "
                "Select a smaller region or lower upscale."
            )
        image = Image.fromarray(view.rgb[top:bottom, left:right])
        if upscale != 1:
            image = image.resize(size, Image.Resampling.BICUBIC)
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        text, words, truncated = _read_words(
            recognize(buffer.getvalue(), layout), box, upscale, min_confidence
        )
    except (ValueError, LookupError, OSError, RuntimeError) as exc:
        return ToolResult(data={"status": "error", "error": str(exc)})

    return ToolResult(
        data={
            "status": "read" if words else "no_text",
            "camera": view.camera,
            "step": view.step,
            "image_shape": [height, width],
            "source_box_rc": list(box),
            "text": text,
            "words": words,
            "truncated": truncated,
        }
    )


def _read_words(
    records: Iterable[OCRWord], source_box: Box, scale: int, minimum: float
) -> tuple[str, list[dict[str, Any]], bool]:
    words: list[dict[str, Any]] = []
    lines: list[list[str]] = []
    current_line = None
    chars = 0
    truncated = False
    for record in records:
        word, confidence = record.text, record.confidence
        y, x, y_end, x_end = record.box_rc
        if not word or not minimum <= confidence <= 1 or y_end <= y or x_end <= x:
            continue
        top, left, bottom, right = source_box
        y0, x0 = top + max(0, y // scale), left + max(0, x // scale)
        y1 = min(bottom, top + (y_end + scale - 1) // scale)
        x1 = min(right, left + (x_end + scale - 1) // scale)
        if y1 <= y0 or x1 <= x0:
            continue

        chars += len(word) + bool(words)
        if len(words) == _MAX_WORDS or chars > _MAX_TEXT_CHARS:
            truncated = True
            break
        line = record.line_id
        if line != current_line:
            lines.append([])
            current_line = line
        lines[-1].append(word)
        words.append(
            {
                "text": word,
                "confidence": confidence,
                "box_rc": [y0, x0, y1, x1],
            }
        )
    return "\n".join(" ".join(line) for line in lines), words, truncated
