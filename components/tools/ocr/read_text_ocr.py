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
    artifact: str | None = None

    def validated_shape(self) -> tuple[int, int]:
        """Return height and width after checking the RGB image format."""
        if (
            self.rgb.ndim != 3
            or self.rgb.shape[2] != 3
            or self.rgb.dtype.name != "uint8"
            or not self.rgb.size
        ):
            raise ValueError("Expected a nonempty 8-bit RGB frame with three channels.")
        h, w, _ = self.rgb.shape
        return h, w


@dataclass(frozen=True)
class OCRWord:
    """One backend word, with confidence from 0 to 1 and half-open bounds."""

    text: str
    confidence: float
    box_rc: Box
    line_id: tuple[str, ...]


class ImageBox(BaseModel):
    """A half-open rectangle on the image of the stated size."""

    model_config = ConfigDict(extra="forbid")
    image_shape: Annotated[
        list[Annotated[int, Field(strict=True, gt=0)]],
        Field(
            min_length=2,
            max_length=2,
            description="Inspected image shape [height, width].",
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


class CropSource(ImageBox):
    """Native full-frame bounds and recording identity of the inspected crop."""

    camera: Annotated[str, Field(min_length=1, max_length=128)]
    step: Annotated[int, Field(strict=True, ge=0)]
    artifact: Annotated[str, Field(min_length=1, max_length=128)]


class TextRegion(ImageBox):
    """A full-frame selection or a selection within an identified crop."""

    source_crop: Annotated[
        CropSource | None,
        Field(
            description="Native source metadata for a resized crop, not a full-frame preview."
        ),
    ] = None

    def native(self, frame: RGBFrame, height: int, width: int) -> Box:
        """Map the selection to the verified recorded frame."""
        h, w = self.image_shape
        source = self.source_crop
        if source is None:
            if h * width != w * height:
                raise ValueError(
                    "Select a region on the full frame at its original aspect ratio."
                )
            y, x, end_y, end_x = 0, 0, height, width
        else:
            if (source.camera, source.step, source.artifact) != (
                frame.camera,
                frame.step,
                frame.artifact,
            ) or source.image_shape != [height, width]:
                raise ValueError(
                    "Crop source does not match the recorded camera, step, artifact, "
                    "or full-frame shape. Inspect the recorded frame again."
                )
            y, x, end_y, end_x = source.box_rc
        span_h, span_w = end_y - y, end_x - x
        top, left, bottom, right = self.box_rc
        return (
            y + top * span_h // h,
            x + left * span_w // w,
            y + (bottom * span_h + h - 1) // h,
            x + (right * span_w + w - 1) // w,
        )


@tool(
    readonly=True,
    exclude=("get_frame", "get_source_frame", "recognize", "check_cancelled"),
)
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
    get_source_frame: Callable[[str, int, str], RGBFrame] | None = None,
    check_cancelled: Callable[[], None] | None = None,
) -> ToolResult:
    """Read printed text and digits in a recorded RGB image.

    Returns text, per-word confidence on a 0–1 scale, and half-open word boxes
    [top,left,bottom,right] in the native full-frame image. Verify uncertain
    readings and critical values against the recorded image. Confidence is a
    backend score, not a probability of correctness.

    Args:
        camera: Name of the recorded camera.
        step: Recorded step, or -1 for the latest record.
        region: Box on a full-frame preview, or within a crop with source_crop metadata.
        layout: Block for a compact label, line for a single row of text,
            or sparse for scattered labels.
        upscale: Integer image enlargement, 2 by default. Keep each processed
            edge at most 2048 pixels by selecting a smaller region if needed.
        min_confidence: Minimum confidence for a returned word, 0.5 by default.
        get_frame: Source of recorded RGB frames.
        get_source_frame: Exact recorded artifact loader, if supported by the robot.
        recognize: Backend that returns words in processed-image pixel coordinates.
        check_cancelled: Session cancellation check before and after OCR.
    """
    if check_cancelled is not None:
        check_cancelled()
    try:
        crop = TextRegion.model_validate(region) if region is not None else None
        source = crop.source_crop if crop is not None else None
        if source is not None and (
            source.camera != camera or (step >= 0 and source.step != step)
        ):
            raise ValueError("Crop source does not match the requested camera or step.")
        if source is not None and get_source_frame is not None:
            view = get_source_frame(camera, step, source.artifact)
        else:
            view = get_frame(camera, step)
        if view.camera != camera or (step >= 0 and view.step != step):
            raise ValueError("Provider returned a different camera or step.")

        height, width = view.validated_shape()
        box = (0, 0, height, width)
        if crop is not None:
            box = crop.native(view, height, width)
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
    except (ValueError, LookupError, OSError) as exc:
        return ToolResult(data={"status": "error", "error": str(exc)})

    if check_cancelled is not None:
        check_cancelled()
    try:
        text, words, truncated, reason = _read_words(
            recognize(buffer.getvalue(), layout), box, upscale, min_confidence
        )
    except (ValueError, OSError, RuntimeError) as exc:
        if check_cancelled is not None:
            check_cancelled()
        return ToolResult(data={"status": "error", "error": str(exc)})
    if check_cancelled is not None:
        check_cancelled()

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
            **({"frame_artifact": view.artifact} if view.artifact is not None else {}),
            **({"reason": reason} if not words else {}),
        }
    )


def _read_words(
    records: Iterable[OCRWord], source_box: Box, scale: int, minimum: float
) -> tuple[str, list[dict[str, Any]], bool, str]:
    words: list[dict[str, Any]] = []
    lines: list[list[str]] = []
    current_line = None
    chars = 0
    truncated = False
    saw_records = below_threshold = False
    for record in records:
        saw_records = True
        word, confidence = record.text, record.confidence
        y, x, y_end, x_end = record.box_rc
        if not word.strip() or not 0 <= confidence <= 1 or y_end <= y or x_end <= x:
            continue
        top, left, bottom, right = source_box
        y0, x0 = top + max(0, y // scale), left + max(0, x // scale)
        y1 = min(bottom, top + (y_end + scale - 1) // scale)
        x1 = min(right, left + (x_end + scale - 1) // scale)
        if y1 <= y0 or x1 <= x0:
            continue

        if confidence < minimum:
            below_threshold = True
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
    reason = "no_words"
    if truncated:
        reason = "output_limit"
    elif below_threshold:
        reason = "below_threshold"
    elif saw_records:
        reason = "invalid_words"
    return "\n".join(" ".join(line) for line in lines), words, truncated, reason
