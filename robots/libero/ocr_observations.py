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

"""Read RGB artifacts saved by the LIBERO recorder."""

from PIL import Image

from components.tools.ocr.read_text_ocr import RGBFrame
from rpent.session import EnvState


class LiberoOCRFrames:
    """Supply native RGB frames without loading depth or calibration."""

    def __init__(self, state: EnvState) -> None:
        self._state = state

    def get_frame(
        self, camera: str, step: int, artifact: str | None = None
    ) -> RGBFrame:
        """Read an exact recorded artifact or try high and standard images in order."""
        if camera not in ("agentview", "wrist"):
            raise ValueError(f"Unknown OCR camera: {camera!r}. Use agentview or wrist.")
        names = (f"{camera}_high.png", f"{camera}.png")
        if artifact is not None and artifact not in names:
            raise ValueError(
                f"Crop source artifact {artifact!r} does not match camera {camera!r}."
            )
        record = self._state.get(step)
        failures = []
        for name in (artifact,) if artifact is not None else names:
            if name not in record.artifacts:
                if artifact is not None:
                    failures.append(f"{name}: not recorded")
                continue
            try:
                rgb = self._state.load(name, step=record.step_idx)
            except FileNotFoundError:
                failures.append(f"{name}: missing file")
                continue
            except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
                failures.append(f"{name}: cannot decode image")
                continue
            frame = RGBFrame(camera, record.step_idx, rgb, artifact=name)
            try:
                frame.validated_shape()
            except ValueError as exc:
                failures.append(f"{name}: {exc}")
                continue
            return frame
        detail = f" ({'; '.join(failures)})" if failures else ""
        raise LookupError(
            f"No recorded RGB frame for {camera!r} at step {record.step_idx}{detail}."
        )
