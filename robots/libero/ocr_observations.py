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

from components.tools.ocr.read_text_ocr import RGBFrame
from rpent.session import EnvState


class LiberoOCRFrames:
    """Supply native RGB frames without loading depth or calibration."""

    def __init__(self, state: EnvState) -> None:
        self._state = state

    def get_frame(self, camera: str, step: int) -> RGBFrame:
        """Read the high-resolution or ordinary image from the same step."""
        if camera not in ("agentview", "wrist"):
            raise ValueError(f"Unknown OCR camera: {camera!r}. Use agentview or wrist.")
        record = self._state.get(step)
        for name in (f"{camera}_high.png", f"{camera}.png"):
            if name not in record.artifacts:
                continue
            try:
                rgb = self._state.load(name, step=record.step_idx)
            except FileNotFoundError:
                continue
            return RGBFrame(camera, record.step_idx, rgb)
        raise LookupError(
            f"No recorded RGB frame for {camera!r} at step {record.step_idx}."
        )
