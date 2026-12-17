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

"""Camera field and JPEG policies for the Franka SSH relay."""

from rpent.utils.rpc.array_wire import ArrayWire, Jpeg

VERSION = "franka-rgbd-1"


def _profile(rgb: Jpeg) -> ArrayWire:
    return ArrayWire(
        {
            ("main_images",): rgb,
            ("extra_view_images",): rgb,
            ("main_depths",): "lossless",
            ("extra_view_depths",): "lossless",
        }
    )


FULL = _profile(Jpeg(quality=95, subsampling=0))
LIVE = _profile(Jpeg(quality=85, subsampling=2, max_side=336))
