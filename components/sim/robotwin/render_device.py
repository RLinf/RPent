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

"""Pin every SAPIEN scene owned by this simulator process to one render GPU."""

from typing import Any


def configure_render_device(device: str | None) -> None:
    """Bind this server's SAPIEN renderer before constructing any scenes."""
    if device is None:
        return
    if (
        not isinstance(device, str)
        or not device.startswith("cuda:")
        or not device[5:].isdigit()
    ):
        raise ValueError("explicit cuda:N SAPIEN rendering device required")
    import sapien
    from sapien.wrapper.engine import Engine

    # SAPIEN 3's compatibility Engine ignores SapienRenderer(device=...).
    # Preserve its exact CPU PhysX construction/configuration and select only
    # the rendering system. This service owns a single simulator process.
    def create_scene(self: Any, config: Any = None) -> Any:
        if config is not None:
            sapien.physx.set_scene_config(config)
        return sapien.Scene(
            [sapien.physx.PhysxCpuSystem(), sapien.render.RenderSystem(device)]
        )

    Engine.create_scene = create_scene
