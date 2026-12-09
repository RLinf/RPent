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

"""User prompt for one RoboTwin run."""

TASK = """- task: {{task_name}}
- seed: {{seed}}
- task_config: {{task_config}}"""

BEGIN = "Follow the RoboTwin startup and memory read order."

WAM_TASK = "Follow the native task_language. Local memory directory: {{memory_dir}}."
WAM_BEGIN = "Inspect view_env_state(step=0) for the native task and current scene."

WORLD_MAP_TOOLS = """Use `sample_world_xyz` for a neighborhood median around
each selected pixel and `query_world_map` for valid points and bounds in a
box. Pass the recorded view and step for the image used to pick the pixels."""

RGBD_TOOLS = """Use `back_project` on a recorded head, left_wrist, or right_wrist
image. Pass its camera, step, and `image_shape` [height, width] with pixels from
that image. For a box, read `points` with their `pixel` and `xyz`.
`max_points` defaults to 32 and accepts 1–256.
Use the registered tool schemas when applying recipe examples.
For `segment`, give a text prompt or one [row, col] point with `image_shape`.
Check the returned mask overlay before using `world_xyz`."""
