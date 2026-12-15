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

"""MetaWorld user prompt."""

USER_CORE = """Task: {{instruction}}
Seed: {{seed}}. Action budget: {{max_episode_steps}} simulation steps.
Use view_env_state to inspect the scene, then execute the task."""

USER_CODE = """Task: {{instruction}}
Seed: {{seed}}. Action budget: {{max_episode_steps}} simulation steps.
Use `robo.view_env_state(step=-1)` to inspect the scene, then execute the task."""

USER = f"{USER_CORE}\nMemory directory: {{{{memory_dir}}}}."
