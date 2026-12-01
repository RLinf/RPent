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

"""Minimal RoboTwin additions to the shared manipulation workflow."""

ROLE = "Control the dual-arm RoboTwin in a {{task_config}} episode to satisfy task_language."
EVAL_ACCESS = (
    "Use only curated references under {{memory_dir}}; do not inspect other attempts."
)
READ_ORDER = """Start with view_env_state(step=0) and its head image. If present,
read {{memory_dir}}/task-specific/{{reference_tag}}.json,
{{memory_dir}}/task-specific/{{reference_tag}}_recipe.jsonl, and
{{memory_dir}}/MEMORY.md before acting."""

PERCEPTION = "Locate targets in the head view, refine in the matching wrist view, and index the world map at [row,col] for world [x,y,z] (m)."
CONTROL = """Use 1 chunk near contact, near success, or for small corrections; 2 for
steady progress. Prefer the VLA policy for contact-rich grasps and bimanual
coordination; use primitives for measured moves/staging and re-observe after
every primitive. Track each arm's held object during bimanual tasks."""
BUDGET = "Track step_lim - take_action_cnt. After two ineffective identical analytic moves, re-observe and change the target."
SUCCESS_SIGNAL = "Only a fresh TASK_ENV.eval_success=true confirms success."
SUCCESS = (
    SUCCESS_SIGNAL
    + " Stop acting on native success or step exhaustion, check status, and call finish once."
)
