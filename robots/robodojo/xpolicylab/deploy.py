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

"""Official evaluator entry: execute RPent actions and retain native scoring."""

from __future__ import annotations

from typing import Any


def eval_one_episode(TASK_ENV: Any, model_client: Any) -> None:
    """Delegate the episode loop and all termination decisions to XPolicyLab."""
    from XPolicyLab.policy.demo_policy import deploy

    deploy.eval_one_episode(TASK_ENV, model_client)
