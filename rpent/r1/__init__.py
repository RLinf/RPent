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

"""R1 session protocol. Importing this package does not load a simulator."""

import argparse
import json
from collections.abc import Callable
from functools import partial
from importlib import import_module


def task_json(value: str) -> dict:
    """Parse the same episode task for a local robot or a remote simulator."""
    try:
        result = json.loads(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Expected a JSON object describing the episode"
        ) from exc
    if not isinstance(result, dict) or not result:
        raise argparse.ArgumentTypeError("Expected a nonempty JSON object")
    return result


def _open_episode(package: str, *args, **kwargs):
    return import_module(".r1", package).open_episode(*args, **kwargs)


def episode_provider(package: str) -> Callable:
    """Defer an opted-in robot's R1 imports until an episode actually opens."""
    return partial(_open_episode, package)
