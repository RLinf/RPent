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

"""LingBot-VLA 2.0 for RoboTwin EEF16 and standalone WebSocket inference.

Use ``--am-backend lingbotvla2`` with RoboTwin. A separately launched worker
must use ``--robotwin-eef`` and the normalization statistics of its EE checkpoint.
The worker reads ``configs/robot_configs/robotwin_eef.yaml`` from the checkpoint
unless ``--robot-config`` supplies a different path.
Run ``python -m components.models.lingbotvla2.server --help`` for deployment.
From an RPent client, supply each RGB image and state vector under the
original keys advertised in ``client.model_meta``::

    from contextlib import closing
    from components.models.lingbotvla2.client import (
        LingBotVLA2Client,
        LingBotVLA2WebSocketTransport,
    )

    with closing(
        LingBotVLA2Client(LingBotVLA2WebSocketTransport(host, port))
    ) as client:
        chunks = client.predict(
            {"images": images, "state": state, "instruction": instruction}
        )
"""
