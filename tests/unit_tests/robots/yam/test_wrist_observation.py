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

import base64
import hashlib
import io
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from robots.yam.wrist_observation import inspect_wrist


@pytest.mark.parametrize("inside", [True, False])
def test_same_wrist_frame_across_roles(monkeypatch, inside):
    stream = io.BytesIO()
    Image.new("RGB", (7, 4)).save(stream, format="PNG")
    png = stream.getvalue()
    ctx = Mock()
    ctx.observer = SimpleNamespace(
        url="http://localhost/v1", model_id="qwen", api_key=None, timeout_s=1
    )
    ctx.grounder.ground.return_value = SimpleNamespace(
        found=True, point_xy=(4, 2), image_size=(7, 4)
    )
    mask = np.zeros((4, 7), dtype=bool)
    mask[2, 4] = inside
    ctx.segmenter.segment.return_value = SimpleNamespace(found=True, mask=mask)
    response = Mock()
    response.json.return_value = {"choices": [{"message": {"content": "uncertain"}}]}
    send = Mock(return_value=response)
    monkeypatch.setattr("httpx.post", send)
    result = inspect_wrist(png, "pink block", "Where is it?", ctx)
    ctx.grounder.ground.assert_called_once_with(png, "pink block")
    ctx.segmenter.segment.assert_called_once_with(
        png, point_xy=(4, 2), text_prompt="pink block"
    )
    payload = send.call_args.kwargs["json"]["messages"][0]["content"]
    assert base64.b64decode(payload[1]["image_url"]["url"].split(",")[1]) == png
    assert result["sha256"] == hashlib.sha256(png).hexdigest()
    assert result["point_xy"] == ([4, 2] if inside else None)
    assert result["observation"] == "uncertain"
