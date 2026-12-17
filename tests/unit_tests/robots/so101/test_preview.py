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

"""Offline tests for the live SO-101 camera window's frame composition."""

from __future__ import annotations

import os
import time

import numpy as np
import pytest

pytest.importorskip("cv2")

from robots.so101 import preview  # noqa: E402


def test_the_vla_pane_is_the_centre_crop_the_policy_receives():
    frame = np.zeros((480, 640, 3), np.uint8)
    frame[:, 80:] = 255  # only the centred 480 columns are lit

    crop = preview.crop_like_rlinf(frame, 128)

    assert crop.shape == (128, 128, 3)
    # A full-frame resize would keep the dark left margin; the centre crop does not.
    assert crop[0, 0, 0] > 200
    assert crop[0, -1, 0] > 200


def test_the_canvas_has_the_wrist_vla_and_external_panes():
    wrist = np.zeros((480, 640, 3), np.uint8)
    external = np.zeros((480, 640, 3), np.uint8)

    canvas = preview.build_canvas(wrist, external, "", rate=10.0, age=0.1)

    assert canvas.shape == (480, 640 + 256 + 640, 3)


def test_a_stale_policy_mask_is_not_shown(tmp_path):
    image = np.zeros((128, 128, 3), np.uint8)
    assert preview.read_mask_preview(tmp_path) is None

    path = tmp_path / "latest.png"
    import cv2

    cv2.imwrite(str(path), image)
    assert preview.read_mask_preview(tmp_path) is not None

    old = time.time() - 60
    os.utime(path, (old, old))
    assert preview.read_mask_preview(tmp_path, max_age=15.0) is None


def test_read_frames_takes_the_wrist_and_the_first_external_view():
    class Env:
        def get_raw_frames(self):
            return {
                "wrist_1": np.zeros((4, 5, 3), np.uint8),
                "wrist_2": np.full((4, 5, 3), 7, np.uint8),
            }

    wrist, external = preview.read_frames(Env())

    assert wrist.shape == (4, 5, 3)
    assert external is not None and external[0, 0, 0] == 7
