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


import numpy as np
import pytest

from rpent.utils import projection as proj


@pytest.mark.parametrize("usd", [False, True])
def test_projection_and_resize(usd):
    assert proj.map_pixel((1, 2), (3, 5), (8, 7)) == (4, 3)
    assert proj.map_box((1, 2, 3, 4), (3, 5), (8, 7)) == (2, 2, 8, 6)
    p = np.array([[0, -1, 0, 10], [1, 0, 0, 20], [0, 0, 1, 30], [0, 0, 0, 1]])
    k = [[2, 0, 1], [0, 4, 0], [0, 0, 1]]
    c2w = p @ np.diag([1, -1, -1, 1]) if usd else p
    meta = (
        {"intrinsic_matrix": k, "camera_to_world": c2w}
        if usd
        else {"intrinsic_K": k, "extrinsic_cam2world": c2w}
    )
    d = np.array([[0, np.nan, 2], [4, -1, np.inf]])
    r, c, exp = np.array([0, 1]), np.array([2, 0]), [[10, 21, 32], [9, 18, 34]]
    dense = proj.world_from_depth(d, meta)
    np.testing.assert_allclose(dense[r, c], exp)
    np.testing.assert_allclose(proj.back_project_pixels(d, r, c, meta), exp)
    assert np.isnan(dense[~(np.isfinite(d) & (d > 0))]).all()
    for dt in ("float32", np.dtype("float32")):
        f32 = proj.world_from_depth(d, meta, dtype=dt)
        assert f32.dtype == np.float32
        np.testing.assert_allclose(f32[r, c], exp, atol=1e-5)
