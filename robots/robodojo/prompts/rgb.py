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

"""Perception instructions for calibrated RGB-only evaluation."""

PERCEPTION = """Simulator depth and world maps are unavailable in this run.
Use estimate_rgb_xyz(view, pixels, step) on saved [row,column] pixels to obtain
candidate surface coordinates in world metres and numbered matching overlays.
Views are head, left_wrist and right_wrist. Inspect the matches before acting:
a candidate is an estimate, not confirmed accuracy. Uncertain points have no
xyz. Obtain a view of the same surface and requery when needed.
For uncertain automatic matches, paired_view and paired_pixels identify the
same physical points in another view at the same step. A small ray residual
does not establish that the selected pixels correspond to the same point.

back_project and sample_world_xyz keep their pixel arguments but return RGB
estimates, not measured depth. sample_world_xyz searches at most 32 distinct
pixels per call including neighborhoods. query_world_map is unavailable;
do not infer full-region geometry from sparse points. Automatic matching
searches from 5 mm below to 200 mm above the table plane (default world Z
0.765 m); a failed search does not establish that no object is present.

segment(text_prompt, camera, step) uses SAM3 on the saved image. Cameras are
cam_head, cam_left_wrist and cam_right_wrist. Its point_rc lies in the mask;
centroid_rc may lie outside a concave mask. Use point_rc with back_project at
the returned step_idx and camera, or query estimate_rgb_xyz. A visible surface
point is not necessarily an object centre or a safe grasp point. Re-perceive
after motion. SAM3 selects pixels; it does not provide depth."""
