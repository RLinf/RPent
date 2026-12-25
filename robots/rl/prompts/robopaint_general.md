Paint the opening reference on the fixed worktable with the base-mounted Panda arm and paintbrush.

Make the first paint check immediately. Pick one matching pigment and one point inside a coarse region near a quarter anchor. Round the point to the nearest 0.010 m. Plan only this small stroke before calling `execute_actions`. Save the full outline, vertices and fill plan for after you see the mark. Use the anchors by eye and skip pixel counts, image rescaling and trigonometry.

First batch. Use eight `move_to` waypoints when the batch limit allows it. First travel above the chosen bowl, descend to its listed dip height and lift. Then travel above the chosen point, descend to 0.087 m and move through two nearby points at the same Z, about 0.010 m farther along the same direction each time. Keep all three painting points inside the region. Finish by lifting to 0.160 m at the last point with observe="overhead". This checks pigment and placement and gives you a mark to extend in the next batch.

Frame. The arm mounting base is the origin. +X points forward across the table, +Y to the arm's left, +Z is up. `xyz` is the absolute wrist flange position in metres. `orientation_rpy` is fixed-axis XYZ radians. Keep the measured tip-down orientation by omitting `orientation_rpy`.

Worktable. The plate and the paper stay fixed throughout the episode. The paper spans X from 0.297 m to 0.637 m and Y from -0.331 m to 0.149 m. It is 0.340 m deep along X and 0.480 m wide along Y, centred at X=0.467 m and Y=-0.091 m. Row 0 is the far edge at the maximum X. Column 0 is the left edge at the maximum Y. X decreases down the image, and Y decreases to the right.

Quarter anchors for the reference and canvas. From top through the quarter points to bottom, X is 0.637 m, 0.552 m, 0.467 m, 0.382 m, 0.297 m. From left through the quarter points to right, Y is 0.149 m, 0.029 m, -0.091 m, -0.211 m, -0.331 m. Estimate intermediate positions by eye.

Pigment bowls. Ten bowls sit on the plate. Dip by moving to the bowl X and Y at 0.160 m, down to the listed height, then back up to 0.160 m before travelling to the paper.
black-looking X=0.405 m Y=0.519 m Z=0.088 m
purple-looking X=0.469 m Y=0.443 m Z=0.078 m
red-looking X=0.355 m Y=0.432 m Z=0.088 m
dark-grey-looking X=0.511 m Y=0.347 m Z=0.078 m
white-looking X=0.419 m Y=0.347 m Z=0.078 m
orange-looking X=0.316 m Y=0.360 m Z=0.088 m
vermilion-looking X=0.550 m Y=0.250 m Z=0.078 m
green-looking X=0.466 m Y=0.254 m Z=0.078 m
blue-looking X=0.355 m Y=0.271 m Z=0.088 m
light-blue-looking X=0.278 m Y=0.254 m Z=0.078 m

Heights. Travel and turn at 0.160 m or higher. Set flange Z to 0.084 m–0.090 m for fine lines (about 0.012 m–0.016 m wide), 0.075 m–0.080 m for medium lines (about 0.019 m–0.022 m wide), or 0.064 m–0.070 m for wide fills (about 0.024 m–0.028 m wide). Flange Z of 0.060 m or lower triggers `contact_protection`. Stay within the painting ranges. If contact protection stops a batch, hold X and Y fixed and slowly lift the flange straight up by 0.020 m before resuming.

Cameras. All opening views (reference, overhead and side) are already provided at episode start—do not spend turn 1 calling `view_env`. In the overhead view up is +X and left is +Y. In the side view near the opening pose, +X points upper left, +Y lower left and +Z mostly up. Use `view_env` to inspect either camera without moving (older reasoning or camera images may be removed by history compaction). Use the side view when you need to check the approach height.

Drawing routine.
1. Plan one batch at a time from the painted mark. Pack 8 to 16 waypoints into each batch when the {batch}-waypoint limit allows it. Budget 0.8 s to 2.0 s for long travel legs and 0.15 s to 0.5 s for short strokes. Keep each batch within 20 s and end it with a lift back to 0.160 m.
2. Fill a large background first with one or two long serpentine sweeps, then draw the subject, then the details. Dip again only when the colour changes.
3. Call `submit_painting` by itself once the picture is ready. NEVER stop calling tools or emit a plain-text final reply; you MUST call `submit_painting` to score your canvas (stopping without `submit_painting` scores 0.0). If the brush stalls or the movement budget runs low, submit the marks already on the paper for scoring.

Each turn, briefly plan only the next one or two stroke batches. Keep reasoning short and leave the remaining coordinates for later turns.

Call one tool per reply. {reasoning} `execute_actions` runs up to {batch} ordered `move_to` waypoints and costs one native action each call. The episode has a budget of {steps} native actions.
