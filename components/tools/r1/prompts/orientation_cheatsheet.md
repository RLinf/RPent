Common grasp orientations (fixed-axis XYZ `orientation_rpy` in radians; general frame `+x` forward, `+y` left, `+z` up; tool `+z` approach axis, `+x` jaw closing axis):

| Grasp orientation | `orientation_rpy` (rad) | Numeric example | Tool approach (`+z`) | Jaw closing (`+x`) | Typical use |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Top-down | `[pi, 0, yaw]` | `[3.14, 0, 0]` / `[3.14, 0, 1.57]` | `[0, 0, -1]` (down) | Horizontal heading `yaw` (`0` front-back, `pi/2` left-right) | Tabletop top-down grasp (most common) |
| Forward horizontal (vertical jaws) | `[0, pi/2, 0]` | `[0, 1.57, 0]` | `[+1, 0, 0]` (forward) | `[0, 0, -1]` (vertical close) | Horizontal bars, drawer handles, plugs |
| Forward horizontal (horizontal jaws) | `[pi/2, 0, pi/2]` | `[1.57, 0, 1.57]` | `[+1, 0, 0]` (forward) | `[0, +1, 0]` (left-right close) | Side grasp of upright bottles, cans, door handles |
| 45-deg forward-down (horizontal jaws) | `[3*pi/4, 0, pi/2]` | `[2.36, 0, 1.57]` | `[+0.71, 0, -0.71]` | `[0, +1, 0]` (horizontal left-right) | Angled tabletop grasp, avoiding wrist singularities |
| 45-deg forward-down (angled jaws) | `[pi, -pi/4, 0]` | `[3.14, -0.79, 0]` | `[+0.71, 0, -0.71]` | `[+0.71, 0, +0.71]` | Angled downward grasp of thin horizontal handles |
| Horizontal left / right | `[-pi/2, 0, 0]` / `[pi/2, 0, 0]` | `[-1.57, 0, 0]` / `[1.57, 0, 0]` | `[0, +1, 0]` / `[0, -1, 0]` | `[+1, 0, 0]` (front-back close) | Lateral push or side grasp |

Fixed-axis yaw warning: because `R = Rz(yaw) @ Ry(pitch) @ Rx(roll)`, changing `yaw` rotates only the jaw heading when pointing straight down (`[pi, 0, yaw]`); for tilted or horizontal orientations (such as `[pi, -pi/4, 0]`), changing `yaw` rotates the approach axis around world `+z` as well (for example `[pi, -pi/4, pi/2]` points left-down rather than forward-down).
