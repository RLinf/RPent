# Tools

Installable tool components live in `components/tools/<name>/`. Each component
has its own `component.toml` and owns its implementation and input contract.

- A process tool such as `flywheel/` provides a CLI that runs outside a robot
  or model environment.
- A tool capability provides functionality that multiple robots share.
  It can expose tools that robots register directly, as in `rgbd/`, or provide
  controllers that robots call from their own tool handlers, as in `move_to/`.

A capability may depend on core contracts and on the model components' client
modules, but must not import `robots.*`, `components/sim`, or another tool; the
robot-specific part belongs under `robots/<robot>/` as an adapter or callback. A
robot slice installs a tool by naming it in its `requires`, or
`rpent-install install tool-<name>` puts it in an environment of its own.

`rgbd/` is the generic RGB-D perception capability: it back-projects a pixel to
a world position, segments an object, and measures target parts from recorded
camera views, over the `GeometryObservation` contract that each robot adapts.

`move_to/` provides two pure-NumPy controllers for end-effector positioning.
Each robot's `move_to` handler calls `servo_move_to` or `planned_move_to`
with robot-specific callbacks. `orientation.py` provides quaternion and
yaw helpers.

Add another tool here only when it has an independent consumer; a capability one
robot needs stays in that slice.
