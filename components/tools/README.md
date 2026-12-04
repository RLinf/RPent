# Tools

Each installable tool has a `component.toml` under `components/tools/<name>/`.

- A process tool such as `flywheel/` provides a CLI that runs outside the
  robot or model environment.
- A robot registers a capability such as `rgbd/` to run beside the planner.
- A standalone MCP server such as [narration](narration/) runs in its own
  environment. Its [example configuration](narration/mcp.example.yaml)
  registers `tts__synthesize`, which turns text into an audio file on the
  server host.

A capability may depend on core contracts and on the model components' client
modules, but must not import `robots.*`, `components/sim`, or another tool; the
robot-specific part belongs under `robots/<robot>/` as an observation adapter. A
robot slice installs a tool by naming it in its `requires`, or
`rpent-install install tool-<name>` puts it in an environment of its own.

`rgbd/` is the generic RGB-D perception capability: it back-projects a pixel to
a world position, segments an object, and measures target parts from recorded
camera views, over the `GeometryObservation` contract that each robot adapts.
Add another tool here only when it has an independent consumer; a capability one
robot needs stays in that slice.
