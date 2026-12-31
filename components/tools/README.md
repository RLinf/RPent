# Tools

Installable tool components live in `components/tools/<name>/`. Each one has its
own `component.toml` and owns the implementation, the input contract, the
internal primitives, and the tools it exposes to the planner. Two shapes exist:

- a process tool (for example `flywheel/` or `mapping/`) with a `cli.py` that runs outside a
  robot or model environment;
- a tool capability (for example `geometry/`) that a robot slice registers, so it
  runs in the RPent process family beside the planner.

A capability may depend on core contracts and on the model components' client
modules, but must not import `robots.*`, `components/sim`, or another tool; the
robot-specific part belongs under `robots/<robot>/` as an observation adapter. A
robot slice installs a tool by naming it in its `requires`, or
`rpent install --tool <name>` puts it in an environment of its own.

A tool can keep an optional install variant one directory below its own
manifest. For example, `mapping/mapping_lingbot/component.toml` declares
`tool-mapping_lingbot` and requires `tool-mapping`. Installing the variant
provides all mapping commands in one environment. The base install leaves out
LingBot-Depth and its GPU dependencies.

Zero-heavy-dependency RGB-D primitives (`back_project`, `segment`) and the
unified snapshot store live in core `rpent/tools/perception.py` and
`rpent/tools/robot/` over `CalibratedFrame`. `geometry/` provides the optional
`pydantic_ai`/`scipy` multi-view geometry measurement sub-agent (`tool-geometry`)
for robot slices that require heavier measurement dependencies. Add another tool
here only when it carries optional external dependencies or has an independent
consumer; a capability one robot needs stays in that slice.
