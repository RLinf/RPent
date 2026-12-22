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

"""Tool declarations derived from Python functions and instance methods."""

from __future__ import annotations

import inspect
import json
import sys
from collections.abc import Callable, Iterable, Iterator
from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import wraps
from types import SimpleNamespace
from typing import Annotated, Any, Generic, Literal, ParamSpec, get_type_hints

from pydantic import BaseModel, ConfigDict, Field, create_model
from pydantic.json_schema import GenerateJsonSchema
from pydantic_core import core_schema

from rpent.observation import CameraMetadata, legacy_images

ParamsT = ParamSpec("ParamsT")
MAX_TOOL_TEXT_BYTES = 60000
FINISH_TOOLS = frozenset({"finish", "python"})


def finish_payload(
    name: str, data: dict[str, Any], *, is_error: bool = False
) -> dict[str, Any] | None:
    """Return the authoritative verdict from a finish tool or Python cell."""
    if (
        name in FINISH_TOOLS
        and not is_error
        and data.get("error") is None
        and data.get("_finish") is True
    ):
        return dict(data)
    return None


@dataclass
class ToolResult:
    """Tool payload and ordered images; errors stay in the payload's ``error`` key."""

    data: dict[str, Any] = field(default_factory=dict)
    images: list[bytes] = field(default_factory=list)
    # Internal execution provenance, excluded from the model-facing payload.
    # A failed handler may already have changed the environment or an explicitly
    # declared persistent resource. Post-action capture exceptions are uncertain;
    # a pure observation/cache handler failure alone does not imply side effects.
    execution_uncertain: bool = False

    image_metadata: tuple[CameraMetadata, ...] = ()

    def __post_init__(self) -> None:
        if self.image_metadata and len(self.images) != len(self.image_metadata):
            raise ValueError(
                f"Expected metadata for {len(self.images)} images, got {len(self.image_metadata)}"
            )

    @classmethod
    def from_images(
        cls,
        data: dict[str, Any],
        images: Iterable[tuple[bytes, CameraMetadata]],
        *,
        execution_uncertain: bool = False,
    ) -> ToolResult:
        """Build a result from ordered image pairs without copying image bytes."""
        payloads = []
        metadata = []
        for raw, meta in images:
            payloads.append(raw)
            metadata.append(meta)
        return cls(data, payloads, execution_uncertain, tuple(metadata))

    @property
    def recorded_step(self) -> int | None:
        """Prefer a recorded index over any caller's latest-step fallback."""
        for key in ("step", "step_idx"):
            step = self.data.get(key)
            if type(step) is int and step >= 0:
                return step
        steps = {meta.step for meta in self.image_metadata if meta.step is not None}
        return steps.pop() if len(steps) == 1 else None

    def iter_images(
        self, *, fallback_step: int | None = None
    ) -> Iterator[tuple[bytes, CameraMetadata]]:
        """Pair each image with its metadata before filtering or combining results."""
        if self.image_metadata:
            return zip(self.images, self.image_metadata, strict=True)
        step = self.recorded_step
        return legacy_images(
            self.data, self.images, step if step is not None else fallback_step
        )

    @property
    def is_error(self) -> bool:
        return self.data.get("error") is not None

    def to_dict(self) -> dict[str, Any]:
        """Return a shallow copy of the public JSON payload."""
        return dict(self.data)

    def to_text(self) -> str:
        """Encode the original tool payload without truncating internal state."""
        # ASCII output makes character counts equal to UTF-8 byte counts.
        text = json.dumps(
            self.to_dict(), indent=2, allow_nan=False, ensure_ascii=True, default=str
        )
        if len(text) <= MAX_TOOL_TEXT_BYTES:
            return text
        suffix = "\n[truncated]"
        return text[: MAX_TOOL_TEXT_BYTES - len(suffix)] + suffix


def tool_error(code: str, message: str, **details: Any) -> ToolResult:
    """Build a structured tool error with a code, message, and optional details."""
    return ToolResult(
        data={
            "error": {"code": code, "message": message, **details},
            "success": False,
        }
    )


class _ToolJsonSchema(GenerateJsonSchema):
    """Publish tool schemas without Python metadata or implicit defaults.

    Field(json_schema_extra={"default": ...}) explicitly advertises a default.
    Runtime argument validation remains independent of schema presentation.
    """

    def field_title_should_be_set(self, schema: Any) -> bool:
        return False

    def model_schema(self, schema: core_schema.ModelSchema) -> dict[str, Any]:
        result = super().model_schema(schema)
        result.pop("title", None)
        if "additionalProperties" not in (
            schema["cls"].model_config.get("json_schema_extra") or {}
        ):
            result.pop("additionalProperties", None)
        return result

    def default_schema(self, schema: core_schema.WithDefaultSchema) -> dict[str, Any]:
        return self.generate_inner(schema["schema"])

    def dict_schema(self, schema: core_schema.DictSchema) -> dict[str, Any]:
        result = super().dict_schema(schema)
        if result.get("additionalProperties") is True:
            result.pop("additionalProperties")
        return result

    def union_schema(self, schema: core_schema.UnionSchema) -> dict[str, Any]:
        result = super().union_schema(schema)
        choices = result.get("anyOf", [])
        if choices and all(set(choice) == {"type"} for choice in choices):
            return {"type": [choice["type"] for choice in choices]}
        return result

    def nullable_schema(self, schema: core_schema.NullableSchema) -> dict[str, Any]:
        inner = self.generate_inner(schema["schema"])
        if isinstance(inner.get("type"), str) and not any(
            key in inner for key in ("enum", "const", "allOf", "anyOf", "oneOf", "not")
        ):
            inner["type"] = [inner["type"], "null"]
            return inner
        return {"anyOf": [inner, {"type": "null"}]}


@dataclass(frozen=True)
class Tool(Generic[ParamsT]):
    """A callable tool and the parameter model used by Toolkit to validate it.

    Access through an instance binds the handler to that instance. Direct Python
    calls keep the handler's usual semantics; Toolkit validates model input before
    execution. Neither binding nor validation creates robot resources.
    """

    name: str
    description: str
    args_schema: type[BaseModel]
    handler: Callable[ParamsT, ToolResult]
    _input_schema: dict[str, Any]
    readonly: bool = False
    preserve_result: bool = False
    _unbound_method: bool = False
    action_source: Literal["tool_computed", "direct"] = "tool_computed"
    requires_action_model: bool = False
    uncertain_on_error: bool | None = None

    @property
    def input_schema(self) -> dict[str, Any]:
        """Return JSON Schema for the same parameters that Toolkit validates."""
        return deepcopy(self._input_schema)

    def with_handler(self, handler: Callable[..., ToolResult]) -> Tool:
        """Bind resources or an execution guard while retaining the declaration."""
        return replace(self, handler=handler, _unbound_method=False)

    def __get__(self, instance: Any, owner: type | None = None) -> Tool:
        if instance is None:
            return self
        return replace(
            self,
            handler=self.handler.__get__(instance, owner),
            _unbound_method=False,
        )

    def __call__(self, *args: ParamsT.args, **kwargs: ParamsT.kwargs) -> ToolResult:
        return self.handler(*args, **kwargs)


def tool(
    function: Callable[ParamsT, ToolResult] | None = None,
    /,
    *,
    name: str | None = None,
    readonly: bool = False,
    requires_action_model: bool = False,
    uncertain_on_error: bool | None = None,
    exclude: tuple[str, ...] = (),
    json_schema_extra: dict[str, Any] | None = None,
) -> Any:
    """Declare a tool from a function or an instance method with typed parameters.

    Google-style docstrings supply tool and parameter descriptions. Annotated Field
    constraints become part of the generated schema; advertise defaults explicitly
    with Field(json_schema_extra={"default": ...}). A leading
    self is bound by Python and excluded from model inputs. Use
    @tool(readonly=True) to allow concurrent readonly calls and skip Toolkit's
    automatic observation capture. Other calls execute exclusively.
    uncertain_on_error declares whether a failed handler may leave side effects;
    None defaults to not readonly. Explicitly enable it for readonly tools that
    write persistent resources. This metadata does not affect scheduling or the
    model's argument schema.

    name overrides the published tool name. exclude names internal resources
    supplied by the caller. Parameters without defaults are required.
    json_schema_extra supplies root-level schema metadata. requires_action_model
    gates registration when the toolkit has no action model.
    """
    namespace = dict(sys._getframe(1).f_locals)
    if function is None:
        return lambda handler: _declare_tool(
            handler,
            exclude,
            namespace,
            tool_name=name,
            readonly=readonly,
            requires_action_model=requires_action_model,
            uncertain_on_error=uncertain_on_error,
            json_schema_extra=json_schema_extra,
        )
    return _declare_tool(
        function,
        exclude,
        namespace,
        tool_name=name,
        readonly=readonly,
        requires_action_model=requires_action_model,
        uncertain_on_error=uncertain_on_error,
        json_schema_extra=json_schema_extra,
    )


def _declare_tool(
    function: Callable,
    exclude: tuple[str, ...],
    namespace: dict,
    *,
    tool_name: str | None,
    readonly: bool,
    requires_action_model: bool,
    uncertain_on_error: bool | None,
    json_schema_extra: dict[str, Any] | None,
) -> Tool:
    parameters = dict(inspect.signature(function).parameters)
    unbound_method = next(iter(parameters), None) == "self"
    if unbound_method:
        parameters.pop("self")
    for name in exclude:
        parameters.pop(name)
    for name, parameter in parameters.items():
        if parameter.kind not in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            raise TypeError(f"Tool parameter {name!r} must accept a keyword argument")
        if parameter.annotation is inspect.Parameter.empty:
            raise TypeError(f"Tool parameter {name!r} needs a type annotation")

    # Resolve only public inputs: return annotations may refer to optional imports.
    annotations = get_type_hints(
        SimpleNamespace(
            __annotations__={name: p.annotation for name, p in parameters.items()}
        ),
        globalns=function.__globals__,
        localns=namespace,
        include_extras=True,
    )
    # Pydantic AI sees only model inputs, with resolved annotations. The original
    # handler keeps its resource parameters, binding, and return annotation.

    @wraps(function)
    def schema_function(**kwargs: Any) -> ToolResult:
        return function(**kwargs)

    schema_function.__annotations__ = annotations
    schema_function.__signature__ = inspect.Signature(
        parameters=[
            parameter.replace(annotation=annotations[name])
            for name, parameter in parameters.items()
        ]
    )
    # Only planner environments build model-facing tool definitions, so the
    # runtime layer imports the planner-side schema builder here instead of at
    # module import time.
    from pydantic_ai import Tool as PydanticTool

    definition = PydanticTool(
        schema_function,
        name=tool_name,
        takes_ctx=False,
        docstring_format="google",
        schema_generator=_ToolJsonSchema,
    ).tool_def
    input_schema = definition.parameters_json_schema
    input_schema.pop("additionalProperties", None)
    input_schema.update(json_schema_extra or {})
    fields: dict[str, Any] = {}
    for name, parameter in parameters.items():
        annotation = annotations[name]
        description = input_schema["properties"][name].get("description")
        if description is not None:
            annotation = Annotated[annotation, Field(description=description)]
        default = (
            ... if parameter.default is inspect.Parameter.empty else parameter.default
        )
        fields[name] = (annotation, default)
    return Tool(
        name=definition.name,
        description=definition.description or "",
        args_schema=create_model(
            f"{function.__name__}Parameters",
            __module__=function.__module__,
            __config__=ConfigDict(
                extra="forbid", allow_inf_nan=False, json_schema_extra=json_schema_extra
            ),
            **fields,
        ),
        handler=function,
        _input_schema=input_schema,
        readonly=readonly,
        requires_action_model=requires_action_model,
        uncertain_on_error=uncertain_on_error,
        _unbound_method=unbound_method,
    )


def iter_tools(*owners: Any) -> Iterator[Tool]:
    """Collect decorated tools from modules, classes, or instances in definition order.

    Instance tools are bound to their owner. Inherited methods are included unless
    overridden; properties and other descriptors are not evaluated during discovery.
    """
    for owner in owners:
        cls = owner if isinstance(owner, type) else type(owner)
        members: dict[str, Any] = {}
        for base in reversed(cls.__mro__):
            members.update(vars(base))
        if not isinstance(owner, type):
            members.update(getattr(owner, "__dict__", {}))
        for attribute, value in members.items():
            if isinstance(value, Tool):
                yield getattr(owner, attribute)
