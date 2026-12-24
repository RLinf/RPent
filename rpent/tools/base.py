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

"""Stateless tool specifications, declarations, validation, and result payloads."""

from __future__ import annotations

import inspect
import json
import math
import sys
from collections.abc import Callable, Iterator, Mapping
from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import lru_cache
from types import SimpleNamespace
from typing import Annotated, Any, Generic, Literal, ParamSpec, get_type_hints

from jsonschema import Draft202012Validator
from pydantic import BaseModel, ConfigDict, Field, ValidationError, create_model
from pydantic.fields import FieldInfo
from pydantic.json_schema import GenerateJsonSchema
from pydantic_core import core_schema

from rpent.tools.docstring import parse_google_docstring

ParamsT = ParamSpec("ParamsT")
MAX_TOOL_TEXT_BYTES = 60000
FINISH_TOOLS = frozenset({"finish", "python"})
_KEEP = object()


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
    """Tool payload and PNG images; errors stay in the payload's ``error`` key."""

    data: dict[str, Any] = field(default_factory=dict)
    images: list[bytes] = field(default_factory=list)
    # Internal execution provenance, excluded from the model-facing payload.
    # A failed handler may already have changed the environment or an explicitly
    # declared persistent resource. Post-action capture exceptions are uncertain;
    # a pure observation/cache handler failure alone does not imply side effects.
    execution_uncertain: bool = False
    # Optional concise model-facing text that overrides JSON rendering of ``data``.
    model_text: str | None = None

    @property
    def is_error(self) -> bool:
        return self.data.get("error") is not None

    def to_dict(self) -> dict[str, Any]:
        """Return a shallow copy of the public JSON payload."""
        return dict(self.data)

    def to_text(self) -> str:
        """Encode the model-facing tool text without mutating internal state."""
        if self.model_text is not None:
            text = self.model_text
            encoded = text.encode("utf-8")
            if len(encoded) <= MAX_TOOL_TEXT_BYTES:
                return text
            suffix = "\n[truncated]"
            budget = MAX_TOOL_TEXT_BYTES - len(suffix.encode("utf-8"))
            return encoded[:budget].decode("utf-8", errors="ignore") + suffix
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


class ToolValidationError(ValueError):
    """Structured argument validation failure raised by :class:`ToolSpec`."""

    def __init__(
        self,
        tool_name: str,
        errors: list[dict[str, Any]],
        *,
        message: str | None = None,
    ) -> None:
        self.tool_name = tool_name
        self.errors = list(errors)
        self.message = message or f"bad arguments for {tool_name}"
        super().__init__(self.message)

    def to_result(self, *, hint: str | None = None) -> ToolResult:
        """Convert this validation error into a model-facing :class:`ToolResult`."""
        data: dict[str, Any] = {
            "error": self.message,
            "errors": list(self.errors),
        }
        model_text = None
        if hint is not None:
            detail = self.errors[0].get("msg") if self.errors else self.message
            model_text = f"Invalid arguments for {self.tool_name}: {detail}\n{hint}"
        return ToolResult(data=data, model_text=model_text)


@lru_cache(maxsize=256)
def _compiled_validator(schema_json: str) -> Draft202012Validator:
    """Cache compiled Draft 2020-12 validators by canonical JSON schema."""
    return Draft202012Validator(json.loads(schema_json))


def _validator_for(schema: Mapping[str, Any]) -> Draft202012Validator:
    canonical = json.dumps(schema, sort_keys=True, separators=(",", ":"))
    return _compiled_validator(canonical)


def _find_non_finite(value: Any, path: tuple[Any, ...] = ()) -> tuple[Any, ...] | None:
    """Return the first path holding a NaN/Inf float, or ``None`` if finite."""
    if isinstance(value, float):
        return None if math.isfinite(value) else path
    if isinstance(value, Mapping):
        for key, item in value.items():
            bad = _find_non_finite(item, (*path, key))
            if bad is not None:
                return bad
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            bad = _find_non_finite(item, (*path, index))
            if bad is not None:
                return bad
    return None


def _json_compatible(value: Any) -> Any:
    """Convert Pydantic models inside arguments into JSON structures for schema checks."""
    if isinstance(value, BaseModel):
        return value.model_dump(mode="python")
    if isinstance(value, Mapping):
        return {key: _json_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_compatible(item) for item in value]
    return value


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
class ToolSpec:
    """Stateless, serializable tool declaration and argument validator.

    ``ToolSpec`` separates a tool's model-facing contract (name, description,
    JSON Schema, validation, scheduling metadata) from its runtime handler so
    planners, code-policy sandboxes, and remote agents can inspect, transform,
    and validate calls without instantiating environment or robot resources.
    """

    name: str
    description: str
    _input_schema: dict[str, Any]
    args_schema: type[BaseModel] | None = None
    readonly: bool = False
    preserve_result: bool = False
    action_source: Literal["tool_computed", "direct"] = "tool_computed"
    requires_action_model: bool = False
    uncertain_on_error: bool | None = None
    capture_observation: bool | None = None

    @property
    def input_schema(self) -> dict[str, Any]:
        """Return a defensive copy of the JSON Schema advertised to models."""
        return deepcopy(self._input_schema)

    @property
    def should_capture_observation(self) -> bool:
        """Whether Toolkit captures post-action environment state for this tool."""
        return (
            not self.readonly
            if self.capture_observation is None
            else self.capture_observation
        )

    @property
    def may_have_side_effects_on_error(self) -> bool:
        """Whether a failed execution may have mutated external state."""
        return (
            not self.readonly
            if self.uncertain_on_error is None
            else self.uncertain_on_error
        )

    def with_description(self, description: str) -> ToolSpec:
        """Return a copy with an updated model-facing description."""
        return replace(self, description=description)

    def with_schema(
        self,
        input_schema: Mapping[str, Any],
        *,
        description: str | None = None,
        args_schema: Any = _KEEP,
    ) -> ToolSpec:
        """Return a copy with an updated JSON Schema and optional description.

        When ``args_schema`` is omitted and the top-level property names change,
        the previous Pydantic model is dropped so validation uses the new JSON
        Schema directly instead of rejecting renamed keys.
        """
        new_schema = deepcopy(dict(input_schema))
        if args_schema is _KEEP:
            old_props = set((self._input_schema.get("properties") or {}).keys())
            new_props = set((new_schema.get("properties") or {}).keys())
            resolved_model = self.args_schema if old_props == new_props else None
        else:
            resolved_model = args_schema
        return replace(
            self,
            description=self.description if description is None else description,
            _input_schema=new_schema,
            args_schema=resolved_model,
        )

    def validate(
        self,
        arguments: Mapping[str, Any],
        *,
        relation_validator: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Validate model-supplied arguments and return handler keyword arguments.

        Validates strict Pydantic types when ``args_schema`` is attached,
        enforces JSON Schema constraints (including ``oneOf``/``anyOf``,
        ``enum``, ``pattern``, ``maxItems``, and ``additionalProperties``) via
        Draft 2020-12, rejects non-finite floats, and runs optional cross-field
        relational checks.

        Args:
            arguments: Raw JSON-compatible argument mapping from the model.
            relation_validator: Optional callback ``(tool_name, kwargs)`` that
                raises ``ValueError`` on cross-field invariant violations.

        Returns:
            Validated keyword-argument dict ready for handler invocation.

        Raises:
            ToolValidationError: When argument validation fails.
        """
        if not isinstance(arguments, Mapping):
            raise ToolValidationError(
                self.name,
                [
                    {
                        "type": "dict_type",
                        "loc": (),
                        "msg": "Input should be a valid dictionary",
                    }
                ],
            )
        raw_args = dict(arguments)
        if self.args_schema is not None:
            try:
                parameters = self.args_schema.model_validate(raw_args, strict=True)
            except ValidationError as exc:
                raise ToolValidationError(
                    self.name,
                    exc.errors(
                        include_url=False,
                        include_context=False,
                        include_input=False,
                    ),
                ) from exc
            kwargs = {
                field_name: getattr(parameters, field_name)
                for field_name in type(parameters).model_fields
            }
            kwargs.update(parameters.model_extra or {})
        else:
            bad_path = _find_non_finite(raw_args)
            if bad_path is not None:
                raise ToolValidationError(
                    self.name,
                    [
                        {
                            "type": "finite_number",
                            "loc": bad_path,
                            "msg": "Input should be a finite number",
                        }
                    ],
                )
            kwargs = raw_args

        json_errors = sorted(
            _validator_for(self._input_schema).iter_errors(_json_compatible(raw_args)),
            key=lambda err: (list(err.absolute_path), err.message),
        )
        if json_errors:
            raise ToolValidationError(
                self.name,
                [
                    {
                        "type": err.validator,
                        "loc": tuple(err.absolute_path),
                        "msg": err.message,
                    }
                    for err in json_errors
                ],
            )

        if relation_validator is not None:
            try:
                relation_validator(self.name, kwargs)
            except ValueError as exc:
                raise ToolValidationError(
                    self.name,
                    [{"type": "value_error", "loc": (), "msg": str(exc)}],
                ) from exc

        return kwargs

    def to_openai_schema(self) -> dict[str, Any]:
        """Serialize this specification as an OpenAI function-calling tool."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.input_schema,
            },
        }

    def to_wire(self) -> dict[str, Any]:
        """Serialize this specification to a JSON-compatible dictionary."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
            "readonly": self.readonly,
            "capture_observation": self.capture_observation,
            "preserve_result": self.preserve_result,
            "action_source": self.action_source,
            "requires_action_model": self.requires_action_model,
            "uncertain_on_error": self.uncertain_on_error,
        }

    @classmethod
    def from_wire(cls, payload: Mapping[str, Any]) -> ToolSpec:
        """Reconstruct a handler-free :class:`ToolSpec` from serialized wire data."""
        name = payload.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError(
                f"ToolSpec wire payload requires non-empty name, got {name!r}"
            )
        description = payload.get("description", "")
        if not isinstance(description, str):
            raise ValueError(
                f"ToolSpec description must be str, got {type(description).__name__}"
            )
        schema = payload.get("input_schema")
        if not isinstance(schema, Mapping):
            raise ValueError(
                f"ToolSpec input_schema must be a mapping, got {type(schema).__name__}"
            )
        action_source = payload.get("action_source", "tool_computed")
        if action_source not in ("tool_computed", "direct"):
            raise ValueError(
                f"ToolSpec action_source must be 'tool_computed' or 'direct', got {action_source!r}"
            )
        return cls(
            name=name,
            description=description,
            _input_schema=deepcopy(dict(schema)),
            args_schema=None,
            readonly=bool(payload.get("readonly", False)),
            preserve_result=bool(payload.get("preserve_result", False)),
            action_source=action_source,
            requires_action_model=bool(payload.get("requires_action_model", False)),
            uncertain_on_error=payload.get("uncertain_on_error"),
            capture_observation=payload.get("capture_observation"),
        )

    def bind(self, handler: Callable[..., ToolResult]) -> Tool:
        """Bind an execution handler to this specification."""
        return Tool(
            name=self.name,
            description=self.description,
            args_schema=self.args_schema,
            handler=handler,
            _input_schema=self.input_schema,
            readonly=self.readonly,
            preserve_result=self.preserve_result,
            _unbound_method=False,
            action_source=self.action_source,
            requires_action_model=self.requires_action_model,
            uncertain_on_error=self.uncertain_on_error,
            capture_observation=self.capture_observation,
        )


@dataclass(frozen=True)
class Tool(Generic[ParamsT]):
    """A callable tool pairing a :class:`ToolSpec` contract with a Python handler.

    Access through an instance binds the handler to that instance. Direct Python
    calls keep the handler's usual semantics; Toolkit validates model input before
    execution. Neither binding nor validation creates robot resources.
    """

    name: str
    description: str
    args_schema: type[BaseModel] | None
    handler: Callable[ParamsT, ToolResult]
    _input_schema: dict[str, Any]
    readonly: bool = False
    preserve_result: bool = False
    _unbound_method: bool = False
    action_source: Literal["tool_computed", "direct"] = "tool_computed"
    requires_action_model: bool = False
    uncertain_on_error: bool | None = None
    capture_observation: bool | None = None

    @property
    def spec(self) -> ToolSpec:
        """Return the stateless :class:`ToolSpec` view of this tool."""
        return ToolSpec(
            name=self.name,
            description=self.description,
            _input_schema=self._input_schema,
            args_schema=self.args_schema,
            readonly=self.readonly,
            preserve_result=self.preserve_result,
            action_source=self.action_source,
            requires_action_model=self.requires_action_model,
            uncertain_on_error=self.uncertain_on_error,
            capture_observation=self.capture_observation,
        )

    @property
    def input_schema(self) -> dict[str, Any]:
        """Return JSON Schema for the same parameters that Toolkit validates."""
        return deepcopy(self._input_schema)

    @property
    def should_capture_observation(self) -> bool:
        """Whether Toolkit captures post-action environment state for this tool."""
        return (
            not self.readonly
            if self.capture_observation is None
            else self.capture_observation
        )

    @property
    def may_have_side_effects_on_error(self) -> bool:
        """Whether a failed execution may have mutated external state."""
        return (
            not self.readonly
            if self.uncertain_on_error is None
            else self.uncertain_on_error
        )

    def validate_arguments(
        self,
        arguments: Mapping[str, Any],
        *,
        relation_validator: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Validate model-supplied arguments through :meth:`ToolSpec.validate`."""
        return self.spec.validate(arguments, relation_validator=relation_validator)

    def with_handler(self, handler: Callable[..., ToolResult]) -> Tool:
        """Bind resources or an execution guard while retaining the declaration."""
        return replace(self, handler=handler, _unbound_method=False)

    def with_description(self, description: str) -> Tool:
        """Return a copy with an updated model-facing description."""
        return replace(self, description=description)

    def with_schema(
        self,
        input_schema: Mapping[str, Any],
        *,
        description: str | None = None,
        args_schema: Any = _KEEP,
    ) -> Tool:
        """Return a copy with an updated JSON Schema and optional description."""
        updated = self.spec.with_schema(
            input_schema, description=description, args_schema=args_schema
        )
        return replace(
            self,
            description=updated.description,
            _input_schema=updated._input_schema,
            args_schema=updated.args_schema,
        )

    def wrap(
        self,
        *,
        name: str | None = None,
        description: str | None = None,
        input_schema: Mapping[str, Any] | None = None,
        args_schema: Any = _KEEP,
        transform_args: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        transform_result: Callable[[ToolResult], ToolResult] | None = None,
        readonly: bool | None = None,
        capture_observation: bool | None = None,
    ) -> Tool:
        """Transform a bound tool's contract and/or argument and result codecs.

        Args:
            name: Optional replacement published tool name.
            description: Optional replacement description.
            input_schema: Optional replacement JSON Schema.
            args_schema: Optional replacement Pydantic model, ``None`` to rely
                strictly on ``input_schema``, or omitted to preserve when keys match.
            transform_args: Optional codec applied to validated kwargs before
                calling the inner handler.
            transform_result: Optional codec applied to the inner ``ToolResult``.
            readonly: Optional replacement readonly scheduling flag.
            capture_observation: Optional override for post-action state capture.

        Returns:
            A new :class:`Tool` reflecting the requested transformations.
        """
        if (transform_args is not None or transform_result is not None) and (
            self._unbound_method
        ):
            raise TypeError("Bind an instance tool before wrapping its handler")
        result: Tool = self
        if input_schema is not None:
            result = result.with_schema(
                input_schema, description=description, args_schema=args_schema
            )
        elif description is not None:
            result = result.with_description(description)
        elif args_schema is not _KEEP:
            result = replace(result, args_schema=args_schema)

        updates: dict[str, Any] = {}
        if name is not None:
            updates["name"] = name
        if readonly is not None:
            updates["readonly"] = readonly
        if capture_observation is not None:
            updates["capture_observation"] = capture_observation
        if transform_args is not None or transform_result is not None:
            inner = result.handler

            def wrapped(**kwargs: Any) -> ToolResult:
                call_kwargs = (
                    transform_args(kwargs) if transform_args is not None else kwargs
                )
                output = inner(**call_kwargs)
                return (
                    transform_result(output) if transform_result is not None else output
                )

            updates["handler"] = wrapped
            updates["_unbound_method"] = False
        return replace(result, **updates) if updates else result

    def to_openai_schema(self) -> dict[str, Any]:
        """Serialize this tool as an OpenAI function-calling schema entry."""
        return self.spec.to_openai_schema()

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
    capture_observation: bool | None = None,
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
    capture_observation overrides whether Toolkit invokes get_env_state after a
    call (None defaults to not readonly). uncertain_on_error declares whether a
    failed handler may leave side effects; None defaults to not readonly.
    Explicitly enable it for readonly tools that write persistent resources.
    This metadata does not affect scheduling or the model's argument schema.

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
            capture_observation=capture_observation,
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
        capture_observation=capture_observation,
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
    capture_observation: bool | None,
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
    description, param_descriptions = parse_google_docstring(function.__doc__)

    fields: dict[str, Any] = {}
    for name, parameter in parameters.items():
        annotation = annotations[name]
        required = parameter.default is inspect.Parameter.empty
        field_info = (
            FieldInfo.from_annotation(annotation)
            if required
            else FieldInfo.from_annotated_attribute(annotation, parameter.default)
        )
        doc_desc = param_descriptions.get(name)
        if field_info.description is None and doc_desc:
            annotation = Annotated[annotation, Field(description=doc_desc)]
        default = ... if required else parameter.default
        fields[name] = (annotation, default)

    args_schema = create_model(
        f"{function.__name__}Parameters",
        __module__=function.__module__,
        __config__=ConfigDict(
            extra="forbid",
            allow_inf_nan=False,
            json_schema_extra=json_schema_extra,
        ),
        **fields,
    )
    input_schema = args_schema.model_json_schema(schema_generator=_ToolJsonSchema)
    return Tool(
        name=tool_name or function.__name__,
        description=description,
        args_schema=args_schema,
        handler=function,
        _input_schema=input_schema,
        readonly=readonly,
        requires_action_model=requires_action_model,
        uncertain_on_error=uncertain_on_error,
        capture_observation=capture_observation,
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
