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
import re
import sys
from collections.abc import Callable, Iterable, Iterator, Mapping
from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import lru_cache
from types import SimpleNamespace
from typing import Annotated, Any, Generic, Literal, ParamSpec, get_type_hints

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError
from pydantic import BaseModel, ConfigDict, Field, ValidationError, create_model
from pydantic.fields import FieldInfo
from pydantic.json_schema import GenerateJsonSchema
from pydantic_core import core_schema
from referencing import Registry
from referencing.exceptions import Unresolvable

from rpent.tools.docstring import parse_google_docstring
from rpent.tools.execution import VALID_LOCK_GROUPS, LockGroup
from rpent.tools.media import CameraMetadata, legacy_images

ParamsT = ParamSpec("ParamsT")
ObservationMode = Literal["none", "auto", "full"]
VALID_OBSERVATION_MODES: tuple[ObservationMode, ...] = ("none", "auto", "full")
MAX_TOOL_TEXT_BYTES = 60000
FINISH_TOOLS = frozenset({"finish", "python"})
_KEEP = object()
_EMPTY_REGISTRY: Registry[Any] = Registry()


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
    _recorded_step: int | None = field(default=None, repr=False, compare=False)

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
        recorded_step: int | None = None,
    ) -> ToolResult:
        """Build a result from ordered image pairs without copying image bytes."""
        payloads = []
        metadata = []
        for raw, meta in images:
            payloads.append(raw)
            metadata.append(meta)
        return cls(
            data,
            payloads,
            execution_uncertain,
            tuple(metadata),
            _recorded_step=recorded_step,
        )

    @property
    def recorded_step(self) -> int | None:
        """Prefer a recorded index over any caller's latest-step fallback."""
        for key in ("step", "step_idx"):
            step = self.data.get(key)
            if type(step) is int and step >= 0:
                return step
        steps = {meta.step for meta in self.image_metadata if meta.step is not None}
        if len(steps) == 1:
            return steps.pop()
        return self._recorded_step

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


class ToolRefusedError(PermissionError):
    """Raised when a policy or precondition refuses execution before side effects."""

    def __init__(self, message: str, *, code: str | None = None) -> None:
        self.code = code
        super().__init__(message)


class ToolPreExecutionError(RuntimeError):
    """Raised on runtime failure before any environment side effects occur."""

    def __init__(self, message: str, *, code: str | None = None) -> None:
        self.code = code
        super().__init__(message)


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

    def to_result(self) -> ToolResult:
        """Convert this validation error into a model-facing :class:`ToolResult`."""
        return ToolResult(
            data={
                "error": self.message,
                "errors": list(self.errors),
            }
        )


@lru_cache(maxsize=256)
def _compiled_validator(schema_json: str) -> Draft202012Validator:
    """Cache compiled Draft 2020-12 validators with an offline empty registry."""
    schema = json.loads(schema_json)
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema, registry=_EMPTY_REGISTRY)


def _validator_for(schema: Mapping[str, Any]) -> Draft202012Validator:
    canonical = json.dumps(schema, sort_keys=True, separators=(",", ":"))
    return _compiled_validator(canonical)


def _find_non_finite(value: Any, path: tuple[Any, ...] = ()) -> tuple[Any, ...] | None:
    """Return the first path holding a NaN/Inf float, or ``None`` if finite."""
    if isinstance(value, float):
        return None if math.isfinite(value) else path
    if isinstance(value, BaseModel):
        return _find_non_finite(value.model_dump(mode="python"), path)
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


def _strip_descriptions(value: Any) -> Any:
    """Copy a JSON Schema fragment while removing ``description`` entries."""
    if isinstance(value, Mapping):
        return {
            key: _strip_descriptions(item)
            for key, item in value.items()
            if key != "description"
        }
    if isinstance(value, list):
        return [_strip_descriptions(item) for item in value]
    return value


class _ToolJsonSchema(GenerateJsonSchema):
    """Publish tool schemas without Python metadata or implicit defaults.

    ``Field(json_schema_extra={"default": ...})`` explicitly advertises a default.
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


def _schema_from_args_model(
    args_schema: type[BaseModel],
) -> tuple[dict[str, Any], bool]:
    """Validate a Pydantic ``args_schema`` and return schema metadata."""
    if not (isinstance(args_schema, type) and issubclass(args_schema, BaseModel)):
        raise TypeError(
            "args_schema must be a Pydantic BaseModel subclass, "
            f"got {type(args_schema).__name__}"
        )
    return (
        args_schema.model_json_schema(schema_generator=_ToolJsonSchema),
        bool(args_schema.model_config.get("json_schema_extra")),
    )


@dataclass(frozen=True)
class ToolSpec:
    """Stateless, serializable tool declaration and argument validator.

    Scheduling and observation behavior are governed by three orthogonal axes:
    - ``readonly``: whether the tool leaves external/robot state unchanged.
    - ``lock_group`` + ``exclusive``: resource lock domain (``"robot"``,
      ``"workspace"``, or ``None`` for unlocked digital parallelism) and
      whether the call requires exclusive ownership within that domain
      (defaults to ``not readonly`` when ``lock_group is not None``, else
      ``False``; explicit ``exclusive=True`` with ``lock_group=None`` is rejected).
    - ``observation_mode``: whether ``Toolkit`` skips (``"none"``), filters
      (``"auto"``), or returns all (``"full"``) post-call robot observations
      (any mode other than ``"none"`` requires ``exclusive=True`` and
      ``lock_group="robot"``).
    """

    name: str
    description: str
    _input_schema: dict[str, Any]
    args_schema: type[BaseModel] | None = None
    readonly: bool = False
    exclusive: bool | None = None
    lock_group: LockGroup | None = "robot"
    observation_mode: ObservationMode | None = None
    parallel_batchable: bool = False
    preserve_result: bool = False
    action_source: Literal["tool_computed", "direct"] = "tool_computed"
    action_contract: str | None = None
    requires_action_model: bool = False
    uncertain_on_error: bool | None = None
    destructive: bool | None = None
    idempotent: bool | None = None
    open_world: bool | None = None
    _validate_json_schema: bool = field(default=True, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError(
                f"ToolSpec name must be a non-empty string, got {self.name!r}"
            )
        if self.name != self.name.strip():
            object.__setattr__(self, "name", self.name.strip())

        if self.action_contract is not None:
            if (
                not isinstance(self.action_contract, str)
                or not self.action_contract.strip()
            ):
                raise ValueError(
                    f"Tool {self.name!r} action_contract must be None or a non-empty string, "
                    f"got {self.action_contract!r}"
                )
            object.__setattr__(self, "action_contract", self.action_contract.strip())

        if self.lock_group is not None:
            if (
                not isinstance(self.lock_group, str)
                or self.lock_group not in VALID_LOCK_GROUPS
            ):
                raise ValueError(
                    f"Tool {self.name!r} lock_group must be None or one of "
                    f"{sorted(VALID_LOCK_GROUPS)}, got {self.lock_group!r}"
                )

        if self.observation_mode is not None and (
            self.observation_mode not in VALID_OBSERVATION_MODES
        ):
            raise ValueError(
                f"Tool {self.name!r} observation_mode must be one of "
                f"{VALID_OBSERVATION_MODES}, got {self.observation_mode!r}"
            )

        for flag_name in (
            "uncertain_on_error",
            "destructive",
            "idempotent",
            "open_world",
        ):
            flag_value = getattr(self, flag_name)
            if flag_value is not None and not isinstance(flag_value, bool):
                raise ValueError(
                    f"Tool {self.name!r} {flag_name} must be a bool or None, "
                    f"got {flag_value!r}"
                )

        if self.readonly and self.destructive is True:
            raise ValueError(
                f"Tool {self.name!r} cannot combine readonly=True with destructive=True"
            )

        if self.is_exclusive and self.lock_group is None:
            raise ValueError(
                f"Tool {self.name!r} cannot combine exclusive=True with "
                "lock_group=None; specify a lock_group (e.g. 'robot' or 'workspace')"
            )

        if self.resolved_observation_mode != "none" and (
            not self.is_exclusive or self.lock_group != "robot"
        ):
            raise ValueError(
                f"Tool {self.name!r} cannot set "
                f"observation_mode={self.resolved_observation_mode!r} without "
                "exclusive=True and lock_group='robot' "
                f"(got exclusive={self.is_exclusive!r}, lock_group={self.lock_group!r})"
            )

        if self.parallel_batchable and (
            not self.readonly
            or self.is_exclusive
            or self.resolved_observation_mode != "none"
            or self.may_have_side_effects_on_error
        ):
            raise ValueError(
                f"Tool {self.name!r} cannot set parallel_batchable=True unless "
                "readonly=True, exclusive=False, observation_mode='none', and "
                "uncertain_on_error is not True "
                f"(got readonly={self.readonly!r}, exclusive={self.is_exclusive!r}, "
                f"observation_mode={self.resolved_observation_mode!r}, "
                f"uncertain_on_error={self.uncertain_on_error!r})"
            )

    @property
    def is_exclusive(self) -> bool:
        """Whether this tool requires exclusive ownership within ``lock_group``."""
        if self.exclusive is not None:
            return self.exclusive
        if self.lock_group is None:
            return False
        return not self.readonly

    @property
    def resolved_observation_mode(self) -> ObservationMode:
        """Resolved post-call observation capture policy."""
        if self.observation_mode is not None:
            return self.observation_mode
        if self.readonly:
            return "none"
        return "auto" if self.lock_group == "robot" else "none"

    def mcp_annotations(self) -> dict[str, bool]:
        """Return spec-compliant MCP ``ToolAnnotations`` derived from this spec."""
        return {
            "readOnlyHint": self.readonly,
            "destructiveHint": (not self.readonly)
            if self.destructive is None
            else self.destructive,
            "idempotentHint": self.readonly
            if self.idempotent is None
            else self.idempotent,
            "openWorldHint": False if self.open_world is None else self.open_world,
        }

    @property
    def input_schema(self) -> dict[str, Any]:
        """Return a defensive copy of the JSON Schema advertised to models."""
        return deepcopy(self._input_schema)

    @property
    def may_have_side_effects_on_error(self) -> bool:
        """Whether a failed execution may have left robot/simulator state uncertain."""
        if self.uncertain_on_error is not None:
            return self.uncertain_on_error
        return (not self.readonly) and (self.lock_group == "robot")

    def _with_schema(
        self,
        input_schema: Mapping[str, Any],
        *,
        description: str | None = None,
        args_schema: Any = _KEEP,
    ) -> ToolSpec:
        """Return a copy with an updated JSON Schema and optional description.

        When ``args_schema`` is omitted, the previous Pydantic model is kept
        only if non-description property definitions, ``$defs``, ``required``
        fields, and permissive ``additionalProperties`` remain unchanged;
        otherwise it is cleared so validation uses the new JSON Schema directly.
        """
        new_schema = deepcopy(dict(input_schema))
        old_structural = _strip_descriptions(self._input_schema)
        new_structural = _strip_descriptions(new_schema)
        if args_schema is _KEEP:
            old_ap = self._input_schema.get("additionalProperties")
            new_ap = new_schema.get("additionalProperties")
            same_fields = (
                old_structural.get("properties", {})
                == new_structural.get("properties", {})
                and old_structural.get("$defs", {}) == new_structural.get("$defs", {})
                and set(self._input_schema.get("required") or ())
                == set(new_schema.get("required") or ())
                and (new_ap in (None, False) or new_ap == old_ap)
            )
            resolved_model = self.args_schema if same_fields else None
        else:
            resolved_model = args_schema
        validate_json_schema = (
            self._validate_json_schema
            if old_structural == new_structural and resolved_model is not None
            else True
        )
        return replace(
            self,
            description=self.description if description is None else description,
            _input_schema=new_schema,
            args_schema=resolved_model,
            _validate_json_schema=validate_json_schema,
        )

    def validate(self, arguments: Mapping[str, Any]) -> dict[str, Any]:
        """Validate model-supplied arguments and return handler keyword arguments.

        Rejects non-finite floats unconditionally (including inside nested
        Pydantic models), validates strict Pydantic types when ``args_schema``
        is attached, and enforces JSON Schema constraints via Draft 2020-12
        when the schema extends or replaces ``args_schema``.

        Args:
            arguments: Raw JSON-compatible argument mapping from the model.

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
            kwargs = raw_args

        if self.args_schema is None or self._validate_json_schema:
            try:
                validator = _validator_for(self._input_schema)
                json_errors = sorted(
                    validator.iter_errors(_json_compatible(raw_args)),
                    key=lambda err: (list(err.absolute_path), err.message),
                )
            except (SchemaError, Unresolvable, re.error, TypeError, ValueError) as exc:
                raise ToolValidationError(
                    self.name,
                    [
                        {
                            "type": "schema_error",
                            "loc": (),
                            "msg": f"Invalid tool schema: {exc}",
                        }
                    ],
                ) from exc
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

        return kwargs

    def bind(self, handler: Callable[..., ToolResult]) -> Tool:
        """Bind an execution handler to this specification."""
        return Tool(spec=self, handler=handler)

    @classmethod
    def from_args_schema(
        cls,
        name: str,
        description: str,
        args_schema: type[BaseModel],
        *,
        readonly: bool = False,
        exclusive: bool | None = None,
        lock_group: LockGroup | None = "robot",
        observation_mode: ObservationMode | None = None,
        parallel_batchable: bool = False,
        preserve_result: bool = False,
        action_source: Literal["tool_computed", "direct"] = "tool_computed",
        action_contract: str | None = None,
        requires_action_model: bool = False,
        uncertain_on_error: bool | None = None,
        destructive: bool | None = None,
        idempotent: bool | None = None,
        open_world: bool | None = None,
    ) -> ToolSpec:
        """Build a ``ToolSpec`` whose input schema is derived from ``args_schema``."""
        input_schema, validate_json_schema = _schema_from_args_model(args_schema)
        return cls(
            name=name,
            description=description,
            _input_schema=input_schema,
            args_schema=args_schema,
            readonly=readonly,
            exclusive=exclusive,
            lock_group=lock_group,
            observation_mode=observation_mode,
            parallel_batchable=parallel_batchable,
            preserve_result=preserve_result,
            action_source=action_source,
            action_contract=action_contract,
            requires_action_model=requires_action_model,
            uncertain_on_error=uncertain_on_error,
            destructive=destructive,
            idempotent=idempotent,
            open_world=open_world,
            _validate_json_schema=validate_json_schema,
        )


@dataclass(frozen=True)
class Tool(Generic[ParamsT]):
    """A callable tool pairing a :class:`ToolSpec` contract with a Python handler.

    Access through an instance binds the handler to that instance. Direct Python
    calls keep the handler's usual semantics; ``Toolkit`` validates model input
    before execution. Neither binding nor validation creates robot resources.
    """

    spec: ToolSpec
    handler: Callable[ParamsT, ToolResult]
    _unbound_method: bool = False

    @property
    def name(self) -> str:
        """Return the published tool name."""
        return self.spec.name

    @property
    def description(self) -> str:
        """Return the model-facing tool description."""
        return self.spec.description

    @property
    def args_schema(self) -> type[BaseModel] | None:
        """Return the Pydantic argument model attached to this tool, if any."""
        return self.spec.args_schema

    @property
    def input_schema(self) -> dict[str, Any]:
        """Return JSON Schema for the same parameters that Toolkit validates."""
        return self.spec.input_schema

    @property
    def readonly(self) -> bool:
        """Whether calls leave external/robot state unchanged."""
        return self.spec.readonly

    @property
    def exclusive(self) -> bool:
        """Whether calls require exclusive ownership within ``lock_group``."""
        return self.spec.is_exclusive

    @property
    def lock_group(self) -> LockGroup | None:
        """Return the scheduler resource lock domain, or ``None`` for unlocked calls."""
        return self.spec.lock_group

    @property
    def observation_mode(self) -> ObservationMode:
        """Return post-call observation capture policy (``none``, ``auto``, or ``full``)."""
        return self.spec.resolved_observation_mode

    @property
    def parallel_batchable(self) -> bool:
        """Whether planners may batch multiple calls to this readonly tool in one turn."""
        return self.spec.parallel_batchable

    @property
    def preserve_result(self) -> bool:
        """Whether Toolkit retains this tool's payload alongside env state."""
        return self.spec.preserve_result

    @property
    def action_source(self) -> Literal["tool_computed", "direct"]:
        """Return whether actions are tool-computed or direct environment vectors."""
        return self.spec.action_source

    @property
    def action_contract(self) -> str | None:
        """Return the optional versioned action contract stamped at tool dispatch."""
        return self.spec.action_contract

    @property
    def requires_action_model(self) -> bool:
        """Whether registering this tool requires an active action model."""
        return self.spec.requires_action_model

    @property
    def uncertain_on_error(self) -> bool | None:
        """Return the explicit side-effect-on-error override, if any."""
        return self.spec.uncertain_on_error

    @property
    def may_have_side_effects_on_error(self) -> bool:
        """Whether a failed execution may have left robot/simulator state uncertain."""
        return self.spec.may_have_side_effects_on_error

    def mcp_annotations(self) -> dict[str, bool]:
        """Return spec-compliant MCP ``ToolAnnotations`` derived from this tool."""
        return self.spec.mcp_annotations()

    def validated_kwargs(self, raw: Mapping[str, Any]) -> dict[str, Any]:
        """Validate model-supplied arguments through :meth:`ToolSpec.validate`."""
        return self.spec.validate(raw)

    def with_handler(self, handler: Callable[..., ToolResult]) -> Tool:
        """Bind resources or an execution guard while retaining the declaration."""
        return replace(self, handler=handler, _unbound_method=False)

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
        exclusive: Any = _KEEP,
        lock_group: Any = _KEEP,
        observation_mode: Any = _KEEP,
        parallel_batchable: bool | None = None,
        preserve_result: bool | None = None,
        action_contract: Any = _KEEP,
        uncertain_on_error: Any = _KEEP,
        destructive: Any = _KEEP,
        idempotent: Any = _KEEP,
        open_world: Any = _KEEP,
    ) -> Tool:
        """Customize a tool's name, description, schema, scheduling, or I/O codecs.

        Args:
            name: Optional replacement published tool name.
            description: Optional replacement model-facing description.
            input_schema: Optional replacement JSON Schema.
            args_schema: Optional replacement Pydantic model, ``None`` to rely
                strictly on ``input_schema``, or omitted to preserve when fields match.
            transform_args: Optional codec applied to validated kwargs before
                calling the inner handler.
            transform_result: Optional codec applied to the inner ``ToolResult``.
            readonly: Optional replacement readonly flag. Clearing ``readonly``
                also clears ``parallel_batchable`` unless supplied explicitly.
            exclusive: Optional replacement exclusivity flag within ``lock_group``.
            lock_group: Optional replacement scheduler lock domain (``"robot"``,
                ``"workspace"``, or ``None`` for unlocked calls).
            observation_mode: Optional replacement post-call observation capture
                policy (``"none"``, ``"auto"``, or ``"full"``).
            parallel_batchable: Optional replacement readonly-batching opt-in
                flag. Requires ``readonly=True``, ``exclusive=False``,
                ``observation_mode="none"``, and ``uncertain_on_error is not True``.
            preserve_result: Optional replacement flag controlling whether
                ``Toolkit`` preserves native payload under ``tool_result``.
            action_contract: Optional replacement versioned contract identifier.
            uncertain_on_error: Optional replacement side-effect-on-error override.
            destructive: Optional MCP ``destructiveHint`` override.
            idempotent: Optional MCP ``idempotentHint`` override.
            open_world: Optional MCP ``openWorldHint`` override.

        Returns:
            A new :class:`Tool` reflecting the requested transformations.
        """
        if (transform_args is not None or transform_result is not None) and (
            self._unbound_method
        ):
            raise TypeError("Bind an instance tool before wrapping its handler")
        spec = self.spec
        if name is not None:
            spec = replace(spec, name=name)
        if input_schema is not None:
            resolved_args_schema = (
                None
                if transform_args is not None and args_schema is _KEEP
                else args_schema
            )
            spec = spec._with_schema(
                input_schema, description=description, args_schema=resolved_args_schema
            )
        else:
            if description is not None:
                spec = replace(spec, description=description)
            if args_schema is not _KEEP:
                if args_schema is None:
                    spec = replace(spec, args_schema=None, _validate_json_schema=True)
                else:
                    if not (
                        isinstance(args_schema, type)
                        and issubclass(args_schema, BaseModel)
                    ):
                        raise TypeError(
                            "args_schema must be a Pydantic BaseModel subclass or None, "
                            f"got {type(args_schema).__name__}"
                        )
                    input_schema, validate_json_schema = _schema_from_args_model(
                        args_schema
                    )
                    spec = replace(
                        spec,
                        args_schema=args_schema,
                        _input_schema=input_schema,
                        _validate_json_schema=validate_json_schema,
                    )

        updates: dict[str, Any] = {}
        if readonly is not None:
            updates["readonly"] = readonly
        if exclusive is not _KEEP:
            updates["exclusive"] = exclusive
        if lock_group is not _KEEP:
            updates["lock_group"] = lock_group
        if observation_mode is not _KEEP:
            updates["observation_mode"] = observation_mode
        if preserve_result is not None:
            updates["preserve_result"] = preserve_result
        if action_contract is not _KEEP:
            updates["action_contract"] = action_contract
        if uncertain_on_error is not _KEEP:
            updates["uncertain_on_error"] = uncertain_on_error
        if destructive is not _KEEP:
            updates["destructive"] = destructive
        if idempotent is not _KEEP:
            updates["idempotent"] = idempotent
        if open_world is not _KEEP:
            updates["open_world"] = open_world
        if parallel_batchable is not None:
            updates["parallel_batchable"] = parallel_batchable

        if updates:
            resolved_readonly = updates.get("readonly", spec.readonly)
            # Switching a tool to readonly without explicitly keeping destructive=True
            # clears an inherited destructive=True override so MCP tools can be wrapped.
            if (
                resolved_readonly
                and "destructive" not in updates
                and spec.destructive is True
            ):
                updates["destructive"] = None
            if "parallel_batchable" not in updates and spec.parallel_batchable:
                next_lock_group = updates.get("lock_group", spec.lock_group)
                next_exclusive_raw = updates.get("exclusive", spec.exclusive)
                next_exclusive = (
                    next_exclusive_raw
                    if next_exclusive_raw is not None
                    else (False if next_lock_group is None else not resolved_readonly)
                )
                next_obs_raw = updates.get("observation_mode", spec.observation_mode)
                next_obs = (
                    next_obs_raw
                    if next_obs_raw is not None
                    else (
                        "none"
                        if resolved_readonly
                        else ("auto" if next_lock_group == "robot" else "none")
                    )
                )
                next_uncertain_raw = updates.get(
                    "uncertain_on_error", spec.uncertain_on_error
                )
                next_uncertain = (
                    next_uncertain_raw
                    if next_uncertain_raw is not None
                    else ((not resolved_readonly) and (next_lock_group == "robot"))
                )
                if (
                    not resolved_readonly
                    or next_exclusive
                    or next_obs != "none"
                    or next_uncertain
                ):
                    updates["parallel_batchable"] = False
            spec = replace(spec, **updates)

        handler: Callable[..., ToolResult] = self.handler
        unbound = self._unbound_method
        if transform_args is not None or transform_result is not None:
            inner = self.handler

            def wrapped(**kwargs: Any) -> ToolResult:
                call_kwargs = (
                    transform_args(kwargs) if transform_args is not None else kwargs
                )
                output = inner(**call_kwargs)
                return (
                    transform_result(output) if transform_result is not None else output
                )

            handler = wrapped
            unbound = False
        return replace(self, spec=spec, handler=handler, _unbound_method=unbound)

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
    exclusive: bool | None = None,
    lock_group: LockGroup | None = "robot",
    observation_mode: ObservationMode | None = None,
    parallel_batchable: bool = False,
    preserve_result: bool = False,
    action_contract: str | None = None,
    requires_action_model: bool = False,
    uncertain_on_error: bool | None = None,
    destructive: bool | None = None,
    idempotent: bool | None = None,
    open_world: bool | None = None,
    exclude: tuple[str, ...] = (),
    json_schema_extra: dict[str, Any] | None = None,
) -> Any:
    """Declare a tool from a function or an instance method with typed parameters.

    Google-style docstrings supply tool and parameter descriptions. ``Annotated``
    ``Field`` constraints become part of the generated schema; advertise defaults
    explicitly with ``Field(json_schema_extra={"default": ...})``. A leading
    ``self`` is bound by Python and excluded from model inputs.

    Scheduling and observation behavior follow three orthogonal axes:
    - ``readonly=True`` allows concurrent shared calls within ``lock_group`` and
      defaults ``observation_mode`` to ``"none"``; set ``parallel_batchable=True``
      alongside ``readonly=True`` to opt pure read-only tools into planner batches.
    - ``lock_group`` scopes serialization (``"robot"``, ``"workspace"``, or
      ``None`` for unlocked digital/MCP calls); ``exclusive`` defaults to
      ``not readonly`` when ``lock_group is not None`` and ``False`` otherwise.
    - ``observation_mode`` selects post-call observation capture (``"none"``,
      ``"auto"``, or ``"full"``; modes other than ``"none"`` require
      ``exclusive=True`` and ``lock_group="robot"``).
    - ``uncertain_on_error`` declares whether a failed handler may leave side
      effects; ``None`` defaults to ``(not readonly) and (lock_group == "robot")``.
      Explicitly enable it for workspace file-writing tools such as
      ``write_text_file``.

    ``name`` overrides the published tool name. ``exclude`` names internal
    resources supplied by the caller. Parameters without defaults are required.
    ``json_schema_extra`` supplies root-level schema metadata.
    ``requires_action_model`` gates registration when no action model is active.
    """
    namespace = dict(sys._getframe(1).f_locals)
    if function is None:
        return lambda handler: _declare_tool(
            handler,
            exclude,
            namespace,
            tool_name=name,
            readonly=readonly,
            exclusive=exclusive,
            lock_group=lock_group,
            observation_mode=observation_mode,
            parallel_batchable=parallel_batchable,
            preserve_result=preserve_result,
            action_contract=action_contract,
            requires_action_model=requires_action_model,
            uncertain_on_error=uncertain_on_error,
            destructive=destructive,
            idempotent=idempotent,
            open_world=open_world,
            json_schema_extra=json_schema_extra,
        )
    return _declare_tool(
        function,
        exclude,
        namespace,
        tool_name=name,
        readonly=readonly,
        exclusive=exclusive,
        lock_group=lock_group,
        observation_mode=observation_mode,
        parallel_batchable=parallel_batchable,
        preserve_result=preserve_result,
        action_contract=action_contract,
        requires_action_model=requires_action_model,
        uncertain_on_error=uncertain_on_error,
        destructive=destructive,
        idempotent=idempotent,
        open_world=open_world,
        json_schema_extra=json_schema_extra,
    )


def _declare_tool(
    function: Callable,
    exclude: tuple[str, ...],
    namespace: dict,
    *,
    tool_name: str | None,
    readonly: bool,
    exclusive: bool | None,
    lock_group: LockGroup | None,
    observation_mode: ObservationMode | None,
    parallel_batchable: bool,
    preserve_result: bool,
    action_contract: str | None,
    requires_action_model: bool,
    uncertain_on_error: bool | None,
    destructive: bool | None,
    idempotent: bool | None,
    open_world: bool | None,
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
        spec=ToolSpec(
            name=tool_name or function.__name__,
            description=description,
            _input_schema=input_schema,
            args_schema=args_schema,
            readonly=readonly,
            exclusive=exclusive,
            lock_group=lock_group,
            observation_mode=observation_mode,
            parallel_batchable=parallel_batchable,
            preserve_result=preserve_result,
            action_contract=action_contract,
            requires_action_model=requires_action_model,
            uncertain_on_error=uncertain_on_error,
            destructive=destructive,
            idempotent=idempotent,
            open_world=open_world,
            _validate_json_schema=bool(json_schema_extra),
        ),
        handler=function,
        _unbound_method=unbound_method,
    )


def iter_tools(*owners: Any) -> Iterator[Tool]:
    """Collect decorated tools from modules, classes, or instances in definition order.

    Instance tools are bound to their owner. Inherited methods are included
    unless overridden; properties and other descriptors are not evaluated during
    discovery.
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
