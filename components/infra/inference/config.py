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

"""Endpoint and multi-role inference configuration for standalone or RUAInfer setups."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from components.infra.inference.contracts import (
    OPENAI_HTTP_ROLES,
    ModelRole,
    parse_model_role,
)


def _clean_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _clean_url(value: Any) -> str | None:
    text = _clean_optional_str(value)
    if text is None:
        return None
    return text.rstrip("/")


def _normalize_endpoint_url(value: Any, *, flag_name: str) -> str | None:
    text = _clean_optional_str(value)
    if text is None:
        return None
    if "://" not in text and not text.lower().startswith("unix:"):
        text = f"http://{text}"
    if text.lower().startswith("socket://"):
        raise ValueError(
            f"{flag_name} Role-RPC endpoints must use HTTP (http://host:port), got {text!r}"
        )
    return text.rstrip("/")


@dataclass(frozen=True)
class RoleEndpointConfig:
    """Connection settings for one inference role or named override endpoint."""

    role: ModelRole
    url: str | None = None
    protocol: Literal["openai_http", "role_rpc"] | None = None
    model_id: str | None = None
    api_key: str | None = None
    capabilities: tuple[str, ...] = ()
    timeout_s: float | None = None
    prefer_msgpack: bool = True
    allow_shm: bool = True
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        role = parse_model_role(self.role)
        object.__setattr__(self, "role", role)
        cleaned_url = _clean_url(self.url)
        object.__setattr__(self, "url", cleaned_url)
        protocol = self.protocol
        if protocol is None:
            protocol = "openai_http" if role in OPENAI_HTTP_ROLES else "role_rpc"
        if protocol not in {"openai_http", "role_rpc"}:
            raise ValueError(
                f"unsupported protocol {protocol!r}; expected 'openai_http' or 'role_rpc'"
            )
        object.__setattr__(self, "protocol", protocol)
        object.__setattr__(self, "model_id", _clean_optional_str(self.model_id))
        object.__setattr__(self, "api_key", _clean_optional_str(self.api_key))
        object.__setattr__(
            self,
            "capabilities",
            tuple(str(item).strip() for item in self.capabilities if str(item).strip()),
        )
        if self.timeout_s is not None:
            timeout_val = float(self.timeout_s)
            if not math.isfinite(timeout_val) or timeout_val <= 0:
                raise ValueError("timeout_s must be finite and positive")
            object.__setattr__(self, "timeout_s", timeout_val)
        object.__setattr__(self, "extra", dict(self.extra))

    def merged_with(self, override: RoleEndpointConfig | None) -> RoleEndpointConfig:
        """Return a copy of this config overridden by non-empty fields in ``override``."""
        if override is None:
            return self
        if override.role != self.role:
            raise ValueError(
                f"cannot merge {self.role.value!r} endpoint with {override.role.value!r}"
            )
        merged_extra = {**self.extra, **override.extra}
        return replace(
            self,
            url=override.url if override.url is not None else self.url,
            protocol=override.protocol,
            model_id=(
                override.model_id if override.model_id is not None else self.model_id
            ),
            api_key=override.api_key if override.api_key is not None else self.api_key,
            capabilities=(
                override.capabilities if override.capabilities else self.capabilities
            ),
            timeout_s=(
                override.timeout_s if override.timeout_s is not None else self.timeout_s
            ),
            prefer_msgpack=override.prefer_msgpack,
            allow_shm=override.allow_shm,
            extra=merged_extra,
        )


def _endpoint_from_values(
    role: ModelRole,
    *,
    url: Any = None,
    model_id: Any = None,
    api_key: Any = None,
    prefer_msgpack: bool = True,
    allow_shm: bool = True,
) -> RoleEndpointConfig | None:
    cleaned_url = _clean_url(url)
    cleaned_model = _clean_optional_str(model_id)
    cleaned_key = _clean_optional_str(api_key)
    if cleaned_url is None and cleaned_model is None and cleaned_key is None:
        return None
    return RoleEndpointConfig(
        role=role,
        url=cleaned_url,
        model_id=cleaned_model,
        api_key=cleaned_key,
        prefer_msgpack=prefer_msgpack,
        allow_shm=allow_shm,
    )


@dataclass(frozen=True)
class InferenceConfig:
    """Top-level inference configuration supporting direct URLs, RUAInfer manifest, or mixed mode."""

    ruainfer_url: str | None = None
    planner: RoleEndpointConfig | None = None
    observer: RoleEndpointConfig | None = None
    grounder: RoleEndpointConfig | None = None
    segmenter: RoleEndpointConfig | None = None
    am_actor: RoleEndpointConfig | None = None
    custom: RoleEndpointConfig | None = None
    named_endpoints: dict[str, RoleEndpointConfig] = field(default_factory=dict)
    discovery_timeout_s: float = 5.0
    prefer_msgpack: bool = True
    allow_shm: bool = True
    evict_on_turn_end: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "ruainfer_url", _clean_url(self.ruainfer_url))
        if not math.isfinite(self.discovery_timeout_s) or self.discovery_timeout_s <= 0:
            raise ValueError("discovery_timeout_s must be finite and positive")
        cleaned_named: dict[str, RoleEndpointConfig] = {}
        for key, value in self.named_endpoints.items():
            name = str(key).strip()
            if not name:
                raise ValueError("named_endpoints keys must be non-empty strings")
            cleaned_named[name] = value
        object.__setattr__(self, "named_endpoints", cleaned_named)

    def role_config(self, role: str | ModelRole) -> RoleEndpointConfig | None:
        """Return the configured override for ``role``, if any."""
        parsed = parse_model_role(role)
        return getattr(self, parsed.value)

    def with_role(
        self, role: str | ModelRole, endpoint: RoleEndpointConfig | None
    ) -> InferenceConfig:
        """Return a copy of this config with ``role`` replaced by ``endpoint``."""
        parsed = parse_model_role(role)
        if endpoint is not None and endpoint.role != parsed:
            raise ValueError(
                f"endpoint role {endpoint.role.value!r} does not match {parsed.value!r}"
            )
        return replace(self, **{parsed.value: endpoint})

    def has_any_endpoint(self) -> bool:
        """Return True if RUAInfer discovery or any per-role endpoint is configured."""
        return bool(
            self.ruainfer_url
            or self.planner
            or self.observer
            or self.grounder
            or self.segmenter
            or self.am_actor
            or self.custom
            or self.named_endpoints
        )

    @classmethod
    def from_args(cls, args: Any) -> InferenceConfig:
        """Build an :class:`InferenceConfig` from parsed CLI arguments or a mapping."""
        getter = (
            args.get
            if isinstance(args, Mapping)
            else lambda name, default=None: getattr(args, name, default)
        )
        ruainfer_url = _clean_url(getter("ruainfer_url"))
        prefer_msgpack = bool(getter("prefer_msgpack", True))
        allow_shm = bool(getter("allow_shm", True))
        evict_on_turn_end = bool(getter("evict_on_turn_end", True))

        planner_url = _clean_url(getter("planner_url") or getter("base_url"))
        planner_model = _clean_optional_str(getter("planner_model") or getter("model"))
        planner_api_key = _clean_optional_str(getter("planner_api_key"))
        planner = _endpoint_from_values(
            ModelRole.PLANNER,
            url=planner_url,
            model_id=planner_model,
            api_key=planner_api_key,
            prefer_msgpack=prefer_msgpack,
            allow_shm=allow_shm,
        )

        observer_url = _clean_url(getter("observer_url") or getter("observer_base_url"))
        observer_model = _clean_optional_str(getter("observer_model"))
        observer_api_key = _clean_optional_str(getter("observer_api_key"))
        if (
            observer_url is None
            and ruainfer_url is None
            and observer_model is not None
            and planner_url is not None
        ):
            observer_url = planner_url
        observer = _endpoint_from_values(
            ModelRole.OBSERVER,
            url=observer_url,
            model_id=observer_model,
            api_key=observer_api_key,
            prefer_msgpack=prefer_msgpack,
            allow_shm=allow_shm,
        )

        grounder_url = _normalize_endpoint_url(
            getter("grounder_url"), flag_name="--grounder-url"
        ) or _normalize_endpoint_url(
            getter("molmo_endpoint"), flag_name="--molmo-endpoint"
        )
        grounder = _endpoint_from_values(
            ModelRole.GROUNDER,
            url=grounder_url,
            model_id=getter("grounder_model"),
            api_key=getter("grounder_api_key"),
            prefer_msgpack=prefer_msgpack,
            allow_shm=allow_shm,
        )
        segmenter_url = _normalize_endpoint_url(
            getter("segmenter_url"), flag_name="--segmenter-url"
        )
        segmenter = _endpoint_from_values(
            ModelRole.SEGMENTER,
            url=segmenter_url,
            model_id=getter("segmenter_model"),
            api_key=getter("segmenter_api_key"),
            prefer_msgpack=prefer_msgpack,
            allow_shm=allow_shm,
        )
        am_actor_url = _normalize_endpoint_url(
            getter("am_actor_url"), flag_name="--am-actor-url"
        )
        am_actor = _endpoint_from_values(
            ModelRole.AM_ACTOR,
            url=am_actor_url,
            model_id=getter("am_actor_model"),
            api_key=getter("am_actor_api_key"),
            prefer_msgpack=prefer_msgpack,
            allow_shm=allow_shm,
        )
        custom_url = _normalize_endpoint_url(
            getter("custom_url"), flag_name="--custom-url"
        )
        custom = _endpoint_from_values(
            ModelRole.CUSTOM,
            url=custom_url,
            model_id=getter("custom_model"),
            api_key=getter("custom_api_key"),
            prefer_msgpack=prefer_msgpack,
            allow_shm=allow_shm,
        )

        named_endpoints: dict[str, RoleEndpointConfig] = {}
        sam3_url = _normalize_endpoint_url(
            getter("segmenter_sam3_url"), flag_name="--segmenter-sam3-url"
        ) or _normalize_endpoint_url(
            getter("sam3_endpoint"), flag_name="--sam3-endpoint"
        )
        perceive_url = _normalize_endpoint_url(
            getter("segmenter_perceive_url"), flag_name="--segmenter-perceive-url"
        )
        for name, named_url in (
            ("sam3", sam3_url),
            ("perceive", perceive_url),
        ):
            if named_url is not None:
                named_endpoints[name] = RoleEndpointConfig(
                    role=ModelRole.SEGMENTER,
                    url=named_url,
                    prefer_msgpack=prefer_msgpack,
                    allow_shm=allow_shm,
                )

        return cls(
            ruainfer_url=ruainfer_url,
            planner=planner,
            observer=observer,
            grounder=grounder,
            segmenter=segmenter,
            am_actor=am_actor,
            custom=custom,
            named_endpoints=named_endpoints,
            prefer_msgpack=prefer_msgpack,
            allow_shm=allow_shm,
            evict_on_turn_end=evict_on_turn_end,
        )
