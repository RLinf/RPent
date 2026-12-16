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

"""Manifest discovery and runtime InferenceContext resolution."""

from __future__ import annotations

import threading
import urllib.parse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from components.infra.inference.clients import (
    AMActorClient,
    CustomRoleClient,
    GrounderClient,
    SegmenterClient,
)
from components.infra.inference.config import InferenceConfig, RoleEndpointConfig
from components.infra.inference.contracts import (
    ALL_MODEL_ROLES,
    OPENAI_HTTP_ROLES,
    ModelRole,
    parse_model_role,
    split_model_role,
)
from components.infra.inference.transport import (
    RoleRpcTransport,
    http_get_dual_codec,
    http_get_json,
    http_post_dual_codec,
    http_post_json,
)
from rpent.utils.logging import get_logger

MANIFEST_PATH = "/v1/ruainfer/manifest"
logger = get_logger("components.infra.inference.discovery")


class ManifestDiscoveryError(RuntimeError):
    """Raised when fetching or parsing a RUAInfer manifest fails."""


@dataclass(frozen=True)
class RUAInferManifest:
    """Parsed payload from ``GET /v1/ruainfer/manifest``."""

    protocol_version: str
    stack: str
    hardware: str
    roles: dict[ModelRole, RoleEndpointConfig] = field(default_factory=dict)
    named_roles: dict[str, RoleEndpointConfig] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)


def _resolve_role_url(raw_url: str, base_url: str) -> str:
    cleaned = raw_url.strip()
    if cleaned.startswith("/"):
        return urllib.parse.urljoin(
            base_url.rstrip("/") + "/", cleaned.lstrip("/")
        ).rstrip("/")
    return cleaned.rstrip("/")


def _openai_origin_url(url: str) -> str:
    cleaned = url.strip().rstrip("/")
    if cleaned.endswith("/v1"):
        return cleaned[: -len("/v1")]
    return cleaned


def _openai_models_url(url: str) -> str:
    cleaned = url.strip().rstrip("/")
    if cleaned.endswith("/v1"):
        return f"{cleaned}/models"
    return f"{cleaned}/v1/models"


def _parse_manifest_role_entry(
    role: ModelRole,
    entry: Mapping[str, Any],
    *,
    base_url: str,
    prefer_msgpack: bool,
    allow_shm: bool,
) -> RoleEndpointConfig:
    raw_url = entry.get("url")
    if not isinstance(raw_url, str) or not raw_url.strip():
        raise ManifestDiscoveryError(
            f"manifest role {role.value!r} is missing a non-empty 'url'"
        )
    protocol = entry.get("protocol")
    if protocol is None:
        protocol = "openai_http" if role in OPENAI_HTTP_ROLES else "role_rpc"
    caps = entry.get("capabilities") or ()
    return RoleEndpointConfig(
        role=role,
        url=_resolve_role_url(raw_url, base_url),
        protocol=protocol,
        model_id=entry.get("model_id"),
        api_key=entry.get("api_key"),
        capabilities=tuple(str(c) for c in caps),
        prefer_msgpack=prefer_msgpack,
        allow_shm=allow_shm,
        extra=dict(entry.get("extra") or {}),
    )


def fetch_ruainfer_manifest(
    ruainfer_url: str,
    *,
    timeout_s: float = 5.0,
    prefer_msgpack: bool = True,
    allow_shm: bool = True,
) -> RUAInferManifest:
    """Fetch and validate ``GET /v1/ruainfer/manifest`` from ``ruainfer_url``."""
    base = str(ruainfer_url).strip().rstrip("/")
    if not base:
        raise ValueError("ruainfer_url must be non-empty")
    manifest_url = base if base.endswith(MANIFEST_PATH) else f"{base}{MANIFEST_PATH}"
    try:
        status, payload = http_get_json(manifest_url, timeout_s=timeout_s)
    except Exception as exc:
        raise ManifestDiscoveryError(
            f"failed to fetch manifest from {manifest_url}: {exc}"
        ) from exc
    if status != 200:
        raise ManifestDiscoveryError(
            f"manifest request to {manifest_url} returned HTTP {status}: {payload!r}"
        )
    if not isinstance(payload, Mapping) or not isinstance(
        payload.get("roles"), Mapping
    ):
        raise ManifestDiscoveryError(
            f"invalid manifest payload from {manifest_url}: missing 'roles' mapping"
        )

    roles: dict[ModelRole, RoleEndpointConfig] = {}
    named_roles: dict[str, RoleEndpointConfig] = {}
    for raw_key, raw_entry in payload["roles"].items():
        if not isinstance(raw_entry, Mapping):
            raise ManifestDiscoveryError(
                f"manifest role {raw_key!r} must be a mapping, got {type(raw_entry).__name__}"
            )
        key_str = str(raw_key).strip()
        try:
            role, variant = split_model_role(key_str)
        except ValueError as exc:
            raise ManifestDiscoveryError(
                f"invalid role {raw_key!r} in manifest: {exc}"
            ) from exc
        ep = _parse_manifest_role_entry(
            role,
            raw_entry,
            base_url=base,
            prefer_msgpack=prefer_msgpack,
            allow_shm=allow_shm,
        )
        if variant is None:
            roles[role] = ep
        else:
            named_roles[f"{role.value}.{variant}"] = ep

    return RUAInferManifest(
        protocol_version=str(payload.get("protocol_version") or "1.0"),
        stack=str(payload.get("stack") or ""),
        hardware=str(payload.get("hardware") or ""),
        roles=roles,
        named_roles=named_roles,
        extra=dict(payload.get("extra") or {}),
        raw=dict(payload),
    )


class InferenceContext:
    """Resolved runtime endpoints and lazy role clients for an RPent session."""

    def __init__(
        self,
        *,
        config: InferenceConfig,
        manifest: RUAInferManifest | None,
        endpoints: Mapping[ModelRole, RoleEndpointConfig],
        named_endpoints: Mapping[str, RoleEndpointConfig] | None = None,
    ) -> None:
        self.config = config
        self.manifest = manifest
        self.endpoints: dict[ModelRole, RoleEndpointConfig] = dict(endpoints)
        self.named_endpoints: dict[str, RoleEndpointConfig] = dict(
            named_endpoints or {}
        )
        self._lock = threading.Lock()
        self._clients: dict[ModelRole, Any] = {}
        self._named_clients: dict[str, Any] = {}
        self._ruainfer_url = (
            config.ruainfer_url.rstrip("/") if config.ruainfer_url else None
        )
        self._capabilities: frozenset[str] = (
            frozenset(str(c) for c in (manifest.extra.get("capabilities") or ()))
            if manifest is not None
            else frozenset()
        )
        self._control_plane: dict[str, str] = (
            {
                str(k): str(v)
                for k, v in (manifest.extra.get("control_plane") or {}).items()
            }
            if manifest is not None
            and isinstance(manifest.extra.get("control_plane"), Mapping)
            else {}
        )
        self._planner_evict_supported: bool | None = None
        self._closed = False

    @property
    def supports_observation_store(self) -> bool:
        """Return True when connected to a RUAInfer observation ring buffer."""
        return bool(
            self._ruainfer_url
            and (
                "observation_store" in self._capabilities
                or "observations_path" in self._control_plane
            )
        )

    @property
    def supports_media_ingress(self) -> bool:
        """Return True when server-side media decode/resize/compress is advertised."""
        return bool(
            self._ruainfer_url
            and (
                "media_ingress" in self._capabilities or self.supports_observation_store
            )
        )

    @property
    def supports_session_control(self) -> bool:
        """Return True when RUAInfer session abort / stale-drop control plane is active."""
        return bool(
            self._ruainfer_url
            and (
                "session_control" in self._capabilities
                or "request_abort" in self._capabilities
                or "sessions_path" in self._control_plane
            )
        )

    def _control_base_url(self) -> str | None:
        if not self._ruainfer_url:
            return None
        parsed = urllib.parse.urlsplit(self._ruainfer_url)
        if parsed.scheme and parsed.netloc:
            return f"{parsed.scheme}://{parsed.netloc}"
        return self._ruainfer_url

    def put_observation(
        self,
        session_id: str,
        *,
        frames: Sequence[Any] | Mapping[str, Any],
        observation_id: str | None = None,
        seq: int | None = None,
        state: Mapping[str, Any] | None = None,
        timestamp_s: float | None = None,
        max_side: int | None = None,
        timeout_s: float = 5.0,
    ) -> dict[str, Any] | None:
        """Upload observation frames once to RUAInfer and get reusable ``frame_ref``s."""
        if self._closed or not self.supports_observation_store:
            return None
        base = self._control_base_url()
        if not base:
            return None
        obs_path = self._control_plane.get(
            "observations_path", "/v1/ruainfer/observations"
        )
        url = f"{base}{obs_path}"
        payload: dict[str, Any] = {
            "session_id": session_id,
            "frames": frames,
        }
        if observation_id is not None:
            payload["observation_id"] = observation_id
        if seq is not None:
            payload["seq"] = int(seq)
        if state is not None:
            payload["state"] = dict(state)
        if timestamp_s is not None:
            payload["timestamp_s"] = float(timestamp_s)
        if max_side is not None:
            payload["max_side"] = int(max_side)
        try:
            status, body = http_post_dual_codec(
                url,
                payload,
                prefer_msgpack=self.config.prefer_msgpack,
                allow_shm=self.config.allow_shm,
                timeout_s=timeout_s,
            )
            if 200 <= status < 300:
                return body
        except Exception as exc:
            logger.debug("Best-effort put_observation failed (%s): %s", url, exc)
        return None

    def get_observation_window(
        self,
        session_id: str,
        *,
        length: int = 8,
        stride: int = 1,
        camera: str | None = None,
        target_fps: float | None = None,
        include_frames: bool = False,
        timeout_s: float = 5.0,
    ) -> list[dict[str, Any]] | None:
        """Fetch temporal sliding window from RUAInfer ObservationStore."""
        if self._closed or not self.supports_observation_store:
            return None
        base = self._control_base_url()
        if not base:
            return None
        obs_path = self._control_plane.get(
            "observations_path", "/v1/ruainfer/observations"
        )
        sid_q = urllib.parse.quote(session_id, safe="")
        params: dict[str, Any] = {
            "length": int(length),
            "stride": int(stride),
            "include_frames": "1" if include_frames else "0",
        }
        if camera is not None:
            params["camera"] = camera
        if target_fps is not None:
            params["target_fps"] = float(target_fps)
        query = urllib.parse.urlencode(params)
        url = f"{base}{obs_path}/{sid_q}/window?{query}"
        try:
            status, body = http_get_dual_codec(
                url,
                prefer_msgpack=self.config.prefer_msgpack,
                timeout_s=timeout_s,
            )
            if 200 <= status < 300:
                return list(body.get("window", []))
        except Exception as exc:
            logger.debug("Best-effort get_observation_window failed (%s): %s", url, exc)
        return None

    def abort_session(
        self,
        session_id: str,
        *,
        role: str | None = None,
        request_id: str | None = None,
        supersede_group: str | None = None,
        reason: str = "client_abort",
        timeout_s: float = 1.5,
    ) -> dict[str, Any] | None:
        """Best-effort abort of in-flight requests for ``session_id``."""
        if self._closed or not self.supports_session_control:
            return None
        base = self._control_base_url()
        if not base:
            return None
        sessions_path = self._control_plane.get(
            "sessions_path", "/v1/ruainfer/sessions"
        )
        sid_q = urllib.parse.quote(session_id, safe="")
        url = f"{base}{sessions_path}/{sid_q}/abort"
        payload: dict[str, Any] = {"reason": reason}
        if role is not None:
            payload["role"] = role
        if request_id is not None:
            payload["request_id"] = request_id
        if supersede_group is not None:
            payload["supersede_group"] = supersede_group
        try:
            status, body = http_post_dual_codec(
                url,
                payload,
                prefer_msgpack=self.config.prefer_msgpack,
                allow_shm=False,
                timeout_s=timeout_s,
            )
            if 200 <= status < 300:
                return body
        except Exception as exc:
            logger.debug("Best-effort abort_session failed (%s): %s", url, exc)
        return None

    @property
    def planner(self) -> RoleEndpointConfig | None:
        """Resolved ``planner`` OpenAI-HTTP endpoint config, if configured."""
        return self.endpoints.get(ModelRole.PLANNER)

    @property
    def observer(self) -> RoleEndpointConfig | None:
        """Resolved ``observer`` OpenAI-HTTP endpoint config, if configured."""
        return self.endpoints.get(ModelRole.OBSERVER)

    def endpoint(self, role: str | ModelRole) -> RoleEndpointConfig | None:
        """Return resolved :class:`RoleEndpointConfig` for ``role``."""
        return self.endpoints.get(parse_model_role(role))

    def named_endpoint(self, name: str) -> RoleEndpointConfig | None:
        """Return resolved named override endpoint, if registered."""
        if name in self.named_endpoints:
            return self.named_endpoints[name]
        for role in ALL_MODEL_ROLES:
            for sep in (".", ":"):
                candidate = self.named_endpoints.get(f"{role.value}{sep}{name}")
                if candidate is not None:
                    return candidate
        return None

    def _build_rpc_client(self, ep: RoleEndpointConfig) -> Any:
        if not ep.url:
            raise ValueError(
                f"cannot build client for role {ep.role.value!r}: endpoint has no url"
            )
        headers = ep.extra.get("headers") if isinstance(ep.extra, Mapping) else None
        transport = RoleRpcTransport(
            ep.url,
            timeout_s=ep.timeout_s if ep.timeout_s is not None else 120.0,
            prefer_msgpack=ep.prefer_msgpack and self.config.prefer_msgpack,
            allow_shm=ep.allow_shm and self.config.allow_shm,
            api_key=ep.api_key,
            extra_headers=headers if isinstance(headers, Mapping) else None,
        )
        if ep.role == ModelRole.GROUNDER:
            return GrounderClient(transport)
        if ep.role == ModelRole.SEGMENTER:
            return SegmenterClient(transport)
        if ep.role == ModelRole.AM_ACTOR:
            return AMActorClient(transport)
        if ep.role == ModelRole.CUSTOM:
            return CustomRoleClient(transport)
        raise ValueError(f"role {ep.role.value!r} uses OpenAI HTTP, not Role RPC")

    def _get_or_create_role_client(self, role: ModelRole) -> Any | None:
        ep = self.endpoints.get(role)
        if ep is None or not ep.url:
            return None
        with self._lock:
            if self._closed:
                raise RuntimeError("InferenceContext is closed")
            client = self._clients.get(role)
            if client is None:
                client = self._build_rpc_client(ep)
                self._clients[role] = client
            return client

    @property
    def grounder(self) -> GrounderClient | None:
        """Return cached :class:`GrounderClient` for the ``grounder`` role, if configured."""
        return self._get_or_create_role_client(ModelRole.GROUNDER)

    @property
    def segmenter(self) -> SegmenterClient | None:
        """Return cached :class:`SegmenterClient` for the ``segmenter`` role, if configured."""
        return self._get_or_create_role_client(ModelRole.SEGMENTER)

    @property
    def am_actor(self) -> AMActorClient | None:
        """Return cached :class:`AMActorClient` for the ``am_actor`` role, if configured."""
        return self._get_or_create_role_client(ModelRole.AM_ACTOR)

    @property
    def custom(self) -> CustomRoleClient | None:
        """Return cached :class:`CustomRoleClient` for the ``custom`` role, if configured."""
        return self._get_or_create_role_client(ModelRole.CUSTOM)

    def _get_or_create_named_client(self, role: ModelRole, name: str) -> Any | None:
        ep = (
            self.named_endpoints.get(name)
            or self.named_endpoints.get(f"{role.value}.{name}")
            or self.named_endpoints.get(f"{role.value}:{name}")
        )
        if ep is None or not ep.url:
            return self._get_or_create_role_client(role)
        if ep.role != role:
            raise ValueError(
                f"named endpoint {name!r} has role {ep.role.value!r}, expected {role.value!r}"
            )
        cache_key = f"{role.value}.{name}"
        with self._lock:
            if self._closed:
                raise RuntimeError("InferenceContext is closed")
            client = self._named_clients.get(cache_key) or self._named_clients.get(name)
            if client is None:
                client = self._build_rpc_client(ep)
                self._named_clients[cache_key] = client
            return client

    def named_segmenter(self, name: str) -> SegmenterClient | None:
        """Return a named segmenter client (e.g. ``'sam3'``) or fall back to ``self.segmenter``."""
        return self._get_or_create_named_client(ModelRole.SEGMENTER, name)

    def named_grounder(self, name: str) -> GrounderClient | None:
        """Return a named grounder client or fall back to ``self.grounder``."""
        return self._get_or_create_named_client(ModelRole.GROUNDER, name)

    def evict_planner(
        self,
        *,
        episode_id: str | None = None,
        turn: int | None = None,
        session_id: str | None = None,
        mode: str = "whole_round",
        keep_latest: int = 16,
        timeout_s: float = 1.0,
    ) -> bool:
        """Send best-effort turn-end eviction via session control plane or planner ``/evict``."""
        if self._closed or not self.config.evict_on_turn_end:
            return False
        sid = session_id or episode_id
        if sid and self.supports_session_control:
            base = self._control_base_url()
            if base:
                sessions_path = self._control_plane.get(
                    "sessions_path", "/v1/ruainfer/sessions"
                )
                evict_url = (
                    f"{base}{sessions_path}/{urllib.parse.quote(sid, safe='')}/evict"
                )
                payload: dict[str, Any] = {
                    "mode": str(mode),
                    "keep_latest": max(0, int(keep_latest)),
                }
                if episode_id is not None:
                    payload["episode_id"] = episode_id
                if turn is not None:
                    payload["turn"] = int(turn)
                try:
                    status, _ = http_post_dual_codec(
                        evict_url,
                        payload,
                        prefer_msgpack=self.config.prefer_msgpack,
                        allow_shm=False,
                        timeout_s=timeout_s,
                    )
                    if 200 <= status < 300:
                        return True
                except Exception as exc:
                    logger.debug(
                        "Session control evict skipped (%s): %s", evict_url, exc
                    )
        ep = self.planner
        if ep is None or not ep.url:
            return False
        with self._lock:
            if self._planner_evict_supported is False:
                return False

        evict_url = f"{_openai_origin_url(ep.url)}/v1/ruainfer/evict"
        headers: dict[str, str] = {}
        if ep.api_key and ep.api_key != "EMPTY":
            headers["Authorization"] = f"Bearer {ep.api_key}"
        payload: dict[str, Any] = {}
        if mode != "whole_round":
            payload["mode"] = str(mode)
        if episode_id is not None:
            payload["episode_id"] = episode_id
        if turn is not None:
            payload["turn"] = int(turn)

        try:
            status, _ = http_post_json(
                evict_url,
                payload,
                headers=headers,
                timeout_s=timeout_s,
            )
        except Exception as exc:
            logger.debug("Best-effort planner evict skipped (%s): %s", evict_url, exc)
            return False

        if status in {404, 405, 501}:
            with self._lock:
                self._planner_evict_supported = False
            return False
        if 200 <= status < 300:
            with self._lock:
                self._planner_evict_supported = True
            return True
        return False

    def _probe_endpoint_health(
        self,
        ep: RoleEndpointConfig | None,
        *,
        timeout_s: float,
    ) -> dict[str, Any]:
        if ep is None or not ep.url:
            return {
                "ok": False,
                "configured": False,
                "url": None,
                "protocol": ep.protocol if ep else None,
                "model_id": ep.model_id if ep else None,
                "error": "endpoint URL not configured",
            }
        if ep.protocol == "openai_http":
            headers: dict[str, str] = {}
            if ep.api_key and ep.api_key != "EMPTY":
                headers["Authorization"] = f"Bearer {ep.api_key}"
            health_url = f"{_openai_origin_url(ep.url)}/health"
            models_url = _openai_models_url(ep.url)
            try:
                status, payload = http_get_json(
                    health_url, headers=headers, timeout_s=timeout_s
                )
                if status == 404:
                    status, payload = http_get_json(
                        models_url, headers=headers, timeout_s=timeout_s
                    )
                return {
                    "ok": 200 <= status < 300,
                    "configured": True,
                    "url": ep.url,
                    "protocol": ep.protocol,
                    "model_id": ep.model_id,
                    "status": status,
                    "detail": payload,
                }
            except Exception as exc:
                return {
                    "ok": False,
                    "configured": True,
                    "url": ep.url,
                    "protocol": ep.protocol,
                    "model_id": ep.model_id,
                    "error": str(exc),
                }

        transport = RoleRpcTransport(
            ep.url,
            timeout_s=timeout_s,
            prefer_msgpack=ep.prefer_msgpack and self.config.prefer_msgpack,
            allow_shm=False,
            api_key=ep.api_key,
        )
        try:
            health_payload = transport.health(timeout_s=timeout_s)
            return {
                "ok": bool(health_payload.get("ok", True)),
                "configured": True,
                "url": ep.url,
                "protocol": ep.protocol,
                "model_id": ep.model_id,
                "status": 200,
                "detail": health_payload,
            }
        except Exception as exc:
            return {
                "ok": False,
                "configured": True,
                "url": ep.url,
                "protocol": ep.protocol,
                "model_id": ep.model_id,
                "error": str(exc),
            }
        finally:
            transport.close()

    @staticmethod
    def _canonical_named_key(key: str, role: ModelRole) -> str:
        if "." in key or ":" in key:
            return key.replace(":", ".", 1)
        return f"{role.value}.{key}"

    def check_health(
        self,
        roles: Sequence[ModelRole | str] | None = None,
        *,
        timeout_s: float = 5.0,
    ) -> dict[str, dict[str, Any]]:
        """Probe configured role and variant endpoints for readiness and metadata."""
        results: dict[str, dict[str, Any]] = {}
        if roles is None:
            for role in ALL_MODEL_ROLES:
                if role in self.endpoints:
                    results[role.value] = self._probe_endpoint_health(
                        self.endpoints.get(role), timeout_s=timeout_s
                    )
            for key, ep in self.named_endpoints.items():
                display_key = self._canonical_named_key(key, ep.role)
                results[display_key] = self._probe_endpoint_health(
                    ep, timeout_s=timeout_s
                )
            return results

        for raw_role in roles:
            role, variant = split_model_role(raw_role)
            if variant is not None:
                canonical = f"{role.value}.{variant}"
                ep = self.named_endpoint(canonical) or self.named_endpoint(variant)
                if ep is not None and ep.role != role:
                    ep = None
                results[canonical] = self._probe_endpoint_health(
                    ep, timeout_s=timeout_s
                )
                continue

            variants = [
                (key, ep) for key, ep in self.named_endpoints.items() if ep.role == role
            ]
            if role in self.endpoints or not variants:
                results[role.value] = self._probe_endpoint_health(
                    self.endpoints.get(role), timeout_s=timeout_s
                )
            for key, ep in variants:
                display_key = self._canonical_named_key(key, ep.role)
                results[display_key] = self._probe_endpoint_health(
                    ep, timeout_s=timeout_s
                )
        return results

    def close(self) -> None:
        """Close all cached role RPC transports."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            clients = list(self._clients.values()) + list(self._named_clients.values())
            self._clients.clear()
            self._named_clients.clear()
        for client in clients:
            try:
                client.transport.close()
            except Exception:
                pass

    def __enter__(self) -> InferenceContext:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def build_inference_context(config: InferenceConfig) -> InferenceContext:
    """Resolve ``config`` (via optional manifest + per-role overrides) into an :class:`InferenceContext`."""
    manifest: RUAInferManifest | None = None
    if config.ruainfer_url:
        manifest = fetch_ruainfer_manifest(
            config.ruainfer_url,
            timeout_s=config.discovery_timeout_s,
            prefer_msgpack=config.prefer_msgpack,
            allow_shm=config.allow_shm,
        )

    endpoints: dict[ModelRole, RoleEndpointConfig] = {}
    for role in ALL_MODEL_ROLES:
        manifest_ep = manifest.roles.get(role) if manifest is not None else None
        override_ep = config.role_config(role)
        if manifest_ep is not None:
            endpoints[role] = manifest_ep.merged_with(override_ep)
        elif override_ep is not None:
            endpoints[role] = override_ep

    named: dict[str, RoleEndpointConfig] = {}
    if manifest is not None:
        named.update(manifest.named_roles)
    for name, ep in config.named_endpoints.items():
        canonical = (
            name.replace(":", ".", 1)
            if ("." in name or ":" in name)
            else f"{ep.role.value}.{name}"
        )
        if canonical in named:
            named[canonical] = named[canonical].merged_with(ep)
        elif name in named:
            named[name] = named[name].merged_with(ep)
        else:
            named[canonical] = ep

    return InferenceContext(
        config=config,
        manifest=manifest,
        endpoints=endpoints,
        named_endpoints=named,
    )
