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

"""Self-contained RUAInfer wire-protocol transport, manifest discovery, and clients."""

from __future__ import annotations

import atexit
import base64
import io
import json
import math
import mmap
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import weakref
import zlib
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Literal

import imageio.v2 as imageio
import numpy as np

try:
    import httpx as _httpx
except ImportError:  # pragma: no cover - optional dependency
    _httpx = None

try:
    import msgpack as _msgpack
except ImportError:  # pragma: no cover - optional dependency
    _msgpack = None

JSON_MEDIA_TYPE = "application/json"
MSGPACK_V1_MEDIA_TYPE = "application/vnd.ruainfer.msgpack.v1"
DEFAULT_RPC_TIMEOUT_S = 30.0
MANIFEST_PATH = "/v1/ruainfer/manifest"

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_SHM_DIR = Path("/dev/shm")
_SHM_PREFIX = "ruainfer_shm_"
_DEFAULT_SHM_SLOT_BYTES = 4 * 1024 * 1024
_DEFAULT_SHM_NUM_SLOTS = 8
_DEFAULT_SHM_THRESHOLD_BYTES = 64 * 1024


# ---------------------------------------------------------------------------
# Contracts and endpoint configuration
# ---------------------------------------------------------------------------


class ModelRole(str, Enum):
    """Canonical RUAInfer model roles."""

    PLANNER = "planner"
    OBSERVER = "observer"
    GROUNDER = "grounder"
    SEGMENTER = "segmenter"
    AM_ACTOR = "am_actor"
    CUSTOM = "custom"


ALL_MODEL_ROLES: tuple[ModelRole, ...] = tuple(ModelRole)
OPENAI_HTTP_ROLES: frozenset[ModelRole] = frozenset(
    {ModelRole.PLANNER, ModelRole.OBSERVER}
)


def parse_model_role(role: str | ModelRole) -> ModelRole:
    """Normalize a string or :class:`ModelRole` into a :class:`ModelRole`."""
    if isinstance(role, ModelRole):
        return role
    if not isinstance(role, str):
        raise ValueError(f"model role must be a string or ModelRole, got {role!r}")
    normalized = role.strip().lower().replace("-", "_")
    try:
        return ModelRole(normalized)
    except ValueError as exc:
        valid = ", ".join(r.value for r in ALL_MODEL_ROLES)
        raise ValueError(
            f"unknown model role {role!r}; expected one of: {valid}"
        ) from exc


@dataclass(frozen=True)
class GroundResult:
    """Result from ``grounder.ground`` in unified ``[x, y]`` (``[col, row]``) coordinates."""

    found: bool
    point_xy: tuple[float, float] | None = None
    image_size: tuple[int, int] | None = None
    answer: str | None = None
    score: float | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class VerifyResult:
    """Result from ``grounder.verify``."""

    answer: str
    verified: bool | None = None
    confidence: float | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PerceiveFrame:
    """One camera frame input for ``segmenter.perceive``."""

    camera: str
    rgb: np.ndarray | None = None
    valid_depth: np.ndarray | None = None
    frame_ref: str | None = None


@dataclass(frozen=True)
class PerceivedRegion:
    """One detected/classified region returned by ``segmenter.perceive``."""

    score: float
    valid_mask: np.ndarray
    label: dict[str, Any] = field(default_factory=dict)
    matching: dict[str, Any] = field(default_factory=dict)
    image_sector: dict[str, Any] = field(default_factory=dict)
    box_xyxy: tuple[float, float, float, float] | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PerceiveResult:
    """Batched perception output returned by ``segmenter.perceive``."""

    observation_id: str
    frames: tuple[tuple[PerceivedRegion, ...], ...]
    stats: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SegmentResult:
    """Result from ``segmenter.segment`` with ``box_xyxy = [x1, y1, x2, y2]``."""

    found: bool
    score: float | None = None
    box_xyxy: tuple[float, float, float, float] | None = None
    mask: np.ndarray | None = None
    mask_shape: tuple[int, int] | None = None
    reason: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)


def _clean_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _clean_url(value: Any) -> str | None:
    text = _clean_optional_str(value)
    return text.rstrip("/") if text is not None else None


@dataclass(frozen=True)
class RoleEndpointConfig:
    """Connection settings for one RUAInfer role or named endpoint."""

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
        object.__setattr__(self, "url", _clean_url(self.url))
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


# ---------------------------------------------------------------------------
# Dual-codec HTTP/UDS Role-RPC transport with optional msgpack + SHM
# ---------------------------------------------------------------------------


class RoleRpcError(RuntimeError):
    """Raised when a role RPC call fails at transport, protocol, or server level."""

    def __init__(
        self,
        method: str,
        message: str,
        *,
        code: str | None = None,
        status_code: int | None = None,
    ) -> None:
        super().__init__(f"{method}: {message}")
        self.method = method
        self.code = code
        self.status_code = status_code


def is_same_host_url(url: str) -> bool:
    """Return True if ``url`` targets loopback TCP or a local Unix domain socket."""
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme in {"unix", "http+unix"}:
        return True
    return (parsed.hostname or "").lower() in _LOOPBACK_HOSTS


def _split_unix_url(url: str) -> tuple[str, str]:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme == "unix":
        return parsed.path, ""
    if parsed.scheme == "http+unix":
        sock_path = urllib.parse.unquote(parsed.netloc)
        return sock_path, parsed.path.rstrip("/")
    raise ValueError(f"not a unix URL: {url!r}")


def _is_shm_available() -> bool:
    return _SHM_DIR.is_dir() and os.access(_SHM_DIR, os.W_OK | os.X_OK)


def _unlink_path(path_str: str) -> None:
    try:
        os.unlink(path_str)
    except OSError:
        pass


def _validate_shm_name(name: str) -> Path:
    if not name or "/" in name or "\\" in name or name in {".", ".."} or ".." in name:
        raise ValueError(f"unsafe shared-memory handle name: {name!r}")
    return _SHM_DIR / name


class _ShmArena:
    """Thread-safe rotating mmap arena in ``/dev/shm`` for outbound zero-copy arrays."""

    def __init__(
        self,
        *,
        slot_bytes: int = _DEFAULT_SHM_SLOT_BYTES,
        num_slots: int = _DEFAULT_SHM_NUM_SLOTS,
        threshold_bytes: int = _DEFAULT_SHM_THRESHOLD_BYTES,
    ) -> None:
        self._slot_bytes = int(slot_bytes)
        self._num_slots = int(num_slots)
        self._threshold_bytes = max(0, int(threshold_bytes))
        self._total_bytes = self._slot_bytes * self._num_slots
        self._lock = threading.Lock()
        self._next_slot = 0
        self._fd: int | None = None
        self._mm: mmap.mmap | None = None
        self._filename: str | None = None
        self._path: Path | None = None
        self._finalizer: weakref.finalize | None = None
        self._closed = False

    def _ensure_open(self) -> None:
        if self._mm is not None:
            return
        if self._closed:
            raise RuntimeError("SHM arena is closed")
        filename = f"{_SHM_PREFIX}rpent_{os.getpid()}_{uuid.uuid4().hex[:8]}.bin"
        path = _SHM_DIR / filename
        fd = os.open(str(path), os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            os.ftruncate(fd, self._total_bytes)
            mm = mmap.mmap(fd, self._total_bytes, access=mmap.ACCESS_WRITE)
        except Exception:
            os.close(fd)
            _unlink_path(str(path))
            raise
        self._fd = fd
        self._mm = mm
        self._filename = filename
        self._path = path
        self._finalizer = weakref.finalize(self, _unlink_path, str(path))
        atexit.register(_unlink_path, str(path))

    def can_fit(self, array: np.ndarray) -> bool:
        if array.dtype.hasobject or array.dtype.fields is not None:
            return False
        return (
            self._threshold_bytes <= array.nbytes <= self._slot_bytes
            and _is_shm_available()
        )

    def write_array(self, array: np.ndarray) -> dict[str, Any]:
        contiguous = np.ascontiguousarray(array)
        with self._lock:
            self._ensure_open()
            assert self._mm is not None and self._filename is not None
            slot = self._next_slot
            self._next_slot = (self._next_slot + 1) % self._num_slots
            offset = slot * self._slot_bytes
            dst = np.ndarray(
                contiguous.shape,
                dtype=contiguous.dtype,
                buffer=self._mm,
                offset=offset,
            )
            np.copyto(dst, contiguous)
            return {
                "__shm__": True,
                "name": self._filename,
                "offset": int(offset),
                "nbytes": int(contiguous.nbytes),
                "shape": [int(dim) for dim in contiguous.shape],
                "dtype": str(contiguous.dtype),
            }

    def close(self) -> None:
        with self._lock:
            self._closed = True
            mm, self._mm = self._mm, None
            fd, self._fd = self._fd, None
            path, self._path = self._path, None
            self._filename = None
            if mm is not None:
                try:
                    mm.close()
                except Exception:
                    pass
            if fd is not None:
                try:
                    os.close(fd)
                except Exception:
                    pass
            if path is not None:
                _unlink_path(str(path))
            if self._finalizer is not None:
                self._finalizer.detach()
                self._finalizer = None


class _ShmReaderCache:
    """Bounded LRU cache of read-only ``/dev/shm`` mmaps for inbound arrays."""

    def __init__(self, *, max_entries: int = 32) -> None:
        self._max_entries = max(1, int(max_entries))
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, tuple[int, mmap.mmap, int]] = OrderedDict()

    def read_array(self, desc: Mapping[str, Any]) -> np.ndarray:
        name = desc.get("name")
        if not isinstance(name, str):
            raise ValueError("SHM descriptor missing string 'name'")
        path = _validate_shm_name(name)
        dtype = np.dtype(str(desc["dtype"]))
        if dtype.hasobject or dtype.fields is not None:
            raise ValueError(f"unsupported SHM dtype: {dtype}")
        shape = tuple(int(dim) for dim in desc["shape"])
        offset = int(desc.get("offset", 0))
        nbytes = int(
            desc.get("nbytes", int(np.prod(shape, dtype=np.int64)) * dtype.itemsize)
        )
        if offset < 0 or nbytes < 0:
            raise ValueError(f"invalid SHM bounds offset={offset} nbytes={nbytes}")

        with self._lock:
            entry = self._entries.get(name)
            if entry is not None:
                self._entries.move_to_end(name)
                fd, mm, file_size = entry
            else:
                fd = os.open(str(path), os.O_RDONLY)
                try:
                    file_size = os.fstat(fd).st_size
                    mm = mmap.mmap(fd, file_size, access=mmap.ACCESS_READ)
                except Exception:
                    os.close(fd)
                    raise
                self._entries[name] = (fd, mm, file_size)
                while len(self._entries) > self._max_entries:
                    _, (old_fd, old_mm, _) = self._entries.popitem(last=False)
                    try:
                        old_mm.close()
                    except Exception:
                        pass
                    try:
                        os.close(old_fd)
                    except Exception:
                        pass
            if offset + nbytes > file_size:
                raise ValueError(
                    f"SHM slice [{offset}:{offset + nbytes}] exceeds size {file_size}"
                )
            view = np.ndarray(shape, dtype=dtype, buffer=mm, offset=offset)
            return view.copy()

    def close(self) -> None:
        with self._lock:
            entries = list(self._entries.values())
            self._entries.clear()
        for fd, mm, _ in entries:
            try:
                mm.close()
            except Exception:
                pass
            try:
                os.close(fd)
            except Exception:
                pass


def _prepare_wire_value(
    value: Any,
    *,
    binary: bool,
    shm_arena: _ShmArena | None,
) -> Any:
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject or value.dtype.fields is not None:
            raise ValueError("object and structured numpy arrays cannot be serialized")
        contiguous = np.ascontiguousarray(value)
        if binary:
            if shm_arena is not None and shm_arena.can_fit(contiguous):
                return shm_arena.write_array(contiguous)
            return {
                "__ndarray__": True,
                "shape": [int(dim) for dim in contiguous.shape],
                "dtype": str(contiguous.dtype),
                "data": contiguous.tobytes(),
            }
        return {
            "__ndarray__": True,
            "shape": [int(dim) for dim in contiguous.shape],
            "dtype": str(contiguous.dtype),
            "encoding": "base64",
            "data": base64.b64encode(contiguous.tobytes()).decode("ascii"),
        }
    if isinstance(value, np.generic):
        return _prepare_wire_value(value.item(), binary=binary, shm_arena=shm_arena)
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (bytes, bytearray, memoryview)):
        raw_bytes = bytes(value)
        if binary:
            return raw_bytes
        return {
            "__bytes__": True,
            "data": base64.b64encode(raw_bytes).decode("ascii"),
        }
    if isinstance(value, Mapping):
        return {
            str(k): _prepare_wire_value(v, binary=binary, shm_arena=shm_arena)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [
            _prepare_wire_value(item, binary=binary, shm_arena=shm_arena)
            for item in value
        ]
    if isinstance(value, float) and not binary and not math.isfinite(value):
        raise ValueError(f"non-finite float {value!r} cannot be encoded as JSON")
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(f"unsupported RPC wire value type: {type(value).__name__}")


def _restore_wire_value(
    value: Any, *, shm_reader: _ShmReaderCache | None = None
) -> Any:
    if isinstance(value, Mapping):
        if value.get("__shm__") is True:
            reader = shm_reader or _ShmReaderCache(max_entries=1)
            try:
                return reader.read_array(value)
            finally:
                if shm_reader is None:
                    reader.close()
        if "__ndarray__" in value:
            marker = value["__ndarray__"]
            dtype = np.dtype(str(value["dtype"]))
            if dtype.hasobject or dtype.fields is not None:
                raise ValueError(f"unsupported ndarray dtype: {dtype}")
            shape = tuple(int(dim) for dim in value["shape"])
            if marker is True:
                encoding = value.get("encoding")
                raw_data = value["data"]
                if encoding == "list":
                    return np.asarray(raw_data, dtype=dtype).reshape(shape)
                if isinstance(raw_data, (bytes, bytearray)):
                    raw_bytes = bytes(raw_data)
                elif isinstance(raw_data, str):
                    raw_bytes = base64.b64decode(raw_data)
                else:
                    raise ValueError("ndarray payload 'data' must be bytes or str")
                return np.frombuffer(raw_bytes, dtype=dtype).reshape(shape).copy()
            if isinstance(marker, (bytes, bytearray)):
                raw_bytes = bytes(marker)
            elif isinstance(marker, str):
                raw_bytes = base64.b64decode(marker)
            else:
                raise ValueError("invalid __ndarray__ payload")
            return np.frombuffer(raw_bytes, dtype=dtype).reshape(shape).copy()
        if value.get("__bytes__") is True and set(value) <= {"__bytes__", "data"}:
            return base64.b64decode(value["data"])
        return {
            str(k): _restore_wire_value(v, shm_reader=shm_reader)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_restore_wire_value(item, shm_reader=shm_reader) for item in value]
    return value


def _build_httpx_client(base_url: str, timeout_s: float) -> Any:
    assert _httpx is not None
    parsed = urllib.parse.urlsplit(base_url)
    trust_env = not is_same_host_url(base_url)
    if parsed.scheme in {"unix", "http+unix"}:
        sock_path, _ = _split_unix_url(base_url)
        transport = _httpx.HTTPTransport(uds=sock_path)
        return _httpx.Client(
            base_url="http://localhost",
            transport=transport,
            trust_env=False,
            timeout=timeout_s,
        )
    return _httpx.Client(trust_env=trust_env, timeout=timeout_s)


def _http_request_raw(
    *,
    method: str,
    url: str,
    body: bytes | None = None,
    headers: Mapping[str, str] | None = None,
    timeout_s: float = 5.0,
    client: Any = None,
) -> tuple[int, dict[str, str], bytes]:
    req_headers = dict(headers or {})
    if _httpx is not None:
        owned_client = client is None
        active = client if client is not None else _build_httpx_client(url, timeout_s)
        try:
            target = url
            parsed = urllib.parse.urlsplit(url)
            if parsed.scheme in {"unix", "http+unix"}:
                _, base_path = _split_unix_url(url)
                target = base_path or "/"
            resp = active.request(
                method,
                target,
                content=body,
                headers=req_headers,
                timeout=timeout_s,
            )
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            return int(resp.status_code), resp_headers, bytes(resp.content)
        finally:
            if owned_client:
                active.close()

    request = urllib.request.Request(
        url,
        data=body,
        headers=req_headers,
        method=method,
    )
    opener = (
        urllib.request.build_opener(urllib.request.ProxyHandler({}))
        if is_same_host_url(url)
        else urllib.request.build_opener()
    )
    try:
        with opener.open(request, timeout=timeout_s) as resp:
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            return int(resp.status), resp_headers, resp.read()
    except urllib.error.HTTPError as exc:
        resp_headers = (
            {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
        )
        return int(exc.code), resp_headers, exc.read()


def http_get_json(
    url: str,
    *,
    headers: Mapping[str, str] | None = None,
    timeout_s: float = 5.0,
) -> tuple[int, dict[str, Any]]:
    """Send an HTTP GET request and decode a JSON object response."""
    merged_headers = {"Accept": JSON_MEDIA_TYPE, **dict(headers or {})}
    status, _, raw = _http_request_raw(
        method="GET",
        url=url,
        headers=merged_headers,
        timeout_s=timeout_s,
    )
    if not raw:
        return status, {}
    decoded = json.loads(raw.decode("utf-8"))
    return status, decoded if isinstance(decoded, dict) else {"value": decoded}


class RoleRpcTransport:
    """HTTP/UDS Role-RPC client supporting JSON and ``vnd.ruainfer.msgpack.v1`` + SHM."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout_s: float = DEFAULT_RPC_TIMEOUT_S,
        prefer_msgpack: bool = True,
        allow_shm: bool = True,
        api_key: str | None = None,
        extra_headers: Mapping[str, str] | None = None,
    ) -> None:
        cleaned = str(base_url).strip().rstrip("/")
        if not cleaned:
            raise ValueError("base_url must be non-empty")
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout_s must be finite and positive")

        self.base_url = cleaned
        self.timeout_s = float(timeout_s)
        self._same_host = is_same_host_url(cleaned)
        self._allow_shm = bool(allow_shm) and self._same_host and _is_shm_available()
        self._use_msgpack = bool(prefer_msgpack) and _msgpack is not None
        self._negotiated_codec: str | None = (
            None if self._use_msgpack else JSON_MEDIA_TYPE
        )
        self._api_key = (
            api_key.strip() if isinstance(api_key, str) and api_key.strip() else None
        )
        self._extra_headers = {str(k): str(v) for k, v in (extra_headers or {}).items()}
        self._lock = threading.Lock()
        self._closed = False

        parsed = urllib.parse.urlsplit(cleaned)
        if parsed.scheme in {"unix", "http+unix"}:
            _, base_path = _split_unix_url(cleaned)
            self._base_path = base_path
            self._auto_rpc_fallback = not base_path.endswith("/rpc")
            self._rpc_target = (
                base_path if base_path.endswith("/rpc") else f"{base_path}/rpc"
            )
            self._health_target = f"{base_path}/health"
        else:
            path = parsed.path.rstrip("/")
            self._base_path = ""
            if path.endswith("/rpc"):
                self._auto_rpc_fallback = False
                self._rpc_target = cleaned
                root = cleaned[: -len("/rpc")]
                self._health_target = f"{root}/health"
            else:
                self._auto_rpc_fallback = path == ""
                self._rpc_target = f"{cleaned}/rpc"
                self._health_target = f"{cleaned}/health"

        self._http = (
            _build_httpx_client(cleaned, self.timeout_s) if _httpx is not None else None
        )
        self._shm_arena: _ShmArena | None = _ShmArena() if self._allow_shm else None
        self._shm_reader: _ShmReaderCache | None = (
            _ShmReaderCache() if self._same_host and _is_shm_available() else None
        )

    def _auth_headers(self) -> dict[str, str]:
        headers = dict(self._extra_headers)
        if self._api_key and self._api_key != "EMPTY":
            headers.setdefault("Authorization", f"Bearer {self._api_key}")
        return headers

    def _encode_request(
        self,
        method: str,
        kwargs: Mapping[str, Any],
        content_type: str,
    ) -> bytes:
        envelope = {"method": method, "kwargs": dict(kwargs)}
        if content_type == MSGPACK_V1_MEDIA_TYPE:
            assert _msgpack is not None
            prepared = _prepare_wire_value(
                envelope,
                binary=True,
                shm_arena=self._shm_arena,
            )
            return bytes(_msgpack.packb(prepared, use_bin_type=True))
        prepared = _prepare_wire_value(envelope, binary=False, shm_arena=None)
        return json.dumps(prepared).encode("utf-8")

    def _decode_response(
        self, raw: bytes, content_type: str | None, method: str
    ) -> Any:
        ctype = (content_type or JSON_MEDIA_TYPE).split(";", 1)[0].strip().lower()
        if not raw:
            return {}
        try:
            if ctype == MSGPACK_V1_MEDIA_TYPE:
                if _msgpack is None:
                    raise RoleRpcError(
                        method,
                        "server returned msgpack response but msgpack is not installed",
                    )
                unpacked = _msgpack.unpackb(raw, raw=False, strict_map_key=False)
            else:
                unpacked = json.loads(raw.decode("utf-8"))
        except RoleRpcError:
            raise
        except Exception as exc:
            raise RoleRpcError(
                method, f"failed to decode response ({ctype}): {exc}"
            ) from exc
        return _restore_wire_value(unpacked, shm_reader=self._shm_reader)

    def _send_rpc(
        self,
        target: str,
        body: bytes,
        content_type: str,
        timeout_s: float,
    ) -> tuple[int, dict[str, str], bytes]:
        accept = (
            f"{MSGPACK_V1_MEDIA_TYPE}, {JSON_MEDIA_TYPE}"
            if self._use_msgpack and content_type == MSGPACK_V1_MEDIA_TYPE
            else JSON_MEDIA_TYPE
        )
        headers = {
            **self._auth_headers(),
            "Content-Type": content_type,
            "Accept": accept,
        }
        if self._http is not None:
            resp = self._http.post(
                target, content=body, headers=headers, timeout=timeout_s
            )
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            return int(resp.status_code), resp_headers, bytes(resp.content)
        return _http_request_raw(
            method="POST",
            url=target,
            body=body,
            headers=headers,
            timeout_s=timeout_s,
        )

    def call(
        self,
        method: str,
        kwargs: Mapping[str, Any] | None = None,
        *,
        timeout_s: float | None = None,
    ) -> Any:
        """Invoke ``method`` with ``kwargs`` over Role RPC and return the decoded result."""
        if self._closed:
            raise RoleRpcError(method, "transport is closed")
        effective_timeout = self.timeout_s if timeout_s is None else float(timeout_s)
        if not math.isfinite(effective_timeout) or effective_timeout <= 0:
            raise ValueError("timeout_s must be finite and positive")

        kw = dict(kwargs or {})
        with self._lock:
            codec = (
                self._negotiated_codec
                if self._negotiated_codec is not None
                else (MSGPACK_V1_MEDIA_TYPE if self._use_msgpack else JSON_MEDIA_TYPE)
            )
            target = self._rpc_target
            auto_fallback = self._auto_rpc_fallback

        try:
            body = self._encode_request(method, kw, codec)
            status, resp_headers, raw = self._send_rpc(
                target, body, codec, effective_timeout
            )
            if status == 404 and auto_fallback:
                fallback_target = (
                    (self._base_path or "/")
                    if urllib.parse.urlsplit(self.base_url).scheme
                    in {"unix", "http+unix"}
                    else f"{self.base_url}/"
                )
                status, resp_headers, raw = self._send_rpc(
                    fallback_target, body, codec, effective_timeout
                )
                if status != 404:
                    with self._lock:
                        self._rpc_target = fallback_target
                        self._auto_rpc_fallback = False
            if status in {406, 415} and codec == MSGPACK_V1_MEDIA_TYPE:
                codec = JSON_MEDIA_TYPE
                with self._lock:
                    self._negotiated_codec = JSON_MEDIA_TYPE
                    target = self._rpc_target
                body = self._encode_request(method, kw, codec)
                status, resp_headers, raw = self._send_rpc(
                    target, body, codec, effective_timeout
                )
        except RoleRpcError:
            raise
        except Exception as exc:
            raise RoleRpcError(method, f"transport failure: {exc}") from exc

        resp_ctype = resp_headers.get("content-type", "")
        base_resp_ctype = resp_ctype.split(";", 1)[0].strip().lower()
        if base_resp_ctype in {JSON_MEDIA_TYPE, MSGPACK_V1_MEDIA_TYPE}:
            with self._lock:
                self._negotiated_codec = base_resp_ctype

        decoded = self._decode_response(raw, resp_ctype, method)
        if status >= 400:
            if isinstance(decoded, Mapping) and "error" in decoded:
                err = decoded["error"]
                if isinstance(err, Mapping):
                    raise RoleRpcError(
                        method,
                        str(err.get("message") or err),
                        code=str(err["code"]) if err.get("code") is not None else None,
                        status_code=status,
                    )
                raise RoleRpcError(method, str(err), status_code=status)
            raise RoleRpcError(
                method,
                f"HTTP {status}: {decoded!r}",
                status_code=status,
            )

        if isinstance(decoded, Mapping):
            if decoded.get("error") is not None:
                err = decoded["error"]
                if isinstance(err, Mapping):
                    raise RoleRpcError(
                        method,
                        str(err.get("message") or err),
                        code=str(err["code"]) if err.get("code") is not None else None,
                        status_code=status,
                    )
                raise RoleRpcError(method, str(err), status_code=status)
            if decoded.get("ok") is False:
                raise RoleRpcError(
                    method,
                    str(decoded.get("error", "<no error message>")),
                    status_code=status,
                )
            if "result" in decoded:
                return decoded["result"]
        return decoded

    def health(self, *, timeout_s: float = 5.0) -> dict[str, Any]:
        """Query ``GET /health`` on the endpoint."""
        if self._closed:
            raise RoleRpcError("health", "transport is closed")
        headers = {**self._auth_headers(), "Accept": JSON_MEDIA_TYPE}
        try:
            if self._http is not None:
                resp = self._http.get(
                    self._health_target, headers=headers, timeout=timeout_s
                )
                status = int(resp.status_code)
                raw = bytes(resp.content)
            else:
                status, _, raw = _http_request_raw(
                    method="GET",
                    url=self._health_target,
                    headers=headers,
                    timeout_s=timeout_s,
                )
        except Exception as exc:
            raise RoleRpcError("health", f"health check failed: {exc}") from exc
        if status >= 400:
            raise RoleRpcError("health", f"HTTP {status}", status_code=status)
        if not raw:
            return {"ok": True}
        data = json.loads(raw.decode("utf-8"))
        return data if isinstance(data, dict) else {"ok": True, "payload": data}

    def wait_for_ready(
        self, *, timeout_s: float = 30.0, poll_interval_s: float = 0.25
    ) -> dict[str, Any]:
        """Poll ``GET /health`` until the server responds healthy or ``timeout_s`` expires."""
        deadline = time.monotonic() + float(timeout_s)
        last_exc: Exception | None = None
        while True:
            try:
                payload = self.health(
                    timeout_s=min(2.0, max(0.2, deadline - time.monotonic()))
                )
                if payload.get("ok", True):
                    return payload
            except Exception as exc:
                last_exc = exc
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RoleRpcError(
                    "health",
                    f"endpoint {self.base_url} not ready within {timeout_s:g}s: {last_exc}",
                )
            time.sleep(min(poll_interval_s, remaining))

    def close(self) -> None:
        """Close the HTTP client and release SHM resources."""
        if self._closed:
            return
        self._closed = True
        if self._http is not None:
            try:
                self._http.close()
            except Exception:
                pass
        if self._shm_arena is not None:
            self._shm_arena.close()
        if self._shm_reader is not None:
            self._shm_reader.close()

    def __enter__(self) -> RoleRpcTransport:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Manifest discovery (GET /v1/ruainfer/manifest)
# ---------------------------------------------------------------------------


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
    api_key: str | None = None,
) -> RUAInferManifest:
    """Fetch and validate ``GET /v1/ruainfer/manifest`` from ``ruainfer_url``."""
    base = str(ruainfer_url).strip().rstrip("/")
    if not base:
        raise ValueError("ruainfer_url must be non-empty")
    manifest_url = base if base.endswith(MANIFEST_PATH) else f"{base}{MANIFEST_PATH}"
    headers: dict[str, str] = {}
    if isinstance(api_key, str) and api_key.strip() and api_key.strip() != "EMPTY":
        headers["Authorization"] = f"Bearer {api_key.strip()}"
    try:
        status, payload = http_get_json(
            manifest_url, headers=headers or None, timeout_s=timeout_s
        )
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
            role = parse_model_role(key_str)
            ep = _parse_manifest_role_entry(
                role,
                raw_entry,
                base_url=base,
                prefer_msgpack=prefer_msgpack,
                allow_shm=allow_shm,
            )
            roles[role] = ep
        except ValueError:
            prefix = key_str.split(":", 1)[0]
            role = parse_model_role(prefix)
            ep = _parse_manifest_role_entry(
                role,
                raw_entry,
                base_url=base,
                prefer_msgpack=prefer_msgpack,
                allow_shm=allow_shm,
            )
            named_roles[key_str] = ep

    return RUAInferManifest(
        protocol_version=str(payload.get("protocol_version") or "1.0"),
        stack=str(payload.get("stack") or ""),
        hardware=str(payload.get("hardware") or ""),
        roles=roles,
        named_roles=named_roles,
        extra=dict(payload.get("extra") or {}),
        raw=dict(payload),
    )


_BRIDGE_ROLE_LOOKUP: dict[str, tuple[ModelRole, tuple[str, ...]]] = {
    "sam3": (ModelRole.SEGMENTER, ("sam3", "segmenter:sam3")),
    "fast_perception": (
        ModelRole.SEGMENTER,
        (
            "perceive",
            "fast_perception",
            "segmenter:perceive",
            "segmenter:fast_perception",
        ),
    ),
    "molmo": (ModelRole.GROUNDER, ("molmo", "grounder:molmo")),
}


def resolve_bridge_endpoint(
    bridge_role: str,
    *,
    ruainfer_url: str | None = None,
    upstream_url: str | None = None,
    api_key: str | None = None,
    prefer_msgpack: bool = True,
    allow_shm: bool = True,
    discovery_timeout_s: float = 5.0,
) -> RoleEndpointConfig:
    """Resolve the upstream RUAInfer :class:`RoleEndpointConfig` for ``bridge_role``."""
    if bridge_role not in _BRIDGE_ROLE_LOOKUP:
        raise ValueError(
            f"unknown bridge role {bridge_role!r}; expected one of {tuple(_BRIDGE_ROLE_LOOKUP)}"
        )
    target_role, candidate_names = _BRIDGE_ROLE_LOOKUP[bridge_role]
    cleaned_key = _clean_optional_str(api_key)

    if upstream_url and ruainfer_url:
        raise ValueError("pass either ruainfer_url or upstream_url, not both")
    if upstream_url:
        return RoleEndpointConfig(
            role=target_role,
            url=upstream_url,
            api_key=cleaned_key,
            prefer_msgpack=prefer_msgpack,
            allow_shm=allow_shm,
        )
    if not ruainfer_url:
        raise ValueError("either ruainfer_url or upstream_url is required")

    manifest = fetch_ruainfer_manifest(
        ruainfer_url,
        timeout_s=discovery_timeout_s,
        prefer_msgpack=prefer_msgpack,
        allow_shm=allow_shm,
        api_key=cleaned_key,
    )
    ep: RoleEndpointConfig | None = None
    for name in candidate_names:
        if name in manifest.named_roles:
            ep = manifest.named_roles[name]
            break
    if ep is None:
        ep = manifest.roles.get(target_role)
    if ep is None or not ep.url:
        raise ManifestDiscoveryError(
            f"manifest from {ruainfer_url} does not expose a {target_role.value!r} "
            f"endpoint for bridge role {bridge_role!r}"
        )
    if ep.role != target_role:
        raise ManifestDiscoveryError(
            f"manifest endpoint for {bridge_role!r} has role {ep.role.value!r}, "
            f"expected {target_role.value!r}"
        )
    if cleaned_key is not None:
        return RoleEndpointConfig(
            role=ep.role,
            url=ep.url,
            protocol=ep.protocol,
            model_id=ep.model_id,
            api_key=cleaned_key,
            capabilities=ep.capabilities,
            timeout_s=ep.timeout_s,
            prefer_msgpack=prefer_msgpack,
            allow_shm=allow_shm,
            extra=ep.extra,
        )
    return ep


# ---------------------------------------------------------------------------
# Role RPC clients (grounder.*, segmenter.*)
# ---------------------------------------------------------------------------


def _normalize_image_input(
    image: bytes | bytearray | memoryview | np.ndarray,
) -> np.ndarray | bytes:
    if isinstance(image, np.ndarray):
        return np.ascontiguousarray(image)
    if isinstance(image, (bytes, bytearray, memoryview)):
        raw = bytes(image)
        if not raw:
            raise ValueError("image bytes must be non-empty")
        return raw
    raise TypeError(
        f"image must be bytes-like or numpy.ndarray, got {type(image).__name__}"
    )


def _infer_image_size(
    image: bytes | bytearray | memoryview | np.ndarray,
) -> tuple[int, int] | None:
    if isinstance(image, np.ndarray) and image.ndim >= 2:
        return (int(image.shape[1]), int(image.shape[0]))
    if isinstance(image, (bytes, bytearray, memoryview)):
        raw = bytes(image)
        if len(raw) >= 24 and raw[:8] == b"\x89PNG\r\n\x1a\n":
            w = int.from_bytes(raw[16:20], "big")
            h = int.from_bytes(raw[20:24], "big")
            if w > 0 and h > 0:
                return (w, h)
    return None


def _coerce_transport(
    transport_or_endpoint: RoleRpcTransport | RoleEndpointConfig | str,
    *,
    default_timeout_s: float,
) -> tuple[RoleRpcTransport, bool, float]:
    if isinstance(transport_or_endpoint, RoleRpcTransport):
        return transport_or_endpoint, False, default_timeout_s
    if isinstance(transport_or_endpoint, RoleEndpointConfig):
        if not transport_or_endpoint.url:
            raise ValueError(
                f"endpoint config for role {transport_or_endpoint.role.value!r} has no url"
            )
        effective_timeout = (
            transport_or_endpoint.timeout_s
            if transport_or_endpoint.timeout_s is not None
            else default_timeout_s
        )
        transport = RoleRpcTransport(
            transport_or_endpoint.url,
            timeout_s=effective_timeout,
            prefer_msgpack=transport_or_endpoint.prefer_msgpack,
            allow_shm=transport_or_endpoint.allow_shm,
            api_key=transport_or_endpoint.api_key,
        )
        return transport, True, effective_timeout
    if isinstance(transport_or_endpoint, str):
        transport = RoleRpcTransport(
            transport_or_endpoint,
            timeout_s=default_timeout_s,
        )
        return transport, True, default_timeout_s
    raise TypeError(
        "expected RoleRpcTransport, RoleEndpointConfig, or URL string; "
        f"got {type(transport_or_endpoint).__name__}"
    )


def _normalize_box_xyxy(
    raw_box: Any,
) -> tuple[float, float, float, float] | None:
    if raw_box is None:
        return None
    if isinstance(raw_box, np.ndarray):
        raw_box = raw_box.tolist()
    if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
        raise RuntimeError(f"invalid box_xyxy: {raw_box!r}")
    coords = tuple(float(v) for v in raw_box)
    if not all(math.isfinite(v) for v in coords):
        raise RuntimeError(f"non-finite box_xyxy: {raw_box!r}")
    return coords  # type: ignore[return-value]


def _decode_mask_payload(
    raw_mask: Any, *, expected_hw: tuple[int, int] | None = None
) -> np.ndarray:
    if isinstance(raw_mask, np.ndarray):
        arr = np.asarray(raw_mask)
        if arr.ndim == 3:
            arr = arr[0]
        if arr.ndim != 2:
            raise RuntimeError(f"expected 2D mask array, got shape {arr.shape}")
        mask = np.ascontiguousarray(arr > 0, dtype=bool)
        if expected_hw is not None and mask.shape != expected_hw:
            raise RuntimeError(
                f"mask shape {mask.shape} differs from expected {expected_hw}"
            )
        return mask
    if isinstance(raw_mask, list):
        arr = np.asarray(raw_mask)
        if arr.ndim != 2:
            raise RuntimeError(f"expected 2D mask list, got shape {arr.shape}")
        mask = np.ascontiguousarray(arr > 0, dtype=bool)
        if expected_hw is not None and mask.shape != expected_hw:
            raise RuntimeError(
                f"mask shape {mask.shape} differs from expected {expected_hw}"
            )
        return mask
    if isinstance(raw_mask, Mapping) and "shape" in raw_mask and "b64" in raw_mask:
        shape = raw_mask["shape"]
        if (
            not isinstance(shape, (list, tuple))
            or len(shape) != 2
            or any(type(d) is not int or d <= 0 for d in shape)
        ):
            raise RuntimeError(f"invalid packed mask shape: {shape!r}")
        h, w = int(shape[0]), int(shape[1])
        if expected_hw is not None and (h, w) != expected_hw:
            raise RuntimeError(
                f"packed mask shape {(h, w)} differs from expected {expected_hw}"
            )
        expected_nbytes = (h * w + 7) // 8
        compressed = base64.b64decode(str(raw_mask["b64"]).encode("ascii"))
        raw = zlib.decompress(compressed)
        if len(raw) != expected_nbytes:
            raise RuntimeError(
                f"packed mask byte length mismatch: expected {expected_nbytes}, got {len(raw)}"
            )
        bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="little")
        return np.ascontiguousarray(bits[: h * w].reshape((h, w)), dtype=bool)
    if isinstance(raw_mask, str):
        decoded = np.asarray(imageio.imread(io.BytesIO(base64.b64decode(raw_mask))))
        if decoded.ndim == 3:
            decoded = decoded[..., 0]
        mask = np.ascontiguousarray(decoded > 0, dtype=bool)
        if expected_hw is not None and mask.shape != expected_hw:
            raise RuntimeError(
                f"mask shape {mask.shape} differs from expected {expected_hw}"
            )
        return mask
    raise RuntimeError(f"unsupported mask payload type: {type(raw_mask).__name__}")


class _BaseRoleClient:
    """Shared lifecycle wrapper around :class:`RoleRpcTransport`."""

    def __init__(
        self,
        transport_or_endpoint: RoleRpcTransport | RoleEndpointConfig | str,
        *,
        timeout_s: float = DEFAULT_RPC_TIMEOUT_S,
    ) -> None:
        transport, owns, effective_timeout = _coerce_transport(
            transport_or_endpoint, default_timeout_s=timeout_s
        )
        self._transport = transport
        self._owns_transport = owns
        self._timeout_s = float(effective_timeout)

    @property
    def transport(self) -> RoleRpcTransport:
        """Return the underlying :class:`RoleRpcTransport`."""
        return self._transport

    def health(self, *, timeout_s: float = 5.0) -> dict[str, Any]:
        """Query endpoint health."""
        return self._transport.health(timeout_s=timeout_s)

    def wait_for_ready(
        self, *, timeout_s: float = 30.0, poll_interval_s: float = 0.25
    ) -> dict[str, Any]:
        """Poll endpoint health until ready."""
        return self._transport.wait_for_ready(
            timeout_s=timeout_s, poll_interval_s=poll_interval_s
        )

    def close(self) -> None:
        """Close the transport if owned by this client."""
        if self._owns_transport:
            self._transport.close()

    def __enter__(self) -> _BaseRoleClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class GrounderClient(_BaseRoleClient):
    """Client for the RUAInfer ``grounder`` role (``grounder.describe``, ``grounder.ground``, ``grounder.verify``)."""

    def __init__(
        self,
        transport_or_endpoint: RoleRpcTransport | RoleEndpointConfig | str,
        *,
        timeout_s: float = 180.0,
        default_point_mode: Literal[
            "manipulation", "native", "surface"
        ] = "manipulation",
    ) -> None:
        if default_point_mode not in {"manipulation", "native", "surface"}:
            raise ValueError(
                "default_point_mode must be 'manipulation', 'native', or 'surface'"
            )
        super().__init__(transport_or_endpoint, timeout_s=timeout_s)
        self._default_point_mode = default_point_mode

    def describe(self, *, timeout_s: float | None = None) -> dict[str, Any]:
        """Call ``grounder.describe`` and return capability metadata."""
        payload = self._transport.call(
            "grounder.describe",
            timeout_s=self._timeout_s if timeout_s is None else timeout_s,
        )
        return dict(payload) if isinstance(payload, Mapping) else {"raw": payload}

    def ground(
        self,
        image: bytes | bytearray | memoryview | np.ndarray | None = None,
        query: str = "",
        *,
        point_mode: Literal["manipulation", "native", "surface"] | None = None,
        frame_ref: str | None = None,
        timeout_s: float | None = None,
    ) -> GroundResult:
        """Locate ``query`` in ``image`` using unified ``point_xy = (x, y)`` (``(col, row)``)."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("ground requires a non-empty query")
        mode = point_mode if point_mode is not None else self._default_point_mode
        if mode not in {"manipulation", "native", "surface"}:
            raise ValueError(
                "point_mode must be 'manipulation', 'native', or 'surface'"
            )

        call_kwargs: dict[str, Any] = {
            "query": query.strip(),
            "mode": mode,
        }
        if frame_ref is not None:
            call_kwargs["frame_ref"] = frame_ref
        if image is not None:
            call_kwargs["image"] = _normalize_image_input(image)
        elif frame_ref is None:
            raise ValueError("ground requires either 'image' or 'frame_ref'")
        payload = self._transport.call(
            "grounder.ground",
            kwargs=call_kwargs,
            timeout_s=self._timeout_s if timeout_s is None else timeout_s,
        )
        return self._decode_ground_result(
            payload,
            fallback_image_size=(
                _infer_image_size(image) if image is not None else None
            ),
        )

    def verify(
        self,
        image: bytes | bytearray | memoryview | np.ndarray | None = None,
        query: str | None = None,
        *,
        point_xy: Sequence[float | int] | None = None,
        isolated: bool = False,
        frame_ref: str | None = None,
        timeout_s: float | None = None,
    ) -> VerifyResult:
        """Verify candidate identity in ``image`` or ``frame_ref`` against ``query``."""
        kwargs: dict[str, Any] = {
            "query": query.strip()
            if isinstance(query, str) and query.strip()
            else None,
            "isolated": bool(isolated),
        }
        if frame_ref is not None:
            kwargs["frame_ref"] = frame_ref
        if image is not None:
            kwargs["image"] = _normalize_image_input(image)
        elif frame_ref is None:
            raise ValueError("verify requires either 'image' or 'frame_ref'")
        if point_xy is not None:
            if len(point_xy) != 2:
                raise ValueError(f"point_xy must be [x, y], got {point_xy!r}")
            kwargs["point_xy"] = [float(point_xy[0]), float(point_xy[1])]

        payload = self._transport.call(
            "grounder.verify",
            kwargs=kwargs,
            timeout_s=self._timeout_s if timeout_s is None else timeout_s,
        )
        return self._decode_verify_result(payload)

    @staticmethod
    def _decode_ground_result(
        payload: Any, *, fallback_image_size: tuple[int, int] | None = None
    ) -> GroundResult:
        if not isinstance(payload, Mapping):
            raise RuntimeError(f"invalid grounder.ground response: {payload!r}")
        raw = dict(payload)
        raw_size = payload.get("image_size")
        if raw_size is None and isinstance(payload.get("extra"), Mapping):
            raw_size = payload["extra"].get("image_size")
        image_size: tuple[int, int] | None = fallback_image_size
        if raw_size is not None:
            if (
                not isinstance(raw_size, (list, tuple))
                or len(raw_size) != 2
                or any(type(v) is not int or v <= 0 for v in raw_size)
            ):
                raise RuntimeError(f"invalid grounder image_size: {raw_size!r}")
            image_size = (int(raw_size[0]), int(raw_size[1]))

        raw_answer = payload.get("answer")
        if raw_answer is None:
            raw_answer = payload.get("raw_text")
        answer = str(raw_answer) if raw_answer is not None else None

        raw_score = payload.get("score")
        if raw_score is None:
            raw_score = payload.get("confidence")
        score = float(raw_score) if raw_score is not None else None

        raw_point = payload.get("point_xy")
        if raw_point is None:
            found_flag = bool(payload.get("found", False))
            if found_flag:
                raise RuntimeError(
                    "grounder.ground response marked found=True without point_xy"
                )
            return GroundResult(
                found=False,
                point_xy=None,
                image_size=image_size,
                answer=answer,
                score=score,
                raw=raw,
            )

        if isinstance(raw_point, np.ndarray):
            raw_point = raw_point.tolist()
        if not isinstance(raw_point, (list, tuple)) or len(raw_point) != 2:
            raise RuntimeError(f"invalid grounder point_xy: {raw_point!r}")
        try:
            col, row = float(raw_point[0]), float(raw_point[1])
        except (TypeError, ValueError) as exc:
            raise RuntimeError(f"invalid grounder point_xy: {raw_point!r}") from exc
        if not math.isfinite(col) or not math.isfinite(row):
            raise RuntimeError(f"non-finite grounder point_xy: {raw_point!r}")

        found = bool(payload.get("found", True))
        return GroundResult(
            found=found,
            point_xy=(col, row) if found else None,
            image_size=image_size,
            answer=answer,
            score=score,
            raw=raw,
        )

    @staticmethod
    def _decode_verify_result(payload: Any) -> VerifyResult:
        if isinstance(payload, str):
            return VerifyResult(answer=payload, raw={"answer": payload})
        if not isinstance(payload, Mapping):
            raise RuntimeError(f"invalid grounder.verify response: {payload!r}")
        raw = dict(payload)
        verified_raw = payload.get("verified")
        if verified_raw is None:
            verified_raw = payload.get("match")
        verified = bool(verified_raw) if isinstance(verified_raw, bool) else None

        answer_raw = payload.get("answer")
        if answer_raw is None:
            answer_raw = payload.get("reason")
        if answer_raw is None and verified is not None:
            answer_raw = "yes" if verified else "no"
        if not isinstance(answer_raw, str):
            raise RuntimeError(f"invalid grounder.verify answer: {payload!r}")

        conf_raw = payload.get("confidence")
        confidence = float(conf_raw) if conf_raw is not None else None
        return VerifyResult(
            answer=answer_raw,
            verified=verified,
            confidence=confidence,
            raw=raw,
        )


class SegmenterClient(_BaseRoleClient):
    """Client for the RUAInfer ``segmenter`` role (``segmenter.describe``, ``segmenter.perceive``, ``segmenter.segment``)."""

    def __init__(
        self,
        transport_or_endpoint: RoleRpcTransport | RoleEndpointConfig | str,
        *,
        timeout_s: float = 120.0,
    ) -> None:
        super().__init__(transport_or_endpoint, timeout_s=timeout_s)

    def describe(self, *, timeout_s: float | None = None) -> dict[str, Any]:
        """Call ``segmenter.describe`` and return capability metadata."""
        payload = self._transport.call(
            "segmenter.describe",
            timeout_s=self._timeout_s if timeout_s is None else timeout_s,
        )
        return dict(payload) if isinstance(payload, Mapping) else {"raw": payload}

    def perceive(
        self,
        observation_id: str,
        frames: Sequence[PerceiveFrame | Mapping[str, Any] | Any],
        *,
        timeout_s: float | None = None,
    ) -> PerceiveResult:
        """Call ``segmenter.perceive`` across a batch of camera frames."""
        if not isinstance(observation_id, str) or not observation_id.strip():
            raise ValueError("observation_id must be a non-empty string")
        frame_list = list(frames)
        if not frame_list:
            raise ValueError("perceive requires at least one frame")

        wire_frames: list[dict[str, Any]] = []
        expected_shapes: list[tuple[int, int] | None] = []
        for frame in frame_list:
            if isinstance(frame, PerceiveFrame):
                camera = frame.camera
                rgb = (
                    np.ascontiguousarray(frame.rgb, dtype=np.uint8)
                    if frame.rgb is not None
                    else None
                )
                valid_depth = frame.valid_depth
                frame_ref = frame.frame_ref
            elif isinstance(frame, Mapping):
                camera = str(frame.get("camera") or frame.get("camera_id") or "")
                rgb_val = frame.get("rgb")
                if rgb_val is None:
                    rgb_val = frame.get("image")
                frame_ref = frame.get("frame_ref")
                if rgb_val is None and not frame_ref:
                    raise ValueError(
                        "frame mapping requires 'rgb', 'image', or 'frame_ref'"
                    )
                rgb = (
                    np.ascontiguousarray(rgb_val, dtype=np.uint8)
                    if rgb_val is not None
                    else None
                )
                valid_depth = frame.get("valid_depth")
            else:
                camera = str(getattr(frame, "camera"))
                frame_ref = getattr(frame, "frame_ref", None)
                raw_rgb = getattr(frame, "rgb", None)
                rgb = (
                    np.ascontiguousarray(raw_rgb, dtype=np.uint8)
                    if raw_rgb is not None
                    else None
                )
                valid_depth = getattr(frame, "valid_depth", None)
                if valid_depth is None:
                    world_xyz = getattr(frame, "world_xyz", None)
                    if world_xyz is not None:
                        valid_depth = np.isfinite(world_xyz).all(axis=2)

            if rgb is not None:
                if rgb.ndim != 3 or rgb.shape[2] != 3:
                    raise ValueError(f"expected HxWx3 RGB frame, got shape {rgb.shape}")
                expected_shapes.append((int(rgb.shape[0]), int(rgb.shape[1])))
                item: dict[str, Any] = {"camera": camera, "rgb": rgb}
            else:
                if not frame_ref:
                    raise ValueError(f"frame {camera!r} missing 'rgb' and 'frame_ref'")
                expected_shapes.append(None)
                item = {"camera": camera, "frame_ref": str(frame_ref)}
            if valid_depth is not None:
                item["valid_depth"] = np.ascontiguousarray(valid_depth, dtype=bool)
            wire_frames.append(item)

        payload = self._transport.call(
            "segmenter.perceive",
            kwargs={"observation_id": observation_id, "frames": wire_frames},
            timeout_s=self._timeout_s if timeout_s is None else timeout_s,
        )
        return self._decode_perceive_result(
            payload,
            observation_id=observation_id,
            expected_shapes=expected_shapes,
        )

    def segment(
        self,
        image: bytes | bytearray | memoryview | np.ndarray | None = None,
        *,
        text_prompt: str | None = None,
        point_xy: Sequence[float | int] | None = None,
        box_xyxy: Sequence[float | int] | None = None,
        min_score: float = 0.2,
        frame_ref: str | None = None,
        timeout_s: float | None = None,
    ) -> SegmentResult:
        """Segment ``image`` using ``text_prompt``, ``point_xy = [x, y]``, or ``box_xyxy = [x1, y1, x2, y2]``."""
        prompt = text_prompt.strip() if isinstance(text_prompt, str) else None
        has_text = bool(prompt)
        has_point = point_xy is not None
        has_box = box_xyxy is not None
        if not has_text and not has_point and not has_box:
            raise ValueError(
                "segment requires at least one of text_prompt, point_xy, or box_xyxy"
            )
        score_thresh = float(min_score)
        if not 0.0 <= score_thresh <= 1.0:
            raise ValueError("min_score must be between 0 and 1")

        kwargs: dict[str, Any] = {"min_score": score_thresh}
        if frame_ref is not None:
            kwargs["frame_ref"] = frame_ref
        if image is not None:
            kwargs["image"] = _normalize_image_input(image)
        elif frame_ref is None:
            raise ValueError("segment requires either 'image' or 'frame_ref'")
        if has_text:
            kwargs["text_prompt"] = prompt
        if has_point:
            assert point_xy is not None
            if len(point_xy) != 2:
                raise ValueError(
                    f"point_xy must have 2 elements [x, y], got {point_xy!r}"
                )
            x_val, y_val = float(point_xy[0]), float(point_xy[1])
            if not math.isfinite(x_val) or not math.isfinite(y_val):
                raise ValueError(f"point_xy must be finite, got {point_xy!r}")
            kwargs["point_xy"] = [x_val, y_val]
        if has_box:
            assert box_xyxy is not None
            if len(box_xyxy) != 4:
                raise ValueError(
                    f"box_xyxy must have 4 elements [x1, y1, x2, y2], got {box_xyxy!r}"
                )
            coords = [float(v) for v in box_xyxy]
            if not all(math.isfinite(v) for v in coords):
                raise ValueError(f"box_xyxy must be finite, got {box_xyxy!r}")
            kwargs["box_xyxy"] = coords

        payload = self._transport.call(
            "segmenter.segment",
            kwargs=kwargs,
            timeout_s=self._timeout_s if timeout_s is None else timeout_s,
        )
        return self._decode_segment_result(payload)

    @staticmethod
    def _decode_perceive_result(
        payload: Any,
        *,
        observation_id: str,
        expected_shapes: list[tuple[int, int] | None],
    ) -> PerceiveResult:
        if not isinstance(payload, Mapping):
            raise RuntimeError(f"invalid segmenter.perceive response: {payload!r}")
        raw_frames = payload.get("frames")
        if not isinstance(raw_frames, list) or len(raw_frames) != len(expected_shapes):
            raise RuntimeError(
                f"segmenter.perceive returned {len(raw_frames) if isinstance(raw_frames, list) else type(raw_frames).__name__} frames, "
                f"expected {len(expected_shapes)}"
            )
        decoded_frames: list[tuple[PerceivedRegion, ...]] = []
        for expected_hw, raw_regions in zip(expected_shapes, raw_frames, strict=True):
            if not isinstance(raw_regions, list):
                raise RuntimeError(f"invalid region list in perceive: {raw_regions!r}")
            regions: list[PerceivedRegion] = []
            for region in raw_regions:
                if not isinstance(region, Mapping):
                    raise RuntimeError(f"invalid region entry: {region!r}")
                mask = _decode_mask_payload(
                    region["valid_mask"], expected_hw=expected_hw
                )
                regions.append(
                    PerceivedRegion(
                        score=float(region["score"]),
                        valid_mask=mask,
                        label=dict(region.get("label") or {}),
                        matching=dict(region.get("matching") or {}),
                        image_sector=dict(region.get("image_sector") or {}),
                        box_xyxy=_normalize_box_xyxy(region.get("box_xyxy")),
                        raw=dict(region),
                    )
                )
            decoded_frames.append(tuple(regions))
        return PerceiveResult(
            observation_id=str(payload.get("observation_id") or observation_id),
            frames=tuple(decoded_frames),
            stats=dict(payload.get("stats") or {}),
            raw=dict(payload),
        )

    @staticmethod
    def _decode_segment_result(payload: Any) -> SegmentResult:
        if not isinstance(payload, Mapping) or not isinstance(
            payload.get("found"), bool
        ):
            raise RuntimeError(f"invalid segmenter.segment response: {payload!r}")
        raw = dict(payload)
        score = payload.get("score")
        if (
            score is None
            and isinstance(payload.get("scores"), list)
            and payload["scores"]
        ):
            score = payload["scores"][0]
        score_val = float(score) if score is not None else None

        raw_box = payload.get("box_xyxy")
        if (
            raw_box is None
            and isinstance(payload.get("boxes_xyxy"), list)
            and payload["boxes_xyxy"]
        ):
            raw_box = payload["boxes_xyxy"][0]
        box_xyxy = _normalize_box_xyxy(raw_box)

        if not payload["found"]:
            return SegmentResult(
                found=False,
                score=score_val,
                box_xyxy=box_xyxy,
                reason=str(payload.get("reason") or "segmenter found no mask"),
                raw=raw,
            )

        raw_mask = payload.get("mask")
        if raw_mask is None:
            raw_mask = payload.get("masks")
        if raw_mask is None:
            raise RuntimeError(
                "segmenter.segment response marked found=True without mask"
            )
        mask = _decode_mask_payload(raw_mask)
        shape_raw = payload.get("mask_shape")
        if shape_raw is not None:
            if (
                not isinstance(shape_raw, (list, tuple))
                or len(shape_raw) != 2
                or any(type(d) is not int or d <= 0 for d in shape_raw)
            ):
                raise RuntimeError(f"invalid mask_shape: {shape_raw!r}")
            mask_shape = (int(shape_raw[0]), int(shape_raw[1]))
            if mask.shape != mask_shape:
                raise RuntimeError(
                    f"segmenter mask shape mismatch: response={mask_shape}, decoded={mask.shape}"
                )
        else:
            mask_shape = (int(mask.shape[0]), int(mask.shape[1]))

        return SegmentResult(
            found=True,
            score=score_val,
            box_xyxy=box_xyxy,
            mask=mask,
            mask_shape=mask_shape,
            reason=str(payload["reason"])
            if payload.get("reason") is not None
            else None,
            raw=raw,
        )


__all__ = [
    "ALL_MODEL_ROLES",
    "DEFAULT_RPC_TIMEOUT_S",
    "GroundResult",
    "GrounderClient",
    "JSON_MEDIA_TYPE",
    "MANIFEST_PATH",
    "MSGPACK_V1_MEDIA_TYPE",
    "ManifestDiscoveryError",
    "ModelRole",
    "OPENAI_HTTP_ROLES",
    "PerceiveFrame",
    "PerceiveResult",
    "PerceivedRegion",
    "RUAInferManifest",
    "RoleEndpointConfig",
    "RoleRpcError",
    "RoleRpcTransport",
    "SegmentResult",
    "SegmenterClient",
    "VerifyResult",
    "fetch_ruainfer_manifest",
    "is_same_host_url",
    "parse_model_role",
    "resolve_bridge_endpoint",
]
