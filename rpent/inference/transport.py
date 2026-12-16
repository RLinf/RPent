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

"""Lightweight dual-codec HTTP/UDS RPC transport with optional msgpack + SHM."""

from __future__ import annotations

import atexit
import base64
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
from collections import OrderedDict
from collections.abc import Mapping
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np

try:
    import httpx as _httpx
except ImportError:  # pragma: no cover - optional in core-only envs
    _httpx = None

try:
    import msgpack as _msgpack
except ImportError:  # pragma: no cover - optional in core-only envs
    _msgpack = None

JSON_MEDIA_TYPE = "application/json"
MSGPACK_V1_MEDIA_TYPE = "application/vnd.ruainfer.msgpack.v1"
ALLOW_SHM_HEADER = "X-RUAInfer-Allow-SHM"
DEFAULT_RPC_TIMEOUT_S = 30.0
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_SHM_DIR = Path("/dev/shm")
_SHM_PREFIX = "ruainfer_shm_"
_DEFAULT_SHM_SLOT_BYTES = 4 * 1024 * 1024
_DEFAULT_SHM_NUM_SLOTS = 8
_DEFAULT_SHM_THRESHOLD_BYTES = 64 * 1024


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
    hostname = (parsed.hostname or "").lower()
    return hostname in _LOOPBACK_HOSTS


def _split_unix_url(url: str) -> tuple[str, str]:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme == "unix":
        return parsed.path, ""
    if parsed.scheme == "http+unix":
        sock_path = urllib.parse.unquote(parsed.netloc)
        return sock_path, parsed.path.rstrip("/")
    raise ValueError(f"not a unix URL: {url!r}")


def is_msgpack_available() -> bool:
    """Return True when the optional ``msgpack`` codec is importable."""
    return _msgpack is not None


def is_shm_available() -> bool:
    """Return True when POSIX ``/dev/shm`` is writable for zero-copy arrays."""
    return _SHM_DIR.is_dir() and os.access(_SHM_DIR, os.W_OK | os.X_OK)


_is_shm_available = is_shm_available


def _unlink_path(path_str: str) -> None:
    try:
        os.unlink(path_str)
    except OSError:
        pass


def _validate_shm_name(name: str) -> Path:
    if not name or "/" in name or "\\" in name or name in {".", ".."} or ".." in name:
        raise ValueError(f"unsafe shared-memory handle name: {name!r}")
    return _SHM_DIR / name


class ShmArena:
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
            and is_shm_available()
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


_ShmArena = ShmArena


class ShmReaderCache:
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
    shm_arena: ShmArena | None,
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


def _restore_wire_value(value: Any, *, shm_reader: ShmReaderCache | None = None) -> Any:
    if isinstance(value, Mapping):
        if value.get("__shm__") is True:
            reader = shm_reader or ShmReaderCache(max_entries=1)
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


def normalize_content_type(content_type: str | None) -> str:
    """Normalize an HTTP Content-Type header to JSON or ``vnd.ruainfer.msgpack.v1``."""
    if not content_type:
        return JSON_MEDIA_TYPE
    base = content_type.split(";", 1)[0].strip().lower()
    if base in {JSON_MEDIA_TYPE, MSGPACK_V1_MEDIA_TYPE}:
        return base
    raise ValueError(f"unsupported Content-Type: {content_type!r}")


def negotiate_accept_content_type(accept: str | None, *, default: str) -> str:
    """Select JSON or ``vnd.ruainfer.msgpack.v1`` from an HTTP Accept header."""
    if not accept:
        return default
    for part in accept.split(","):
        media = part.split(";", 1)[0].strip().lower()
        if media == MSGPACK_V1_MEDIA_TYPE and _msgpack is not None:
            return MSGPACK_V1_MEDIA_TYPE
        if media == JSON_MEDIA_TYPE:
            return JSON_MEDIA_TYPE
        if media in {"*/*", "application/*"}:
            return default
    return default


def encode_wire_payload(
    value: Any,
    content_type: str,
    *,
    shm_arena: ShmArena | None = None,
) -> bytes:
    """Encode an RPC request/response payload as JSON or msgpack+SHM bytes."""
    if content_type == MSGPACK_V1_MEDIA_TYPE:
        if _msgpack is None:
            raise ValueError("msgpack codec is unavailable")
        prepared = _prepare_wire_value(value, binary=True, shm_arena=shm_arena)
        return bytes(_msgpack.packb(prepared, use_bin_type=True))
    prepared = _prepare_wire_value(value, binary=False, shm_arena=None)
    return json.dumps(prepared, allow_nan=False).encode("utf-8")


def decode_wire_payload(
    raw: bytes,
    content_type: str,
    *,
    shm_reader: ShmReaderCache | None = None,
) -> Any:
    """Decode JSON or msgpack+SHM bytes into Python/NumPy values."""
    ctype = content_type.split(";", 1)[0].strip().lower()
    if ctype == MSGPACK_V1_MEDIA_TYPE:
        if _msgpack is None:
            raise ValueError("msgpack codec is unavailable")
        unpacked = _msgpack.unpackb(raw, raw=False, strict_map_key=False)
    else:
        unpacked = json.loads(raw.decode("utf-8"))
    return _restore_wire_value(unpacked, shm_reader=shm_reader)


_ShmReaderCache = ShmReaderCache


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


def _normalize_http_origin_and_base(url: str) -> tuple[str, str]:
    parsed = urllib.parse.urlsplit(url.strip())
    if parsed.scheme in {"unix", "http+unix"}:
        _, base_path = _split_unix_url(url.strip())
        return "http://localhost", base_path
    origin_and_path = url.strip().rstrip("/")
    return origin_and_path, ""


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


def http_post_json(
    url: str,
    payload: Mapping[str, Any],
    *,
    headers: Mapping[str, str] | None = None,
    timeout_s: float = 2.0,
) -> tuple[int, dict[str, Any]]:
    """Send an HTTP POST request with JSON body and decode a JSON object response."""
    merged_headers = {
        "Content-Type": JSON_MEDIA_TYPE,
        "Accept": JSON_MEDIA_TYPE,
        **dict(headers or {}),
    }
    body = json.dumps(payload).encode("utf-8")
    status, _, raw = _http_request_raw(
        method="POST",
        url=url,
        body=body,
        headers=merged_headers,
        timeout_s=timeout_s,
    )
    if not raw:
        return status, {}
    try:
        decoded = json.loads(raw.decode("utf-8"))
    except ValueError:
        return status, {"raw_text": raw.decode("utf-8", errors="replace")}
    return status, decoded if isinstance(decoded, dict) else {"value": decoded}


def _dual_decode_response(raw: bytes, resp_ctype: str) -> dict[str, Any]:
    if not raw:
        return {}
    if MSGPACK_V1_MEDIA_TYPE in resp_ctype and _msgpack is not None:
        unpacked = _msgpack.unpackb(raw, raw=False, strict_map_key=False)
        restored = _restore_wire_value(unpacked, shm_reader=None)
        return restored if isinstance(restored, dict) else {"value": restored}
    try:
        decoded = json.loads(raw.decode("utf-8"))
        restored = _restore_wire_value(decoded, shm_reader=None)
        return restored if isinstance(restored, dict) else {"value": restored}
    except ValueError:
        return {"raw_text": raw.decode("utf-8", errors="replace")}


def http_get_dual_codec(
    url: str,
    *,
    prefer_msgpack: bool = True,
    headers: Mapping[str, str] | None = None,
    timeout_s: float = 5.0,
) -> tuple[int, dict[str, Any]]:
    """Send an HTTP GET negotiating ``vnd.ruainfer.msgpack.v1`` or JSON."""
    use_msgpack = bool(prefer_msgpack and _msgpack is not None)
    accept = MSGPACK_V1_MEDIA_TYPE if use_msgpack else JSON_MEDIA_TYPE
    merged_headers = {"Accept": accept, **dict(headers or {})}
    status, resp_headers, raw = _http_request_raw(
        method="GET",
        url=url,
        headers=merged_headers,
        timeout_s=timeout_s,
    )
    resp_ctype = str(
        resp_headers.get("Content-Type")
        or resp_headers.get("content-type")
        or JSON_MEDIA_TYPE
    )
    return status, _dual_decode_response(raw, resp_ctype)


def http_post_dual_codec(
    url: str,
    payload: Mapping[str, Any],
    *,
    prefer_msgpack: bool = True,
    allow_shm: bool = True,
    headers: Mapping[str, str] | None = None,
    timeout_s: float = 10.0,
) -> tuple[int, dict[str, Any]]:
    """Send an HTTP POST using msgpack+SHM when supported, else JSON."""
    use_msgpack = bool(prefer_msgpack and _msgpack is not None)
    media_type = MSGPACK_V1_MEDIA_TYPE if use_msgpack else JSON_MEDIA_TYPE
    shm_arena = (
        _ShmArena()
        if (use_msgpack and allow_shm and is_same_host_url(url) and _is_shm_available())
        else None
    )
    try:
        prepared = _prepare_wire_value(
            dict(payload), binary=use_msgpack, shm_arena=shm_arena
        )
        body = (
            bytes(_msgpack.packb(prepared, use_bin_type=True))
            if use_msgpack
            else json.dumps(prepared).encode("utf-8")
        )
        merged_headers = {
            "Content-Type": media_type,
            "Accept": media_type,
            **dict(headers or {}),
        }
        status, resp_headers, raw = _http_request_raw(
            method="POST",
            url=url,
            body=body,
            headers=merged_headers,
            timeout_s=timeout_s,
        )
    finally:
        if shm_arena is not None:
            shm_arena.close()
    resp_ctype = str(
        resp_headers.get("Content-Type")
        or resp_headers.get("content-type")
        or JSON_MEDIA_TYPE
    )
    return status, _dual_decode_response(raw, resp_ctype)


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
        return encode_wire_payload(
            {"method": method, "kwargs": dict(kwargs)},
            content_type,
            shm_arena=self._shm_arena,
        )

    def _decode_response(
        self, raw: bytes, content_type: str | None, method: str
    ) -> Any:
        ctype = (content_type or JSON_MEDIA_TYPE).split(";", 1)[0].strip().lower()
        if not raw:
            return {}
        if ctype == MSGPACK_V1_MEDIA_TYPE and _msgpack is None:
            raise RoleRpcError(
                method,
                "server returned msgpack response but msgpack is not installed",
            )
        try:
            return decode_wire_payload(raw, ctype, shm_reader=self._shm_reader)
        except RoleRpcError:
            raise
        except Exception as exc:
            raise RoleRpcError(
                method, f"failed to decode response ({ctype}): {exc}"
            ) from exc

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
        if self._allow_shm:
            headers[ALLOW_SHM_HEADER] = "1"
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
        self,
        *,
        timeout_s: float = 30.0,
        poll_interval_s: float = 0.25,
        daemon: Any | None = None,
    ) -> dict[str, Any]:
        """Poll ``GET /health`` until the server responds healthy or ``timeout_s`` expires."""
        deadline = time.monotonic() + float(timeout_s)
        last_exc: Exception | None = None
        while True:
            if daemon is not None:
                rc = daemon.poll()
                if rc is not None:
                    detail = (
                        last_exc if last_exc is not None else "no health attempt yet"
                    )
                    raise RoleRpcError(
                        "health",
                        f"{daemon.name} exited with code {rc} before becoming ready; "
                        f"check its log. last health error: {detail}",
                    )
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
