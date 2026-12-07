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

"""Execute persistent Python cells with a generic proxy to registered tools."""

from __future__ import annotations

import contextlib
import ctypes
import errno
import io
import json
import os
import signal
import sys
import traceback
from collections.abc import Callable
from typing import Any, BinaryIO

MAX_MESSAGE_BYTES = 16 * 1024 * 1024
MAX_OUTPUT_BYTES = 24 * 1024


class _SeccompComparison(ctypes.Structure):
    _fields_ = [
        ("argument", ctypes.c_uint),
        ("operator", ctypes.c_int),
        ("mask", ctypes.c_uint64),
        ("value", ctypes.c_uint64),
    ]


def _restrict_worker(parent_pid: int) -> None:
    """Restrict operations that the filesystem sandbox cannot scope."""
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0 or os.getppid() != parent_pid:
        raise RuntimeError("Cannot bind the Python worker lifetime to RPent")

    seccomp = ctypes.CDLL("libseccomp.so.2")
    seccomp.seccomp_init.argtypes = (ctypes.c_uint32,)
    seccomp.seccomp_init.restype = ctypes.c_void_p
    seccomp.seccomp_release.argtypes = (ctypes.c_void_p,)
    seccomp.seccomp_load.argtypes = (ctypes.c_void_p,)
    seccomp.seccomp_syscall_resolve_name.argtypes = (ctypes.c_char_p,)
    seccomp.seccomp_rule_add_array.argtypes = (
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_uint,
        ctypes.POINTER(_SeccompComparison),
    )
    context = seccomp.seccomp_init(0x7FFF0000)  # SCMP_ACT_ALLOW
    if not context:
        raise RuntimeError("Cannot initialize the Python worker seccomp policy")

    def deny(
        name: str, error: int, comparison: _SeccompComparison | None = None
    ) -> None:
        syscall = seccomp.seccomp_syscall_resolve_name(name.encode("ascii"))
        if (
            syscall != -1
            and seccomp.seccomp_rule_add_array(
                context,
                0x00050000 | error,
                syscall,
                int(comparison is not None),
                ctypes.byref(comparison) if comparison is not None else None,
            )
            < 0
        ):
            raise RuntimeError(f"Cannot restrict Python worker syscall {name}")

    try:
        for syscall in (
            "socket",
            "socketpair",
            "fork",
            "vfork",
            "execve",
            "execveat",
            "ptrace",
            "process_vm_readv",
            "process_vm_writev",
            "pidfd_getfd",
            "unshare",
            "setns",
            "io_uring_setup",
            "kill",
            "tkill",
            "tgkill",
            "pidfd_send_signal",
            "rt_sigqueueinfo",
            "rt_tgsigqueueinfo",
        ):
            deny(syscall, errno.EPERM)
        # Landlock does not restrict file metadata changes.
        for syscall in (
            "chmod",
            "fchmod",
            "fchmodat",
            "fchmodat2",
            "chown",
            "lchown",
            "fchown",
            "fchownat",
            "setxattr",
            "lsetxattr",
            "fsetxattr",
            "removexattr",
            "lremovexattr",
            "fremovexattr",
            "utime",
            "utimes",
            "futimesat",
            "utimensat",
        ):
            deny(syscall, errno.EPERM)
        deny("prctl", errno.EPERM, _SeccompComparison(0, 4, 1, 0))  # PR_SET_PDEATHSIG
        # GLIBC retries clone3 with clone on ENOSYS. Allow threads through clone.
        deny("clone3", errno.ENOSYS)
        deny("clone", errno.EPERM, _SeccompComparison(0, 7, 0x10000, 0))
        if seccomp.seccomp_load(context) < 0:
            raise RuntimeError("Cannot apply the Python worker seccomp policy")
    finally:
        seccomp.seccomp_release(context)


def encode_message(
    message: dict[str, Any], *, default: Callable[[Any], Any] | None = None
) -> bytes:
    """Encode one bounded JSON line for the host or worker."""
    data = json.dumps(message, allow_nan=False, default=default).encode() + b"\n"
    if len(data) > MAX_MESSAGE_BYTES:
        raise ValueError("Code-policy message exceeds the 16 MiB limit")
    return data


def read_message(stream: BinaryIO) -> dict[str, Any]:
    """Read one bounded JSON object, raising EOFError when the pipe closes."""
    data = stream.readline(MAX_MESSAGE_BYTES + 1)
    if not data:
        raise EOFError("Code-policy peer closed its pipe")
    if len(data) > MAX_MESSAGE_BYTES or not data.endswith(b"\n"):
        raise ValueError("Invalid or oversized code-policy message")
    message = json.loads(data)
    if not isinstance(message, dict):
        raise ValueError("Code-policy message must be an object")
    return message


class _Output(io.TextIOBase):
    def __init__(self) -> None:
        self.parts: list[str] = []
        self.remaining = MAX_OUTPUT_BYTES
        self.truncated = False

    def write(self, text: str) -> int:
        encoded = text.encode("utf-8", errors="replace")
        if len(encoded) > self.remaining:
            self.truncated = True
        if self.remaining:
            self.parts.append(
                encoded[: self.remaining].decode("utf-8", errors="ignore")
            )
            self.remaining -= min(self.remaining, len(encoded))
        return len(text)

    def getvalue(self) -> str:
        return "".join(self.parts) + ("\n[output truncated]" if self.truncated else "")


class _Channel:
    def __init__(self) -> None:
        self.input = sys.stdin.buffer
        self.stdout = _Output()
        self.stderr = _Output()
        # Native libraries may write to fd 1. Keep those writes off the protocol.
        self.output = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
        with open(os.devnull, "wb") as sink:
            os.dup2(sink.fileno(), sys.stdout.fileno())

    def send(self, message: dict[str, Any]) -> None:
        self.output.write(encode_message(message, default=_json_value))
        self.output.flush()

    def call(
        self, name: str, arguments: dict[str, Any], *, include_output: bool = False
    ) -> Any:
        message = {"kind": "call", "name": name, "arguments": arguments}
        if name == "finish" or include_output:
            message.update(stdout=self.stdout.getvalue(), stderr=self.stderr.getvalue())
        self.send(message)
        response = read_message(self.input)
        if response.get("kind") != "return":
            raise RuntimeError("Unexpected host response")
        if "error" in response:
            raise RuntimeError(response["error"])
        return _decode_ndarray_markers(response["data"])


_ALLOWED_NDARRAY_KINDS = frozenset({"b", "i", "u", "f"})


def _decode_ndarray_markers(value: Any) -> Any:
    """Decode ``{"__ndarray__": {"dtype", "shape", "b64"}}`` IPC markers to NumPy."""
    if isinstance(value, dict):
        if len(value) == 1 and "__ndarray__" in value:
            spec = value["__ndarray__"]
            if (
                not isinstance(spec, dict)
                or not isinstance(spec.get("dtype"), str)
                or not isinstance(spec.get("shape"), list)
                or not isinstance(spec.get("b64"), str)
            ):
                raise ValueError("Invalid __ndarray__ wire marker")

            import base64
            import binascii
            import math

            import numpy as np

            try:
                dtype = np.dtype(spec["dtype"])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Unsupported ndarray dtype: {spec['dtype']!r}"
                ) from exc
            if (
                dtype.kind not in _ALLOWED_NDARRAY_KINDS
                or dtype.hasobject
                or dtype.fields is not None
                or dtype.itemsize <= 0
            ):
                raise ValueError(f"Disallowed ndarray dtype: {spec['dtype']!r}")

            shape_raw = spec["shape"]
            if not all(type(dim) is int and dim >= 0 for dim in shape_raw):
                raise ValueError(f"Invalid ndarray shape: {shape_raw!r}")
            shape = tuple(shape_raw)
            expected_bytes = math.prod(shape) * dtype.itemsize
            if expected_bytes > MAX_MESSAGE_BYTES:
                raise ValueError(
                    f"ndarray byte size {expected_bytes} exceeds limit {MAX_MESSAGE_BYTES}"
                )

            try:
                raw = base64.b64decode(spec["b64"], validate=True)
            except (binascii.Error, ValueError) as exc:
                raise ValueError(
                    "Invalid base64 payload in __ndarray__ marker"
                ) from exc
            if len(raw) != expected_bytes:
                raise ValueError(
                    f"ndarray byte length mismatch: expected {expected_bytes}, got {len(raw)}"
                )
            return np.frombuffer(raw, dtype=dtype).reshape(shape).copy()
        return {key: _decode_ndarray_markers(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_decode_ndarray_markers(item) for item in value]
    return value


def _json_value(value: Any) -> Any:
    if type(value).__module__.split(".", 1)[0] == "numpy":
        import numpy as np

        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
    raise TypeError(f"Tool arguments cannot serialize {type(value).__name__}")


class _Robot:
    """Resolve registered tool names without robot-specific wrappers."""

    def __init__(
        self,
        channel: _Channel,
        names: list[str],
        *,
        finish_any_tool: bool = False,
    ) -> None:
        self._channel = channel
        self._names = frozenset(names)
        self._finish_any_tool = finish_any_tool

    def __getattr__(self, name: str) -> Any:
        if name not in self._names or name.startswith("_"):
            raise AttributeError(f"No Python robot tool {name!r}")

        def call(**arguments: Any) -> Any:
            return self._channel.call(
                name, arguments, include_output=self._finish_any_tool
            )

        return call

    def __dir__(self) -> list[str]:
        return sorted(self._names)


class _Data:
    """Resolve registered read-only data helper tools as ``data.<name>(...)``."""

    def __init__(
        self,
        channel: _Channel,
        tool_params: dict[str, list[str]],
        *,
        prefix: str = "data_",
    ) -> None:
        self._channel = channel
        self._tool_params = {
            str(key): [str(param) for param in params]
            for key, params in tool_params.items()
        }
        self._prefix = prefix

    def __getattr__(self, name: str) -> Any:
        if name not in self._tool_params or name.startswith("_"):
            raise AttributeError(f"No Python data tool {name!r}")
        param_names = self._tool_params[name]
        full_name = f"{self._prefix}{name}"

        def call(*args: Any, **kwargs: Any) -> Any:
            if len(args) > len(param_names):
                raise TypeError(
                    f"data.{name}() takes at most {len(param_names)} positional "
                    f"argument(s) ({len(args)} given)"
                )
            bound = dict(kwargs)
            for param_name, arg_value in zip(param_names, args):
                if param_name in bound:
                    raise TypeError(
                        f"data.{name}() got multiple values for argument {param_name!r}"
                    )
                bound[param_name] = arg_value
            return self._channel.call(full_name, bound)

        return call

    def __dir__(self) -> list[str]:
        return sorted(self._tool_params)


def main() -> None:
    """Serve sequential cells until the host closes its pipe or kills the worker."""
    if len(sys.argv) != 3:
        raise RuntimeError(
            "Expected the RPent parent process ID and Python package directory"
        )
    _restrict_worker(int(sys.argv[1]))
    sys.path.append(sys.argv[2])
    os.environ["HOME"] = os.getcwd()
    channel = _Channel()
    channel.send({"kind": "ready"})
    namespace: dict[str, Any] = {"__name__": "__policy__"}
    while True:
        try:
            message = read_message(channel.input)
        except EOFError:
            return
        if message.get("kind") != "execute":
            raise ValueError("Expected a Python execution request")
        channel.stdout, channel.stderr = _Output(), _Output()
        namespace["robo"] = _Robot(
            channel,
            message["tools"],
            finish_any_tool=bool(message.get("finish_any_tool", False)),
        )
        data_tools = message.get("data_tools")
        if isinstance(data_tools, dict) and data_tools:
            namespace["data"] = _Data(
                channel,
                data_tools,
                prefix=str(message.get("data_prefix", "data_")),
            )
        else:
            namespace.pop("data", None)
        result: dict[str, Any] = {"exception": None}
        with (
            contextlib.redirect_stdout(channel.stdout),
            contextlib.redirect_stderr(channel.stderr),
        ):
            try:
                filename = message["filename"]
                exec(compile(message["code"], filename, "exec"), namespace)
            except BaseException as exc:
                result["exception"] = {
                    "type": type(exc).__name__,
                    "message": str(exc)[:8000],
                    "traceback": traceback.format_exc(limit=12)[-16000:],
                }
        result.update(
            stdout=channel.stdout.getvalue(), stderr=channel.stderr.getvalue()
        )
        channel.send({"kind": "result", "result": result})


if __name__ == "__main__":
    main()
