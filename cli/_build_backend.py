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

"""Zero-dependency in-tree PEP 517 / PEP 660 build backend for ``rpent-cli``.

Uses only the Python standard library (including a quote-aware fallback reader
for Python 3.10 where ``tomllib`` is not yet in stdlib) so
``uv tool install --offline ./cli`` and ``uv build --offline cli`` succeed
without fetching ``setuptools`` or any other build requirement.
"""

from __future__ import annotations

import base64
import hashlib
import io
import re
import tarfile
import zipfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
PACKAGE_NAME = "rpent_cli"


def _strip_comment(raw_line: str) -> str:
    """Strip a TOML ``#`` comment outside single- and double-quoted strings."""
    quote: str | None = None
    escaped = False
    for idx, ch in enumerate(raw_line):
        if quote == '"':
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                quote = None
        elif quote == "'":
            if ch == "'":
                quote = None
        elif ch in ('"', "'"):
            quote = ch
        elif ch == "#":
            return raw_line[:idx].strip()
    return raw_line.strip()


def _unquote_toml_string(raw: str) -> str | None:
    """Unquote a single- or double-quoted TOML basic/literal string."""
    val = raw.strip()
    if len(val) >= 2 and val[0] == "'" and val[-1] == "'":
        return val[1:-1]
    if len(val) >= 2 and val[0] == '"' and val[-1] == '"':
        inner = val[1:-1]
        out: list[str] = []
        idx = 0
        escapes = {
            "n": "\n",
            "r": "\r",
            "t": "\t",
            '"': '"',
            "\\": "\\",
        }
        while idx < len(inner):
            ch = inner[idx]
            if ch == "\\" and idx + 1 < len(inner):
                nxt = inner[idx + 1]
                out.append(escapes.get(nxt, nxt))
                idx += 2
            else:
                out.append(ch)
                idx += 1
        return "".join(out)
    return None


def _parse_key_value(line: str) -> tuple[str, str] | None:
    """Split a TOML ``key = value`` line respecting quoted keys."""
    quote: str | None = None
    escaped = False
    for idx, ch in enumerate(line):
        if quote == '"':
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                quote = None
        elif quote == "'":
            if ch == "'":
                quote = None
        elif ch in ('"', "'"):
            quote = ch
        elif ch == "=":
            raw_key = line[:idx].strip()
            raw_val = line[idx + 1 :].strip()
            unquoted = _unquote_toml_string(raw_key)
            key = unquoted if unquoted is not None else raw_key
            return key, raw_val
    return None


def _parse_string_array(raw: str) -> list[str]:
    """Parse a TOML array of quoted strings."""
    text = raw.strip()
    if text.startswith("["):
        text = text[1:]
    if text.endswith("]"):
        text = text[:-1]
    items: list[str] = []
    idx = 0
    while idx < len(text):
        ch = text[idx]
        if ch in ('"', "'"):
            quote = ch
            start = idx
            idx += 1
            escaped = False
            while idx < len(text):
                cur = text[idx]
                if quote == '"' and cur == "\\" and not escaped:
                    escaped = True
                    idx += 1
                    continue
                if cur == quote and not escaped:
                    idx += 1
                    break
                escaped = False
                idx += 1
            parsed = _unquote_toml_string(text[start:idx])
            if parsed is not None:
                items.append(parsed)
        else:
            idx += 1
    return items


def _has_unquoted_close_bracket(text: str) -> bool:
    """Return whether ``text`` contains a ``]`` outside quoted string literals."""
    in_quote: str | None = None
    escaped = False
    for ch in text:
        if in_quote is not None:
            if escaped:
                escaped = False
            elif ch == "\\" and in_quote == '"':
                escaped = True
            elif ch == in_quote:
                in_quote = None
            continue
        if ch in ('"', "'"):
            in_quote = ch
        elif ch == "]":
            return True
    return False


def _extract_inline_license_text(value: str) -> str | None:
    """Extract ``text = "..."`` from a TOML inline table with escape awareness."""
    match = re.search(r"\btext\s*=\s*", value)
    if not match:
        return None
    rest = value[match.end() :].lstrip()
    if not rest or rest[0] not in ('"', "'"):
        return None
    quote = rest[0]
    escaped = False
    for idx in range(1, len(rest)):
        ch = rest[idx]
        if escaped:
            escaped = False
            continue
        if ch == "\\" and quote == '"':
            escaped = True
            continue
        if ch == quote:
            return _unquote_toml_string(rest[: idx + 1])
    return None


def _extract_author_names(value: str) -> list[str]:
    """Extract ``name = "..."`` values from a TOML authors array string."""
    names: list[str] = []
    for match in re.finditer(r"\bname\s*=\s*", value):
        rest = value[match.end() :].lstrip()
        if not rest or rest[0] not in ('"', "'"):
            continue
        quote = rest[0]
        escaped = False
        for idx in range(1, len(rest)):
            ch = rest[idx]
            if escaped:
                escaped = False
                continue
            if ch == "\\" and quote == '"':
                escaped = True
                continue
            if ch == quote:
                parsed = _unquote_toml_string(rest[: idx + 1])
                if parsed:
                    names.append(parsed)
                break
    return names


def _parse_pyproject_fallback(text: str) -> dict[str, Any]:
    """Minimal quote-aware TOML reader for ``cli/pyproject.toml`` on Python <3.11."""
    meta: dict[str, Any] = {
        "authors": [],
        "keywords": [],
        "classifiers": [],
        "scripts": {},
        "urls": {},
    }
    section = ""
    pending_array_key: str | None = None
    pending_array_buf: list[str] = []

    for raw_line in text.splitlines():
        line = _strip_comment(raw_line)
        if not line:
            continue
        if pending_array_key is not None:
            pending_array_buf.append(line)
            if _has_unquoted_close_bracket(line):
                joined = " ".join(pending_array_buf)
                if pending_array_key in {"classifiers", "keywords"}:
                    meta[pending_array_key] = _parse_string_array(joined)
                elif pending_array_key == "authors":
                    meta["authors"] = _extract_author_names(joined)
                pending_array_key = None
                pending_array_buf = []
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip()
            continue
        kv = _parse_key_value(line)
        if kv is None:
            continue
        key, val = kv
        if section == "project":
            if key in {"name", "version", "description", "requires-python"}:
                parsed = _unquote_toml_string(val)
                if parsed is not None:
                    meta[key] = parsed
            elif key == "license":
                parsed = _unquote_toml_string(val)
                if parsed is not None:
                    meta["license"] = parsed
                else:
                    lic = _extract_inline_license_text(val)
                    if lic is not None:
                        meta["license"] = lic
            elif key in {"classifiers", "keywords", "authors"}:
                if val.startswith("[") and _has_unquoted_close_bracket(val):
                    if key == "authors":
                        meta["authors"] = _extract_author_names(val)
                    else:
                        meta[key] = _parse_string_array(val)
                elif val.startswith("["):
                    pending_array_key = key
                    pending_array_buf = [val]
        elif section == "project.scripts":
            parsed = _unquote_toml_string(val)
            if parsed is not None:
                meta["scripts"][key] = parsed
        elif section == "project.urls":
            parsed = _unquote_toml_string(val)
            if parsed is not None:
                meta["urls"][key] = parsed

    return meta


def _parse_pyproject() -> dict[str, Any]:
    """Read project metadata, classifiers, URLs, and scripts from ``cli/pyproject.toml``."""
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    try:
        import tomllib  # type: ignore[import-not-found]
    except ModuleNotFoundError:
        return _parse_pyproject_fallback(text)

    data = tomllib.loads(text)
    proj = data["project"]
    lic = proj.get("license", "")
    if isinstance(lic, dict):
        lic = lic.get("text", "")
    authors = [
        str(entry["name"])
        for entry in proj.get("authors", ())
        if isinstance(entry, dict) and entry.get("name")
    ]
    return {
        "name": str(proj["name"]),
        "version": str(proj["version"]),
        "description": str(proj.get("description", "")),
        "requires-python": str(proj.get("requires-python", ">=3.10")),
        "license": str(lic),
        "authors": authors,
        "keywords": [str(item) for item in proj.get("keywords", ())],
        "classifiers": [str(item) for item in proj.get("classifiers", ())],
        "scripts": {str(k): str(v) for k, v in proj.get("scripts", {}).items()},
        "urls": {str(k): str(v) for k, v in proj.get("urls", {}).items()},
    }


def _normalized_dist_name(name: str) -> str:
    return re.sub(r"[-_.]+", "_", name)


def _dist_info_name(meta: dict[str, Any]) -> str:
    return f"{_normalized_dist_name(meta['name'])}-{meta['version']}.dist-info"


def _wheel_filename(meta: dict[str, Any]) -> str:
    return f"{_normalized_dist_name(meta['name'])}-{meta['version']}-py3-none-any.whl"


def _sdist_stem(meta: dict[str, Any]) -> str:
    return f"{_normalized_dist_name(meta['name'])}-{meta['version']}"


def _metadata_bytes(meta: dict[str, Any]) -> bytes:
    readme_path = ROOT / "README.md"
    readme = readme_path.read_text(encoding="utf-8") if readme_path.is_file() else ""
    lines = [
        "Metadata-Version: 2.1",
        f"Name: {meta['name']}",
        f"Version: {meta['version']}",
    ]
    if meta.get("description"):
        lines.append(f"Summary: {meta['description']}")
    if meta.get("requires-python"):
        lines.append(f"Requires-Python: {meta['requires-python']}")
    if meta.get("license"):
        lines.append(f"License: {meta['license']}")
    if meta.get("authors"):
        lines.append(f"Author: {', '.join(meta['authors'])}")
    if meta.get("keywords"):
        lines.append(f"Keywords: {','.join(meta['keywords'])}")
    for classifier in meta.get("classifiers", ()):
        lines.append(f"Classifier: {classifier}")
    for label, url in meta.get("urls", {}).items():
        lines.append(f"Project-URL: {label}, {url}")
    if readme:
        lines.append("Description-Content-Type: text/markdown")
    header = "\n".join(lines) + "\n"
    if readme:
        header += "\n" + readme
    return header.encode("utf-8")


def _wheel_metadata_bytes() -> bytes:
    return (
        "Wheel-Version: 1.0\n"
        "Generator: rpent-cli-in-tree\n"
        "Root-Is-Purelib: true\n"
        "Tag: py3-none-any\n"
    ).encode("utf-8")


def _entry_points_bytes(meta: dict[str, Any]) -> bytes:
    scripts: dict[str, str] = meta.get("scripts", {})
    if not scripts:
        return b""
    lines = ["[console_scripts]"]
    for name, target in scripts.items():
        lines.append(f"{name} = {target}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def _record_line(arcname: str, data: bytes) -> str:
    digest = hashlib.sha256(data).digest()
    encoded = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return f"{arcname},sha256={encoded},{len(data)}"


def _write_dist_info(target_dir: Path, meta: dict[str, Any]) -> str:
    dist_info = _dist_info_name(meta)
    out = target_dir / dist_info
    out.mkdir(parents=True, exist_ok=True)
    (out / "METADATA").write_bytes(_metadata_bytes(meta))
    (out / "WHEEL").write_bytes(_wheel_metadata_bytes())
    entry_points = _entry_points_bytes(meta)
    if entry_points:
        (out / "entry_points.txt").write_bytes(entry_points)
    return dist_info


def _build_wheel_impl(
    wheel_directory: str,
    *,
    editable: bool,
    metadata_directory: str | None = None,
) -> str:
    meta = _parse_pyproject()
    wheel_name = _wheel_filename(meta)
    wheel_path = Path(wheel_directory) / wheel_name
    dist_info = _dist_info_name(meta)

    files: list[tuple[str, bytes]] = []
    if editable:
        pth_name = f"{_normalized_dist_name(meta['name'])}.pth"
        files.append((pth_name, (str(ROOT) + "\n").encode("utf-8")))
    else:
        pkg_dir = ROOT / PACKAGE_NAME
        for path in sorted(pkg_dir.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            rel = path.relative_to(ROOT).as_posix()
            files.append((rel, path.read_bytes()))

    if metadata_directory is not None:
        meta_dir = Path(metadata_directory)
        source_dir = meta_dir / dist_info
        if not source_dir.is_dir():
            candidates = sorted(
                p
                for p in meta_dir.iterdir()
                if p.is_dir() and p.name.endswith(".dist-info")
            )
            if candidates:
                source_dir = candidates[0]
                dist_info = source_dir.name
        if source_dir.is_dir():
            for path in sorted(source_dir.rglob("*")):
                if not path.is_file() or path.name == "RECORD":
                    continue
                rel = path.relative_to(source_dir).as_posix()
                files.append((f"{dist_info}/{rel}", path.read_bytes()))
        else:
            metadata_directory = None

    if metadata_directory is None:
        files.extend(
            [
                (f"{dist_info}/METADATA", _metadata_bytes(meta)),
                (f"{dist_info}/WHEEL", _wheel_metadata_bytes()),
            ]
        )
        entry_points = _entry_points_bytes(meta)
        if entry_points:
            files.append((f"{dist_info}/entry_points.txt", entry_points))

    record_entries = [_record_line(arcname, data) for arcname, data in files]
    record_entries.append(f"{dist_info}/RECORD,,")
    files.append(
        (f"{dist_info}/RECORD", ("\n".join(record_entries) + "\n").encode("utf-8"))
    )

    with zipfile.ZipFile(wheel_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arcname, data in files:
            info = zipfile.ZipInfo(arcname, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, data)
    return wheel_name


def get_requires_for_build_wheel(config_settings: dict | None = None) -> list[str]:
    return []


def get_requires_for_build_sdist(config_settings: dict | None = None) -> list[str]:
    return []


def get_requires_for_build_editable(config_settings: dict | None = None) -> list[str]:
    return []


def prepare_metadata_for_build_wheel(
    metadata_directory: str, config_settings: dict | None = None
) -> str:
    return _write_dist_info(Path(metadata_directory), _parse_pyproject())


def prepare_metadata_for_build_editable(
    metadata_directory: str, config_settings: dict | None = None
) -> str:
    return _write_dist_info(Path(metadata_directory), _parse_pyproject())


def build_wheel(
    wheel_directory: str,
    config_settings: dict | None = None,
    metadata_directory: str | None = None,
) -> str:
    return _build_wheel_impl(
        wheel_directory, editable=False, metadata_directory=metadata_directory
    )


def build_editable(
    wheel_directory: str,
    config_settings: dict | None = None,
    metadata_directory: str | None = None,
) -> str:
    return _build_wheel_impl(
        wheel_directory, editable=True, metadata_directory=metadata_directory
    )


def build_sdist(sdist_directory: str, config_settings: dict | None = None) -> str:
    meta = _parse_pyproject()
    stem = _sdist_stem(meta)
    sdist_name = f"{stem}.tar.gz"
    sdist_path = Path(sdist_directory) / sdist_name

    include_files = [
        ROOT / "pyproject.toml",
        ROOT / "_build_backend.py",
        ROOT / "README.md",
        *sorted((ROOT / PACKAGE_NAME).rglob("*.py")),
    ]

    with tarfile.open(sdist_path, "w:gz") as tf:
        for path in include_files:
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            data = path.read_bytes()
            arcname = f"{stem}/{path.relative_to(ROOT).as_posix()}"
            info = tarfile.TarInfo(name=arcname)
            info.size = len(data)
            info.mtime = 0
            info.mode = 0o644
            tf.addfile(info, io.BytesIO(data))

        pkg_info = _metadata_bytes(meta)
        info = tarfile.TarInfo(name=f"{stem}/PKG-INFO")
        info.size = len(pkg_info)
        info.mtime = 0
        info.mode = 0o644
        tf.addfile(info, io.BytesIO(pkg_info))

    return sdist_name
