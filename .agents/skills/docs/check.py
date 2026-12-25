#!/usr/bin/env python3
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

"""Check changed RPent docs: build, markup, symbols, links, parity, tabs, and writing.

Usage::

    python3 .agents/skills/docs/check.py              # docs changed against main
    python3 .agents/skills/docs/check.py FILE_OR_DIR  # specific pages or directories
    python3 .agents/skills/docs/check.py --no-build   # skip the Sphinx build
    python3 .agents/skills/docs/check.py --check-urls # also HTTP-probe external image URLs

Page findings count only on lines the change adds (``--all-lines`` counts every
line); the build always covers both trees. The build runs in the active Python
when Sphinx and RPent's docs extensions are already installed, or provisions
``DOCS_VENV`` (default ``<repo>/.docs-venv``) from ``docs/requirements.txt``.
"""

from __future__ import annotations

import ipaddress
import os
import re
import socket
import subprocess
import sys
import tempfile
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

sys.dont_write_bytecode = True

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import check_doc_symbols  # noqa: E402
import route  # noqa: E402
from build_docs import build, ensure_venv  # noqa: E402

REQUIREMENTS = route.REPO_ROOT / "docs" / "requirements.txt"


def _venv_python(venv_dir: Path) -> Path:
    return venv_dir / "bin" / "python"


def _git_common_dir(root: Path) -> Path | None:
    res = subprocess.run(
        ["git", "rev-parse", "--git-common-dir"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        return None
    common = res.stdout.strip()
    if not common:
        return None
    common_path = Path(common)
    if not common_path.is_absolute():
        common_path = (root / common_path).resolve()
    return common_path


def _default_docs_venv(repo_root: Path | None = None) -> Path:
    """Resolve ``DOCS_VENV``, preferring local ``.docs-venv`` then main-worktree ``.docs-venv``."""
    explicit = os.environ.get("DOCS_VENV")
    if explicit:
        return Path(explicit)
    root = repo_root or route.REPO_ROOT
    local = root / ".docs-venv"
    if _venv_python(local).is_file():
        return local
    common_path = _git_common_dir(root)
    if common_path is not None:
        shared = common_path.parent / ".docs-venv"
        if _venv_python(shared).is_file():
            return shared
    return local


VENV = _default_docs_venv()


def _find_existing_docutils_python(repo_root: Path | None = None) -> Path | None:
    """Probe existing local or main-worktree venvs for ``docutils`` without invoking ``uv``."""
    root = repo_root or route.REPO_ROOT
    candidates: list[Path] = [_default_docs_venv(root)]
    for rel in (".docs-venv", ".venv-dev", ".venv"):
        candidates.append(root / rel)
    common_path = _git_common_dir(root)
    if common_path is not None:
        shared_root = common_path.parent
        for rel in (".docs-venv", ".venv-dev", ".venv"):
            candidates.append(shared_root / rel)

    current_exe = Path(sys.executable).resolve()
    seen: set[Path] = set()
    for venv_dir in candidates:
        py = _venv_python(venv_dir)
        if not py.is_file():
            continue
        resolved = py.resolve()
        if resolved == current_exe or resolved in seen:
            continue
        seen.add(resolved)
        probe = subprocess.run(
            [str(py), "-c", "import docutils"],
            capture_output=True,
            text=True,
            check=False,
        )
        if probe.returncode == 0:
            return py
    return None


def _ensure_docutils(argv: list[str] | None, *, allow_create: bool = True) -> bool:
    """Ensure ``docutils`` is available, re-execing into a docs venv when needed.

    When ``allow_create`` is False (``--no-build``), probes existing local and
    main-worktree venvs without running ``uv`` and returns False with a
    ``skipped:`` notice if no environment with ``docutils`` is present.
    """
    try:
        import docutils  # noqa: F401

        return True
    except (
        ImportError
    ):  # pragma: no cover - re-exec into docs venv when docutils missing
        if not allow_create:
            python = _find_existing_docutils_python()
            if python is not None:
                args = sys.argv[1:] if argv is None else argv
                os.execv(str(python), [str(python), __file__, *args])
            print(
                "skipped: docutils not installed "
                "(install docs/requirements.txt or run docs/check.py without --no-build to create .docs-venv)"
            )
            return False
        explicit = bool(os.environ.get("DOCS_VENV"))
        python = ensure_venv(VENV, REQUIREMENTS, explicit=explicit)
        args = sys.argv[1:] if argv is None else argv
        os.execv(str(python), [str(python), __file__, *args])
        return False


LANGS = {"docs/source-en/": "docs/source-zh/", "docs/source-zh/": "docs/source-en/"}
PAIRED_ROOT_DOCS = {
    "README.md": "README.zh-CN.md",
    "README.zh-CN.md": "README.md",
    "CONTRIBUTING.md": "CONTRIBUTING_zh.md",
    "CONTRIBUTING_zh.md": "CONTRIBUTING.md",
}
SHARED_TEMPLATES = (
    "_templates/layout.html",
    "_templates/global-sidebar-nav.html",
    "_templates/sidebar-brand.html",
    "_templates/sidebar-tools.html",
)
RTD_LINK = re.compile(r"rpent\.readthedocs\.io/(?:en|zh-cn)/latest/rst_source/")
WARNING_AT = re.compile(
    r"^(?P<path>/[^:\s]+)(?::(?P<line>\d+))?: (?:WARNING|ERROR|SEVERE): "
)
LIST_MARKER = re.compile(r"^(?:\* -|[-*+]|#\.|\d+\.)\s+")
TABLE_BORDER = re.compile(r"^\s*=+(?:\s+=+)+\s*$")
TAB_SET_LINE = re.compile(r"^\s*\.\.\s+tab-set::", re.MULTILINE)
TAB_ITEM_LINE = re.compile(r"^\s*\.\.\s+tab-item::", re.MULTILINE)
RST_IMAGE_URL = re.compile(
    r"^\s*(?:\.\.\s+(?:figure|image)::|:img-top:)\s+(https?://\S+)\s*$"
)
MD_IMAGE_URL = re.compile(
    r"""(?:<img\b[^>]*\bsrc=["'](https?://[^"']+)["']|!\[[^\]]*\]\((https?://[^)\s]+)\))"""
)
GITHUB_RAW_REDIRECT = re.compile(r"^https?://github\.com/[^/\s]+/[^/\s]+/raw/")
HEADING_UNDERLINE = re.compile(r"^([=\-~^\"'`#*+])\1{2,}\s*$")


def relative(path: str, root: Path | None = None) -> str:
    """A path relative to the repository when it lies inside it."""
    base = root or route.REPO_ROOT
    try:
        return Path(path).resolve().relative_to(base).as_posix()
    except ValueError:
        return path


def counterpart(path: str) -> str | None:
    """The other language's file for a docs page, README, or CONTRIBUTING guide."""
    if path in PAIRED_ROOT_DOCS:
        return PAIRED_ROOT_DOCS[path]
    for prefix, other in LANGS.items():
        if path.startswith(prefix):
            return other + path[len(prefix) :]
    return None


def _expand_file_args(files: list[str], root: Path | None = None) -> list[str]:
    """Expand directory arguments into ``*.rst`` and shared ``_templates/*.html`` files."""
    base = root.resolve() if root is not None else Path.cwd().resolve()
    expanded: list[str] = []
    for raw in files:
        candidate = Path(raw)
        if not candidate.is_absolute():
            candidate = base / candidate
        if candidate.is_dir():
            matched = sorted(
                {
                    *candidate.rglob("*.rst"),
                    *(
                        p
                        for p in candidate.rglob("*.html")
                        if any(
                            p.as_posix().endswith(suffix) for suffix in SHARED_TEMPLATES
                        )
                    ),
                }
            )
            for p in matched:
                resolved = p.resolve()
                expanded.append(
                    resolved.relative_to(base).as_posix()
                    if root is not None
                    else str(resolved)
                )
        else:
            expanded.append(str(candidate.resolve()) if root is None else raw)
    return expanded


def check_parity(
    changes: list[route.Change] | tuple[route.Change, ...],
    root: Path | None = None,
) -> list[route.Finding]:
    """Check EN/ZH page pairing, conf.py pairing, and shared template byte parity."""
    base = root or route.REPO_ROOT
    changed = {c.path for c in changes}
    findings: list[route.Finding] = []
    checked_shared: set[str] = set()
    for change in changes:
        other = counterpart(change.path)
        is_conf = change.path in ("docs/source-en/conf.py", "docs/source-zh/conf.py")
        is_shared_tpl = any(change.path.endswith(s) for s in SHARED_TEMPLATES)
        if other is None or (
            not change.path.endswith((".rst", ".md"))
            and not is_conf
            and not is_shared_tpl
        ):
            continue
        exists = (base / other).exists()
        if change.status == "D" and exists and other not in changed:
            findings.append(
                route.Finding(
                    "major",
                    change.path,
                    None,
                    "docs/parity",
                    f"deleted, but {other} still exists",
                )
            )
        elif change.status != "D" and not exists:
            findings.append(
                route.Finding(
                    "major", change.path, None, "docs/parity", f"{other} does not exist"
                )
            )
        elif change.status != "D" and other not in changed:
            findings.append(
                route.Finding(
                    "minor",
                    change.path,
                    None,
                    "docs/parity",
                    f"changed while {other} did not; check whether it needs the same change",
                )
            )
        for suffix in SHARED_TEMPLATES:
            if change.path.endswith(suffix) and suffix not in checked_shared:
                checked_shared.add(suffix)
                en_f = base / "docs/source-en" / suffix
                zh_f = base / "docs/source-zh" / suffix
                if en_f.exists() and zh_f.exists():
                    if en_f.read_bytes() != zh_f.read_bytes():
                        findings.append(
                            route.Finding(
                                "major",
                                change.path,
                                None,
                                "docs/parity",
                                f"EN and ZH copies of {suffix} differ; keep shared templates identical",
                            )
                        )
    return findings


def toctree_entries(path: Path) -> set[str]:
    """The targets of every ``.. toctree::`` on a page, without captions."""
    entries: set[str] = set()
    lines = path.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        if line.strip() != ".. toctree::":
            continue
        indent = len(line) - len(line.lstrip())
        for body in lines[i + 1 :]:
            stripped = body.strip()
            if stripped and len(body) - len(body.lstrip()) <= indent:
                break
            if stripped and not stripped.startswith(":"):
                target = re.search(r"<([^>]+)>$", stripped)
                entries.add(target.group(1) if target else stripped)
    return entries


def check_toctrees(pages: list[str], root: Path | None = None) -> list[route.Finding]:
    base = root or route.REPO_ROOT
    findings: list[route.Finding] = []
    pairs = {
        (page, counterpart(page))
        if page.startswith("docs/source-en/")
        else (counterpart(page), page)
        for page in pages
        if counterpart(page)
    }
    for en_page, zh_page in sorted(pairs):
        assert en_page is not None and zh_page is not None
        mine, theirs = base / en_page, base / zh_page
        if not (mine.exists() and theirs.exists()):
            continue
        en, zh = toctree_entries(mine), toctree_entries(theirs)
        if en != zh:
            only = "; ".join(
                f"only in {lang}: {', '.join(sorted(s))}"
                for lang, s in (("EN", en - zh), ("ZH", zh - en))
                if s
            )
            findings.append(
                route.Finding(
                    "major", en_page, None, "docs/parity", f"toctrees differ ({only})"
                )
            )
    return findings


def check_tabs(pages: list[str], root: Path | None = None) -> list[route.Finding]:
    """Ensure paired EN and ZH pages have the same number of tab-sets and tab-items."""
    import check_rst_markup

    base = root or route.REPO_ROOT
    findings: list[route.Finding] = []
    pairs = {
        (page, counterpart(page))
        if page.startswith("docs/source-en/")
        else (counterpart(page), page)
        for page in pages
        if counterpart(page)
    }
    for en_page, zh_page in sorted(pairs):
        assert en_page is not None and zh_page is not None
        mine, theirs = base / en_page, base / zh_page
        if not (mine.exists() and theirs.exists()):
            continue
        en_lines = [
            line
            for _, line in check_rst_markup.non_verbatim_lines(
                mine.read_text(encoding="utf-8")
            )
        ]
        zh_lines = [
            line
            for _, line in check_rst_markup.non_verbatim_lines(
                theirs.read_text(encoding="utf-8")
            )
        ]
        en_counts = (
            sum(1 for line in en_lines if TAB_SET_LINE.match(line)),
            sum(1 for line in en_lines if TAB_ITEM_LINE.match(line)),
        )
        zh_counts = (
            sum(1 for line in zh_lines if TAB_SET_LINE.match(line)),
            sum(1 for line in zh_lines if TAB_ITEM_LINE.match(line)),
        )
        if en_counts != zh_counts:
            findings.append(
                route.Finding(
                    "major",
                    en_page,
                    None,
                    "docs/tab-parity",
                    f"tab structure differs between EN ({en_counts[0]} tab-set, "
                    f"{en_counts[1]} tab-item) and ZH ({zh_counts[0]} tab-set, "
                    f"{zh_counts[1]} tab-item)",
                )
            )
    return findings


def _heading_levels(text: str) -> list[int]:
    import check_rst_markup

    kept = check_rst_markup.non_verbatim_lines(text)
    order: dict[str, int] = {}
    seq: list[int] = []
    for (num1, title), (num2, under) in zip(kept, kept[1:]):
        if num2 != num1 + 1:
            continue
        stripped = title.strip()
        if (
            stripped
            and not stripped.startswith("..")
            and HEADING_UNDERLINE.match(under)
            and len(under.strip()) >= max(3, len(stripped) // 2)
        ):
            ch = under.strip()[0]
            if ch not in order:
                order[ch] = len(order) + 1
            seq.append(order[ch])
    return seq


def check_heading_parity(
    pages: list[str], root: Path | None = None
) -> list[route.Finding]:
    """Ensure paired EN and ZH pages share the same heading-level sequence."""
    base = root or route.REPO_ROOT
    findings: list[route.Finding] = []
    pairs = {
        (page, counterpart(page))
        if page.startswith("docs/source-en/")
        else (counterpart(page), page)
        for page in pages
        if counterpart(page)
    }
    for en_page, zh_page in sorted(pairs):
        assert en_page is not None and zh_page is not None
        mine, theirs = base / en_page, base / zh_page
        if not (mine.exists() and theirs.exists()):
            continue
        en_seq = _heading_levels(mine.read_text(encoding="utf-8"))
        zh_seq = _heading_levels(theirs.read_text(encoding="utf-8"))
        if en_seq != zh_seq:
            findings.append(
                route.Finding(
                    "major",
                    en_page,
                    None,
                    "docs/heading-consistency",
                    f"heading-level sequence differs between EN ({len(en_seq)} headings) "
                    f"and ZH ({len(zh_seq)} headings); align section structure",
                )
            )
    return findings


class _BlockedURL(Exception):
    """Raised when an external image URL or redirect targets a non-public host."""


def _is_non_public_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
        or not ip.is_global
    )


def _validate_public_http_url(url: str) -> tuple[str | None, str | None]:
    """Return ``(hard_error, transient_net_error)`` for an external image URL."""
    parts = urllib.parse.urlsplit(url)
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https"):
        return f"disallowed scheme {scheme!r}", None
    host = parts.hostname
    if not host:
        return "missing hostname", None
    try:
        port = parts.port or (443 if scheme == "https" else 80)
    except ValueError as err:
        return f"invalid port ({err})", None
    host_l = host.lower().rstrip(".")
    if host_l == "localhost" or host_l.endswith((".localhost", ".local")):
        return f"non-public host {host_l!r}", None
    try:
        literal_ip = ipaddress.ip_address(host_l)
    except ValueError:
        literal_ip = None
    if literal_ip is not None:
        if _is_non_public_ip(literal_ip):
            return f"non-public IP address {literal_ip}", None
        return None, None
    try:
        infos = socket.getaddrinfo(host_l, port, type=socket.SOCK_STREAM)
    except socket.gaierror as err:
        if err.errno == socket.EAI_NONAME:
            return f"DNS lookup failed ({err})", None
        return None, str(err)
    except OSError as err:
        return None, str(err)
    for info in infos:
        try:
            resolved_ip = ipaddress.ip_address(info[4][0])
        except ValueError:
            continue
        if _is_non_public_ip(resolved_ip):
            return f"resolves to non-public IP {resolved_ip}", None
    return None, None


class _PublicRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Reject redirects to non-http(s) schemes or non-public/loopback addresses."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urllib.parse.urljoin(req.full_url, newurl)
        hard_err, net_err = _validate_public_http_url(target)
        if hard_err is not None:
            raise _BlockedURL(f"redirect target blocked: {hard_err}")
        if net_err is not None:
            raise urllib.error.URLError(net_err)
        return super().redirect_request(req, fp, code, msg, headers, target)


def _probe_url(url: str) -> tuple[int | None, str | None, str | None]:
    """Return ``(http_status, hard_error, transient_net_error)`` for an external URL."""
    hard_err, net_err = _validate_public_http_url(url)
    if hard_err is not None or net_err is not None:
        return None, hard_err, net_err
    parts = urllib.parse.urlsplit(url)
    safe_url = urllib.parse.urlunsplit(
        (
            parts.scheme,
            parts.netloc.encode("idna").decode("ascii"),
            urllib.parse.quote(parts.path, safe="/:@!$&'()*+,;=-._~%"),
            urllib.parse.quote(parts.query, safe="=/?:@!$&'()*+,;=-._~%"),
            urllib.parse.quote(parts.fragment, safe=""),
        )
    )
    opener = urllib.request.build_opener(_PublicRedirectHandler())
    headers = {"User-Agent": "RPent-docs-check/1.0"}
    for method, extra in (("HEAD", {}), ("GET", {"Range": "bytes=0-0"})):
        req = urllib.request.Request(
            safe_url, method=method, headers={**headers, **extra}
        )
        try:
            with opener.open(req, timeout=6) as resp:
                return resp.status, None, None
        except _BlockedURL as err:
            return None, str(err), None
        except urllib.error.HTTPError as err:
            if method == "HEAD" and err.code in (403, 405, 501):
                continue
            return err.code, None, None
        except urllib.error.URLError as err:
            if (
                isinstance(err.reason, socket.gaierror)
                and err.reason.errno == socket.EAI_NONAME
            ):
                return None, f"DNS lookup failed ({err.reason})", None
            return None, None, str(err)
        except OSError as err:
            return None, None, str(err)
    return None, None, "probe failed"


def check_image_urls(
    changes: list[route.Change] | tuple[route.Change, ...],
    selection: route.Selection,
    *,
    check_http: bool = False,
    root: Path | None = None,
) -> list[route.Finding]:
    """Check external figure/image URLs for github.com/.../raw/ redirects (and optional HTTP 200)."""
    base = root or route.REPO_ROOT
    findings: list[route.Finding] = []
    targets: list[tuple[str, int, str]] = []
    for change in changes:
        if change.status == "D":
            continue
        is_rst = change.path.endswith(".rst") and change.path.startswith("docs/")
        is_md = change.path in ("README.md", "README.zh-CN.md")
        if not (is_rst or is_md):
            continue
        path = base / change.path
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        if is_rst:
            import check_rst_markup

            line_iter = check_rst_markup.non_verbatim_lines(text)
        else:
            line_iter = list(enumerate(text.splitlines(), 1))
        raw_hits: list[tuple[int, str]] = []
        for lineno, line in line_iter:
            if is_rst:
                m = RST_IMAGE_URL.match(line)
                if m:
                    raw_hits.append((lineno, m.group(1)))
            else:
                for m in MD_IMAGE_URL.finditer(line):
                    raw_hits.append((lineno, m.group(1) or m.group(2)))
        if not raw_hits:
            continue
        redirect_hits = [
            (lineno, url) for lineno, url in raw_hits if GITHUB_RAW_REDIRECT.match(url)
        ]
        if not check_http and not redirect_hits:
            continue
        allowed = selection.lines(change)
        for lineno, url in redirect_hits:
            if allowed is None or lineno in allowed:
                findings.append(
                    route.Finding(
                        "major",
                        change.path,
                        lineno,
                        "docs/image-url",
                        f"use raw.githubusercontent.com instead of redirecting github.com/.../raw/ URL: {url}",
                    )
                )
        if check_http:
            for lineno, url in raw_hits:
                if allowed is None or lineno in allowed:
                    targets.append((change.path, lineno, url))

    if not check_http or not targets:
        return findings

    cache: dict[str, tuple[int | None, str | None, str | None]] = {}
    for _, _, url in targets:
        if url not in cache:
            cache[url] = _probe_url(url)

    all_network_failed = bool(cache) and all(
        net_err is not None and blocked is None
        for _, blocked, net_err in cache.values()
    )
    if all_network_failed:
        print("skipped: external image URL HTTP checks (network unavailable)")
        return findings

    for rel, lineno, url in targets:
        status, blocked, net_err = cache[url]
        if blocked is not None:
            findings.append(
                route.Finding(
                    "major",
                    rel,
                    lineno,
                    "docs/image-url",
                    f"external image URL blocked ({blocked}): {url}",
                )
            )
        elif net_err is not None:
            findings.append(
                route.Finding(
                    "major",
                    rel,
                    lineno,
                    "docs/image-url",
                    f"external image URL unreachable ({net_err}): {url}",
                )
            )
        elif status is not None and status >= 400 and status != 429:
            findings.append(
                route.Finding(
                    "major",
                    rel,
                    lineno,
                    "docs/image-url",
                    f"external image URL returned HTTP {status}: {url}",
                )
            )
    return findings


def is_cjk(char: str) -> bool:
    return unicodedata.east_asian_width(char) in ("W", "F")


def check_hard_wrap(page: Path, rel: str) -> list[route.Finding]:
    """Unescaped Chinese prose continuing on the next line renders a visible space.

    RPent's STYLE_GUIDE permits either single-line Chinese paragraphs or a
    trailing backslash (``\\``) that escapes the newline; bare CJK wraps are flagged.
    """
    findings: list[route.Finding] = []
    import check_rst_markup

    source = page.read_text(encoding="utf-8")
    for block in check_rst_markup.prose_blocks(source):
        rows = block.text.split("\n")
        if any(TABLE_BORDER.match(row) for row in rows):
            continue
        for previous, current, number in zip(rows, rows[1:], block.lines[1:]):
            prev_stripped = previous.rstrip()
            if not prev_stripped or prev_stripped.endswith("\\"):
                continue
            head = previous.lstrip()
            marker = LIST_MARKER.match(head)
            column = len(previous) - len(head) + (marker.end() if marker else 0)
            text = current[column:]
            if (
                is_cjk(prev_stripped[-1])
                and len(current) - len(current.lstrip()) == column
                and text
                and is_cjk(text[0])
            ):
                findings.append(
                    route.Finding(
                        "minor",
                        rel,
                        number,
                        "docs/zh-hard-wrap",
                        "Chinese prose continues from the line above without '\\'; "
                        "join the lines or escape the line break",
                    )
                )
    return findings


def check_page(page: Path, rel: str, known: set[str]) -> list[route.Finding]:
    """Markup, symbols (on Development pages), RTD links, and Chinese wrapping."""
    import check_rst_markup

    findings = [
        route.Finding(
            "critical" if f.level == "ERROR" else "major",
            rel,
            f.line,
            "docs/markup",
            f.message,
        )
        for f in check_rst_markup.check_file(page)
    ]
    findings += [
        route.Finding(
            "major",
            rel,
            number,
            "docs/symbol",
            f"``{token}`` names nothing in the repository; rename, delete, or "
            "add it to ALLOWED in check_doc_symbols.py if it is illustrative",
        )
        for number, token in check_doc_symbols.literals(page)
        if rel.startswith(check_doc_symbols.DOC_ROOTS) and token not in known
    ]
    for number, line in enumerate(page.read_text(encoding="utf-8").splitlines(), 1):
        if RTD_LINK.search(line):
            findings.append(
                route.Finding(
                    "major",
                    rel,
                    number,
                    "docs/rtd-link",
                    "hardcoded Read the Docs link to an RPent page; use :doc: or :ref:",
                )
            )
    if rel.startswith("docs/source-zh/"):
        findings += check_hard_wrap(page, rel)
    return findings


def check_build() -> list[route.Finding]:
    explicit_venv = (
        Path(os.environ["DOCS_VENV"]) if os.environ.get("DOCS_VENV") else None
    )
    python = ensure_venv(
        explicit_venv or VENV, REQUIREMENTS, explicit=explicit_venv is not None
    )
    findings: list[route.Finding] = []
    with tempfile.TemporaryDirectory(prefix="rpent-docs-") as output:
        for lang in ("en", "zh"):
            source = route.REPO_ROOT / "docs" / f"source-{lang}"
            print(f"building {source.relative_to(route.REPO_ROOT)}", flush=True)
            for record in build(python, source, Path(output) / lang):
                head, *rest = record.splitlines()
                where = WARNING_AT.match(head)
                path, line = f"docs/source-{lang}", None
                if where:
                    path = relative(where["path"])
                    line = int(where["line"]) if where["line"] else None
                    head = head[where.end() :]
                findings.append(
                    route.Finding(
                        "critical",
                        path,
                        line,
                        "docs/build",
                        " ".join([head, *[r.strip() for r in rest]])[:300],
                    )
                )
    return findings


def main(argv: list[str] | None = None) -> int:
    parser = route.check_parser(__doc__.splitlines()[0])
    parser.add_argument("--no-build", action="store_true", help="skip the Sphinx build")
    parser.add_argument(
        "--errors-only",
        action="store_true",
        help="report only critical and major findings (suppress minor style notices)",
    )
    parser.add_argument(
        "--check-urls",
        action="store_true",
        help="also probe external image/figure URLs over HTTP (off by default for offline CI)",
    )
    args = parser.parse_args(argv)
    had_explicit_files = bool(args.files)
    if had_explicit_files:
        args.files = _expand_file_args(args.files)
    if had_explicit_files and not args.files:
        selection = route.Selection(
            args.base or route.default_base(), (), args.all_lines
        )
    else:
        selection = route.select("docs", args)
    changes = selection.changes
    pages = [
        c.path
        for c in changes
        if c.status != "D" and c.path.endswith(".rst") and c.path.startswith("docs/")
    ]
    findings = check_parity(changes) + check_toctrees(pages)
    if pages and _ensure_docutils(argv, allow_create=not args.no_build):
        import check_writing

        findings += check_tabs(pages) + check_heading_parity(pages)

        known = (
            check_doc_symbols.vocabulary(route.REPO_ROOT)
            | check_doc_symbols.ALLOWED
            | check_doc_symbols.EXTERNAL
            | check_doc_symbols.KNOWN_DRIFT
            if any(p.startswith(check_doc_symbols.DOC_ROOTS) for p in pages)
            else set()
        )
        names = check_writing.code_names(route.REPO_ROOT)
        added = {c.path for c in changes if c.status == "A"}
        for page in pages:
            path = route.REPO_ROOT / page
            page_findings = check_page(path, page, known)
            page_findings += check_writing.check_page(
                path, page, names, page in added, root=route.REPO_ROOT
            )
            findings += selection.relevant(page_findings)
    findings += check_image_urls(changes, selection, check_http=args.check_urls)
    if args.no_build:
        if not args.errors_only:
            print("skipped: the Sphinx build (--no-build)")
    elif any(c.path.startswith("docs/") for c in changes):
        findings += check_build()
    if args.errors_only:
        findings = [f for f in findings if f.severity in ("critical", "major")]
    return route.report("docs", findings)


if __name__ == "__main__":
    raise SystemExit(main())
