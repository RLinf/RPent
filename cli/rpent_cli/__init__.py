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

"""Zero-dependency global launcher for the ``rpent`` CLI.

Locates the active RPent repository checkout and delegates to its
``rpent.cli.entry`` module so a globally installed ``rpent`` command (via
``uv tool install ./cli`` or ``pip install ./cli``) stays in sync with the
checkout and works before any robot virtual environment exists.
"""

from __future__ import annotations

import importlib.metadata
import os
import sys
from collections.abc import Sequence
from pathlib import Path


class CheckoutLauncher:
    """Locate an RPent checkout and delegate CLI calls to ``rpent.cli.entry``."""

    @staticmethod
    def version() -> str:
        """Return the installed ``rpent-cli`` version."""
        try:
            return importlib.metadata.version("rpent-cli")
        except importlib.metadata.PackageNotFoundError:
            return "0.1.0"

    @staticmethod
    def is_checkout(path: Path) -> bool:
        """Return whether ``path`` is the root of an RPent repository checkout."""
        return (path / "pyproject.toml").is_file() and (
            (path / "components").is_dir() or (path / "robots").is_dir()
        )

    @classmethod
    def find_checkout_root(cls, start: Path | None = None) -> Path:
        """Locate an RPent checkout with ``--root > cwd > RPENT_REPO_ROOT`` precedence."""
        if start is not None:
            resolved_start = start.expanduser().resolve()
            if cls.is_checkout(resolved_start):
                return resolved_start
            raise FileNotFoundError(
                f"{resolved_start} is not an RPent repository checkout; "
                "run from a checkout or pass --root <dir>."
            )

        cwd = Path.cwd().resolve()
        for candidate in (cwd, *cwd.parents):
            if cls.is_checkout(candidate):
                return candidate

        raw_env = os.environ.get("RPENT_REPO_ROOT", "").strip()
        if raw_env:
            candidate = Path(raw_env).expanduser().resolve()
            if cls.is_checkout(candidate):
                return candidate
            raise FileNotFoundError(
                f"RPENT_REPO_ROOT={raw_env!r} is not a valid RPent repository checkout."
            )

        raw_default = os.environ.get("RPENT_DEFAULT_ROOT", "").strip()
        if raw_default:
            candidate = Path(raw_default).expanduser().resolve()
            if cls.is_checkout(candidate):
                return candidate

        raise FileNotFoundError(
            f"Could not locate an RPent repository checkout from '{cwd}'. "
            "Run inside an RPent checkout ('git clone https://github.com/RLinf/RPent && cd RPent') "
            "or set RPENT_REPO_ROOT."
        )

    @staticmethod
    def _peel_root_hint(args: Sequence[str]) -> Path | None:
        """Extract an optional leading ``--root`` directory hint before dispatch."""
        idx = 0
        root_hint: Path | None = None
        while idx < len(args):
            token = args[idx]
            if token == "--root":
                if idx + 1 >= len(args):
                    break
                root_hint = Path(args[idx + 1]).expanduser()
                idx += 2
            elif token.startswith("--root="):
                raw = token.split("=", 1)[1]
                if raw:
                    root_hint = Path(raw).expanduser()
                idx += 1
            elif token == "--venv":
                if idx + 1 >= len(args):
                    break
                idx += 2
            elif token.startswith("--venv="):
                idx += 1
            else:
                break
        return root_hint

    @classmethod
    def _print_standalone_help(cls) -> None:
        sys.stdout.write(
            f"usage: rpent [--venv DIR] <command> [options]\n\n"
            f"RPent CLI launcher ({cls.version()}).\n\n"
            "Run inside an RPent checkout (or set RPENT_REPO_ROOT) to use:\n"
            "  install, list, check, doctor, run, check-llm, memory, flywheel,\n"
            "  tool-cases, tool-eval\n\n"
            "Options available anywhere:\n"
            "  -V, --version  Show launcher version and exit\n"
            "  -h, --help     Show this help message and exit\n"
        )
        sys.stdout.flush()

    @classmethod
    def run(cls, argv: Sequence[str] | None = None) -> int:
        """Delegate ``rpent`` CLI invocations to the active RPent checkout."""
        raw_args = list(sys.argv[1:] if argv is None else argv)
        try:
            repo_root = cls.find_checkout_root(start=cls._peel_root_hint(raw_args))
        except FileNotFoundError as exc:
            if raw_args in (["-V"], ["--version"]):
                sys.stdout.write(f"rpent-cli {cls.version()}\n")
                sys.stdout.flush()
                return 0
            if not raw_args or raw_args in (["-h"], ["--help"]):
                cls._print_standalone_help()
                return 0
            sys.stderr.write(f"error: {exc}\n")
            sys.stderr.flush()
            return 2

        if not (repo_root / "rpent" / "cli" / "entry.py").is_file():
            sys.stderr.write(
                f"error: RPent checkout at '{repo_root}' predates the unified "
                "`rpent` CLI (missing rpent/cli/entry.py); update the checkout "
                "or run `./rpent-install.sh` directly.\n"
            )
            sys.stderr.flush()
            return 2

        root_str = str(repo_root)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)

        from rpent.cli.entry import main as checkout_main

        return checkout_main(raw_args, repo_root=repo_root)


def main(argv: Sequence[str] | None = None) -> int:
    """Console entry point for the ``rpent-cli`` package."""
    return CheckoutLauncher.run(argv)


if __name__ == "__main__":
    raise SystemExit(main())
