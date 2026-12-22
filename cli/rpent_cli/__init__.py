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

"""Zero-dependency offline global launcher for the ``rpent`` CLI.

Locates the active RPent repository checkout and delegates to its
``rpent.cli.entry`` module so a globally installed ``rpent`` command (via
``uv tool install --offline ./cli`` or ``pip install --no-build-isolation ./cli``)
stays in sync with the checkout and works before any robot virtual environment
exists.
"""

from __future__ import annotations

import importlib.metadata
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

_RUNTIME_COMMANDS = frozenset({"run", "check-llm", "memory", "flywheel"})
_REEXEC_ENV = "RPENT_CLI_REEXEC"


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
            if not cls.is_checkout(resolved_start):
                raise FileNotFoundError(
                    f"{resolved_start} is not an RPent checkout; run from a checkout "
                    "or pass --root <dir>."
                )
            return resolved_start

        cwd = Path.cwd().resolve()
        for candidate in (cwd, *cwd.parents):
            if cls.is_checkout(candidate):
                return candidate

        env_val = os.environ.get("RPENT_REPO_ROOT", "").strip()
        if env_val:
            resolved_env = Path(env_val).expanduser().resolve()
            if not cls.is_checkout(resolved_env):
                raise FileNotFoundError(
                    f"RPENT_REPO_ROOT={env_val!r} is not a valid RPent checkout."
                )
            return resolved_env

        raise FileNotFoundError(
            f"Could not locate an RPent repository checkout from '{cwd}'. "
            "Run inside an RPent checkout, pass --root <dir> after an environment "
            "command (install/list/check/doctor), set RPENT_REPO_ROOT, or pass "
            "--venv <dir> after a runtime command (run/check-llm/memory/flywheel)."
        )

    @staticmethod
    def _extract_flag(args: Sequence[str], flag: str) -> str | None:
        """Extract a single-valued ``flag`` before ``--``; reject missing/duplicate."""
        prefix = f"{flag}="
        found: str | None = None
        idx = 0
        while idx < len(args):
            token = args[idx]
            if token == "--":
                break
            if token == flag:
                if (
                    idx + 1 >= len(args)
                    or args[idx + 1] == "--"
                    or not args[idx + 1].strip()
                ):
                    raise ValueError(f"{flag} requires a directory argument")
                if found is not None:
                    raise ValueError(f"{flag} specified more than once")
                found = args[idx + 1]
                idx += 2
                continue
            if token.startswith(prefix):
                raw = token[len(prefix) :]
                if not raw.strip():
                    raise ValueError(f"{flag} requires a directory argument")
                if found is not None:
                    raise ValueError(f"{flag} specified more than once")
                found = raw
                idx += 1
                continue
            idx += 1
        return found

    @classmethod
    def _peel_root_hint(cls, args: Sequence[str]) -> Path | None:
        """Extract an optional post-command ``--root`` directory hint."""
        if not args or args[0].startswith("-"):
            return None
        raw = cls._extract_flag(args[1:], "--root")
        return Path(raw).expanduser() if raw is not None else None

    @staticmethod
    def _is_runtime_invocation(args: Sequence[str]) -> bool:
        """Return whether ``args`` invokes a runtime subcommand."""
        return bool(args) and args[0] in _RUNTIME_COMMANDS

    @staticmethod
    def _is_executable(path: Path) -> bool:
        return path.is_file() and (os.name == "nt" or os.access(path, os.X_OK))

    @classmethod
    def _venv_python(cls, venv: Path) -> Path | None:
        for rel in (("bin", "python"), ("Scripts", "python.exe")):
            candidate = venv.joinpath(*rel)
            if candidate.exists():
                return candidate
        return None

    @staticmethod
    def _is_venv_dir(venv: Path) -> bool:
        return (venv / "pyvenv.cfg").is_file() or (venv / "conda-meta").is_dir()

    @classmethod
    def _exec_in_venv(
        cls, target_venv: Path, venv_python: Path, argv: Sequence[str]
    ) -> int:
        env = dict(os.environ)
        env["VIRTUAL_ENV"] = str(target_venv)
        env[_REEXEC_ENV] = str(target_venv)
        env.pop("RPENT_REPO_ROOT", None)
        venv_bin = str(venv_python.parent)
        existing_path = env.get("PATH", "")
        env["PATH"] = (
            f"{venv_bin}{os.pathsep}{existing_path}" if existing_path else venv_bin
        )
        bootstrap = (
            "import sys; "
            "sys.path[:1] == [''] and sys.path.pop(0); "
            "from rpent.cli.entry import main; "
            "raise SystemExit(main(sys.argv[1:]))"
        )
        cmd = [str(venv_python), "-c", bootstrap, *argv]
        if os.name == "nt":
            try:
                proc = subprocess.Popen(cmd, env=env)
            except OSError as exc:
                sys.stderr.write(f"rpent: cannot execute {cmd[0]}: {exc}\n")
                return 1
            interrupts = 0
            while True:
                try:
                    return int(proc.wait())
                except KeyboardInterrupt:
                    interrupts += 1
                    if interrupts == 1:
                        continue
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                    return 130
        try:
            os.execvpe(cmd[0], cmd, env)
        except OSError as exc:
            sys.stderr.write(f"rpent: cannot execute {cmd[0]}: {exc}\n")
            return 1

    @classmethod
    def _print_standalone_help(cls) -> None:
        sys.stdout.write(
            "usage: rpent <command> [options]\n\n"
            f"RPent CLI launcher ({cls.version()}).\n\n"
            "Run inside an RPent checkout (or pass --root <dir> / set RPENT_REPO_ROOT)\n"
            "for environment commands: install, list, check, doctor.\n\n"
            "Runtime commands (run, check-llm, memory, flywheel) also work outside a\n"
            "checkout when delegated to a virtualenv via --venv <dir> or VIRTUAL_ENV.\n\n"
            "Options:\n"
            "  -V, --version  Show launcher version and exit\n"
            "  -h, --help     Show this help message and exit\n"
        )
        sys.stdout.flush()

    @classmethod
    def run(cls, argv: Sequence[str] | None = None) -> int:
        """Delegate ``rpent`` CLI invocations to the active RPent checkout."""
        raw_args = list(sys.argv[1:] if argv is None else argv)
        if raw_args and raw_args[0].startswith("-"):
            flag_name = raw_args[0].split("=", 1)[0]
            if flag_name in {"--venv", "--root"}:
                sys.stderr.write(
                    f"rpent: {flag_name} must be placed after the subcommand "
                    "(e.g. `rpent run --venv <dir> ...` or `rpent list --root <dir>`).\n"
                )
                return 2

        try:
            root_hint = cls._peel_root_hint(raw_args)
        except ValueError as val_exc:
            sys.stderr.write(f"rpent: {val_exc}\n")
            return 2

        try:
            repo_root = cls.find_checkout_root(start=root_hint)
        except FileNotFoundError as exc:
            # Outside a checkout: only delegate runtime commands to an explicit
            # --venv or active VIRTUAL_ENV. NEVER delegate install/list/check/doctor
            # to a target virtualenv.
            if cls._is_runtime_invocation(raw_args):
                try:
                    raw_venv = cls._extract_flag(raw_args[1:], "--venv")
                except ValueError as val_exc:
                    sys.stderr.write(f"rpent: {val_exc}\n")
                    return 2
                env_venv = os.environ.get("VIRTUAL_ENV", "").strip()
                target_raw = raw_venv if raw_venv is not None else env_venv
                if target_raw:
                    target = Path(target_raw).expanduser().resolve()
                    if os.environ.get(_REEXEC_ENV) != str(target):
                        python = cls._venv_python(target)
                        if (
                            python is not None
                            and cls._is_executable(python)
                            and cls._is_venv_dir(target)
                        ):
                            try:
                                probe = subprocess.run(
                                    [
                                        str(python),
                                        "-I",
                                        "-c",
                                        "import importlib.util, sys; "
                                        "sys.exit(0 if importlib.util.find_spec('rpent.cli.entry') else 1)",
                                    ],
                                    capture_output=True,
                                )
                            except OSError:
                                probe = None
                            if probe is not None and probe.returncode == 0:
                                return cls._exec_in_venv(target, python, raw_args)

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
                f"error: {repo_root} is missing rpent/cli/entry.py; cannot delegate.\n"
            )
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
