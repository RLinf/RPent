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
        return (
            (path / "pyproject.toml").is_file()
            and (path / "rpent" / "cli" / "entry.py").is_file()
            and (path / "components").is_dir()
        )

    @classmethod
    def find_checkout_root(cls, start: Path | None = None) -> Path:
        """Locate an RPent checkout with ``--root > cwd > RPENT_REPO_ROOT`` precedence."""
        candidates: list[Path] = []
        if start is not None:
            resolved_start = start.expanduser().resolve()
            candidates.append(resolved_start)
            candidates.extend(resolved_start.parents)
        cwd = Path.cwd().resolve()
        candidates.extend([cwd, *cwd.parents])
        for env_key in ("RPENT_REPO_ROOT",):
            env_val = os.environ.get(env_key, "").strip()
            if env_val:
                candidates.append(Path(env_val).expanduser().resolve())

        seen: set[Path] = set()
        for candidate in candidates:
            if candidate in seen:
                continue
            seen.add(candidate)
            if cls.is_checkout(candidate):
                return candidate

        raise FileNotFoundError(
            f"Could not locate an RPent repository checkout from '{cwd}'. "
            "Run inside an RPent checkout ('git clone https://github.com/RLinf/RPent && cd RPent') "
            "or set RPENT_REPO_ROOT."
        )

    @staticmethod
    def _extract_flag(args: Sequence[str], flag: str) -> str | None:
        """Extract a single-valued ``flag`` anywhere before ``--``."""
        prefix = f"{flag}="
        found: str | None = None
        idx = 0
        while idx < len(args):
            token = args[idx]
            if token == "--":
                break
            if token == flag:
                if idx + 1 >= len(args):
                    raise ValueError(f"{flag} requires a directory argument")
                if found is not None:
                    raise ValueError(f"{flag} specified more than once")
                found = args[idx + 1]
                idx += 2
                continue
            if token.startswith(prefix):
                raw = token[len(prefix) :]
                if not raw:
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
        """Extract an optional ``--root`` directory hint before or after ``<command>``."""
        try:
            raw = cls._extract_flag(args, "--root")
        except ValueError:
            return None
        return Path(raw).expanduser() if raw is not None else None

    @staticmethod
    def _is_runtime_invocation(args: Sequence[str]) -> bool:
        """Return whether ``args`` targets a runtime command or direct ``--robot``."""
        idx = 0
        has_robot = False
        while idx < len(args):
            token = args[idx]
            if token == "--":
                break
            if token in {"--root", "--venv"}:
                idx += 2
                continue
            if token.startswith(("--root=", "--venv=")):
                idx += 1
                continue
            if token == "--robot" or token.startswith("--robot="):
                has_robot = True
                break
            if token.startswith("-"):
                idx += 1
                continue
            return token in _RUNTIME_COMMANDS
        return has_robot

    @staticmethod
    def _venv_python(venv: Path) -> Path | None:
        for rel in (("bin", "python"), ("Scripts", "python.exe")):
            candidate = venv.joinpath(*rel)
            if candidate.exists():
                return candidate
        return None

    @classmethod
    def _exec_in_venv(
        cls, target_venv: Path, venv_python: Path, argv: Sequence[str]
    ) -> int:
        env = dict(os.environ)
        env["VIRTUAL_ENV"] = str(target_venv)
        env[_REEXEC_ENV] = str(target_venv)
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
            proc = subprocess.Popen(cmd, env=env)
            while True:
                try:
                    return proc.wait()
                except KeyboardInterrupt:
                    if proc.poll() is not None:
                        return proc.returncode or 0
        os.execvpe(cmd[0], cmd, env)
        return 127

    @classmethod
    def _print_standalone_help(cls) -> None:
        sys.stdout.write(
            "usage: rpent <command> [options]\n\n"
            f"RPent CLI launcher ({cls.version()}).\n\n"
            "Run inside an RPent checkout (or set RPENT_REPO_ROOT) to use:\n"
            "  install, list, check, doctor, run, check-llm, memory, flywheel\n\n"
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
            # Outside a checkout: only delegate runtime commands (or direct
            # --robot) to an explicit --venv or active VIRTUAL_ENV. NEVER
            # delegate install/list/check/doctor to a target virtualenv.
            if cls._is_runtime_invocation(raw_args):
                try:
                    raw_venv = cls._extract_flag(raw_args, "--venv")
                except ValueError as val_exc:
                    sys.stderr.write(f"rpent: {val_exc}\n")
                    return 2
                env_venv = os.environ.get("VIRTUAL_ENV", "").strip()
                target_raw = raw_venv if raw_venv is not None else env_venv
                if target_raw:
                    target = Path(target_raw).expanduser().resolve()
                    if os.environ.get(_REEXEC_ENV) != str(target):
                        python = cls._venv_python(target)
                        if python is not None and (target / "pyvenv.cfg").is_file():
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
                            if probe.returncode == 0:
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
