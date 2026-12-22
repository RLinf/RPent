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

"""Stage RPent repos, configs, simulator venvs, and assets onto node-local ``/dev/shm``.

Eliminates BeeGFS/NFS metadata contention during cold worker spawns and Python imports,
and rewrites ``pyvenv.cfg``, ``bin/*`` shebangs, and ``.pth`` files inside staged venvs
so they never accidentally resolve stale shared-filesystem repo checkouts.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
from pathlib import Path


def _copy_tree(src: Path, dst: Path, *, excludes: tuple[str, ...] = ()) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if shutil.which("rsync"):
        cmd = ["rsync", "-a", "--delete"]
        for pat in excludes:
            cmd.extend(["--exclude", pat])
        cmd.extend([f"{src}/", f"{dst}/"])
        subprocess.run(cmd, check=True)
    else:
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst, symlinks=True)


def rewrite_staged_venv(
    venv_dir: Path,
    *,
    stage_root: Path,
    staged_python_home: Path | None = None,
    staged_rpent: Path | None = None,
    staged_rlinf: Path | None = None,
    old_roots: list[str] | None = None,
) -> list[str]:
    """Rewrite ``pyvenv.cfg``, bin shebangs, and ``.pth`` entries inside a staged venv."""
    rewritten: list[str] = []
    old_prefixes = [r.rstrip("/") for r in (old_roots or []) if r]

    # 1. Rewrite pyvenv.cfg home/base-prefix if a staged .python home is provided.
    pyvenv_cfg = venv_dir / "pyvenv.cfg"
    if pyvenv_cfg.is_file():
        lines = pyvenv_cfg.read_text(encoding="utf-8").splitlines()
        new_lines: list[str] = []
        changed = False
        for line in lines:
            updated = line
            if staged_python_home is not None and "=" in line:
                key, _, val = line.partition("=")
                k = key.strip()
                v = val.strip()
                if k == "home" and ".python" in v:
                    updated = f"home = {staged_python_home}/bin"
                elif k in {"base-prefix", "base-exec-prefix"} and ".python" in v:
                    updated = f"{k} = {staged_python_home}"
                elif k == "base-executable" and ".python" in v:
                    updated = f"{k} = {staged_python_home}/bin/{Path(v).name}"
            for old_p in old_prefixes:
                if old_p in updated:
                    updated = updated.replace(old_p, str(stage_root))
            if updated != line:
                changed = True
            new_lines.append(updated)
        if changed:
            pyvenv_cfg.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
            rewritten.append(str(pyvenv_cfg))

    # 2. Rewrite bin/python* symlinks pointing to old .python locations.
    bin_dir = venv_dir / "bin"
    if staged_python_home is not None and bin_dir.is_dir():
        for entry in bin_dir.iterdir():
            if entry.is_symlink():
                target = os.readlink(entry)
                if ".python" in target:
                    new_target = str(staged_python_home / "bin" / Path(target).name)
                    if Path(new_target).exists() and target != new_target:
                        entry.unlink()
                        entry.symlink_to(new_target)
                        rewritten.append(str(entry))

    # 3. Rewrite console-script shebangs in bin/ to point to staged venv python.
    if bin_dir.is_dir():
        staged_py = str(bin_dir / "python")
        for entry in bin_dir.iterdir():
            if not entry.is_file() or entry.is_symlink():
                continue
            try:
                raw = entry.read_bytes()
            except OSError:
                continue
            if not raw.startswith(b"#!"):
                continue
            first_nl = raw.find(b"\n")
            if first_nl < 0:
                continue
            shebang = raw[:first_nl].decode("utf-8", errors="ignore")
            if "python" in shebang and any(p in shebang for p in old_prefixes):
                new_shebang = f"#!{staged_py}".encode("utf-8")
                entry.write_bytes(new_shebang + raw[first_nl:])
                rewritten.append(str(entry))

    # 4. Rewrite .pth files in site-packages so RPent / RLinf / local runtime point to stage_root.
    for pth in venv_dir.glob("lib/python*/site-packages/*.pth"):
        name_low = pth.name.lower()
        text = pth.read_text(encoding="utf-8", errors="ignore")
        new_text = text
        if staged_rpent is not None and (
            "rpent" in name_low
            and (
                "editable" in name_low
                or "source" in name_low
                or "consolidated" in name_low
            )
        ):
            new_text = f"{staged_rpent}\n"
        elif (
            staged_rlinf is not None
            and "rlinf" in name_low
            and ("editable" in name_low or "source" in name_low)
        ):
            new_text = f"{staged_rlinf}\n"
        else:
            for old_p in old_prefixes:
                if old_p in new_text:
                    new_text = new_text.replace(old_p, str(stage_root))
            # Also rewrite any intra-venv reference pointing to old venv path
            old_venv_hint = f"/envs/{venv_dir.name}/"
            if old_venv_hint in new_text and str(venv_dir) not in new_text:
                lines_out = []
                for ln in new_text.splitlines():
                    if old_venv_hint in ln and not ln.strip().startswith("import "):
                        suffix = ln.split(old_venv_hint, 1)[1]
                        lines_out.append(str(venv_dir / suffix))
                    else:
                        lines_out.append(ln)
                new_text = "\n".join(lines_out) + "\n"
        if new_text != text:
            pth.write_text(new_text, encoding="utf-8")
            rewritten.append(str(pth))

    # 5. Rewrite PEP 660 *editable*.py finder modules so editable installs never resolve old_roots.
    for finder_py in venv_dir.glob("lib/python*/site-packages/*editable*.py"):
        name_low = finder_py.name.lower()
        text = finder_py.read_text(encoding="utf-8", errors="ignore")
        new_text = text
        for old_p in old_prefixes:
            if old_p in new_text:
                new_text = new_text.replace(old_p, str(stage_root))
        if staged_rpent is not None and "rpent" in name_low:
            new_text = re.sub(
                r"(['\"])([^'\"]*/RPent)((?:/[^'\"]*)?)\1",
                lambda m: f"{m.group(1)}{staged_rpent}{m.group(3)}{m.group(1)}",
                new_text,
            )
        if staged_rlinf is not None and "rlinf" in name_low:
            new_text = re.sub(
                r"(['\"])([^'\"]*/RLinf)((?:/[^'\"]*)?)\1",
                lambda m: f"{m.group(1)}{staged_rlinf}{m.group(3)}{m.group(1)}",
                new_text,
            )
        if new_text != text:
            finder_py.write_text(new_text, encoding="utf-8")
            rewritten.append(str(finder_py))

    return rewritten


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-root", type=Path, required=True)
    parser.add_argument("--rpent-src", type=Path, default=None)
    parser.add_argument("--rlinf-src", type=Path, default=None)
    parser.add_argument("--python-home-src", type=Path, default=None)
    parser.add_argument(
        "--venv",
        action="append",
        default=[],
        help="Repeatable '<name>=<src_path>' pair to stage under <stage_root>/envs/<name>",
    )
    parser.add_argument(
        "--asset",
        action="append",
        default=[],
        help="Repeatable '<name>=<src_path>' pair to stage under <stage_root>/assets/<name>",
    )
    parser.add_argument(
        "--old-root",
        action="append",
        default=[],
        help="Old root prefix(es) to rewrite to --stage-root in pyvenv.cfg/.pth/shebangs",
    )
    args = parser.parse_args()

    stage_root = args.stage_root.resolve()
    stage_root.mkdir(parents=True, exist_ok=True)

    staged_rpent: Path | None = None
    if args.rpent_src is not None:
        staged_rpent = stage_root / "RPent"
        _copy_tree(
            args.rpent_src, staged_rpent, excludes=(".git", "__pycache__", "*.pyc")
        )
        print(f"Staged RPent -> {staged_rpent}")

    staged_rlinf: Path | None = None
    if args.rlinf_src is not None:
        staged_rlinf = stage_root / "RLinf"
        _copy_tree(
            args.rlinf_src, staged_rlinf, excludes=(".git", "__pycache__", "*.pyc")
        )
        print(f"Staged RLinf -> {staged_rlinf}")

    staged_python: Path | None = None
    if args.python_home_src is not None:
        staged_python = stage_root / "envs" / ".python"
        _copy_tree(args.python_home_src, staged_python)
        print(f"Staged .python -> {staged_python}")

    for spec in args.venv:
        name, _, raw_src = spec.partition("=")
        if not name or not raw_src:
            raise ValueError(f"Expected --venv <name>=<src_path>, got {spec!r}")
        src = Path(raw_src)
        dst = stage_root / "envs" / name
        _copy_tree(src, dst)
        rewritten = rewrite_staged_venv(
            dst,
            stage_root=stage_root,
            staged_python_home=staged_python,
            staged_rpent=staged_rpent,
            staged_rlinf=staged_rlinf,
            old_roots=[*args.old_root, str(src.parent.parent)],
        )
        print(f"Staged venv {name} -> {dst} (rewrote {len(rewritten)} files)")

    for spec in args.asset:
        name, _, raw_src = spec.partition("=")
        if not name or not raw_src:
            raise ValueError(f"Expected --asset <name>=<src_path>, got {spec!r}")
        src = Path(raw_src).resolve()
        dst = stage_root / "assets" / name
        if src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        else:
            _copy_tree(src, dst)
        print(f"Staged asset {name} -> {dst}")


if __name__ == "__main__":
    main()
