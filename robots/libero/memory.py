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

"""Model selection and complete, revision-isolated LIBERO memory downloads."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path, PurePosixPath

from rpent.memory.model import select_model_version
from rpent.memory.source import VerifiedMemorySource, parse_repo
from rpent.robots.robot_spec import RunConfig
from rpent.utils.config import get_memory_dir
from rpent.utils.logging import get_logger

logger = get_logger("memory")
GPT5 = "GPT_5.5_xhigh"
ASTRA = "GPT_6_astra_low"
MEMORY_VERSIONS = ("auto", GPT5, ASTRA)
DEFAULT_REPO = "RLinf/RPent-memory"


def validate_options(args: argparse.Namespace) -> None:
    """Check memory options without starting services or downloading files."""
    if getattr(args, "memory_version", "auto") != "auto" and (
        getattr(args, "explore", False)
        or getattr(args, "memory_profile", None) == "local"
    ):
        raise ValueError(
            "--memory-version requires --memory-profile hf; local memory and exploration use --memory-dir"
        )
    if (
        getattr(args, "planner", None) == "flash"
        and getattr(args, "memory_version", "auto") == ASTRA
    ):
        raise ValueError(f"{ASTRA} has no Flash/Task Card replay assets; choose {GPT5}")


def prepare_memory(
    args: argparse.Namespace, config: RunConfig
) -> VerifiedMemorySource | None:
    """Bind the selected corpus before each task starts."""
    validate_options(args)
    profile = getattr(args, "memory_profile", None) or (
        "local" if getattr(args, "explore", False) else "hf"
    )
    if profile == "local":
        root = (
            Path(
                config.prompt_vars.get("memory_dir")
                or getattr(args, "memory_dir", None)
                or get_memory_dir("libero")
            )
            .expanduser()
            .resolve()
        )
        return _published_source(root)
    version = select_version(
        getattr(args, "memory_version", "auto"), model=args.model, planner=args.planner
    )
    repo, revision = (
        parse_repo(args.memory_repo) if args.memory_repo else (None, "main")
    )
    root = sync_version(
        version=version,
        revision=revision,
        repo_id=repo,
        cache_dir=get_memory_dir("libero") / ".versions",
    )
    if args.planner == "flash":
        replay_directory(root)
    config.prompt_vars["memory_dir"] = root
    config.prompt_vars["memory_version"] = version
    return _published_source(root)


def select_version(
    version: str = "auto", *, model: str | None = None, planner: str = "api"
) -> str:
    """Select a corpus without changing the running model or reasoning effort."""
    if version not in MEMORY_VERSIONS:
        raise ValueError(f"Unknown memory version: {version!r}")
    if version != "auto":
        return version
    if planner == "flash":
        return GPT5
    return select_model_version(
        version,
        model=model,
        planner=planner,
        model_versions={"gpt-5.5": GPT5, "gpt-6-astra": ASTRA},
        default_version=GPT5,
    )


def replay_directory(root: Path) -> Path:
    """Locate generated Flash plans or the published Task Card replay assets."""
    for name in ("flash", "task_card"):
        directory = root / name
        if directory.is_dir() and any(directory.glob("*_plan.json")):
            return directory
    raise ValueError(
        f"Memory {root} has no Flash/Task Card replay assets. "
        f"Select --memory-version {GPT5} or provide a local replay corpus."
    )


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _safe_relative(name: str) -> bool:
    if not isinstance(name, str):
        return False
    path = PurePosixPath(name)
    return (
        bool(name)
        and not path.is_absolute()
        and ".." not in path.parts
        and name == path.as_posix()
    )


def _matches_files(root: Path, files: dict[str, str]) -> bool:
    try:
        actual = {
            path.relative_to(root).as_posix()
            for path in root.rglob("*")
            if path.is_file() or path.is_symlink()
        }
        return (
            bool(files)
            and actual == set(files)
            and all(
                _safe_relative(name) and _hash(root / name) == digest
                for name, digest in files.items()
            )
        )
    except (OSError, ValueError, TypeError, AttributeError, KeyError):
        return False


def _read_receipt(root: Path, *, expected_version: str | None = None) -> dict | None:
    try:
        receipt = json.loads((root.parent / f"{root.name}.receipt.json").read_text())
        version = receipt.get("version", root.name)
        if (
            (expected_version is None or version == expected_version)
            and version in (GPT5, ASTRA)
            and receipt.get("prefix") == f"libero/{version}/"
            and _matches_files(root, receipt["files"])
        ):
            return receipt
    except (OSError, ValueError, TypeError, AttributeError, KeyError):
        pass
    return None


def _published_source(root: Path) -> VerifiedMemorySource | None:
    receipt = _read_receipt(root)
    if (
        receipt
        and isinstance(receipt.get("repo"), str)
        and receipt.get("version") in (ASTRA, GPT5)
        and _is_commit(receipt.get("commit"))
    ):
        return VerifiedMemorySource(
            root.resolve(),
            receipt["repo"],
            receipt["commit"],
            receipt["version"],
            receipt["files"],
        )
    return None


def _write_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def _is_commit(value: str) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 40
        and all(character in "0123456789abcdefABCDEF" for character in value)
    )


def sync_version(
    *,
    version: str,
    cache_dir: Path,
    repo_id: str | None = None,
    revision: str = "main",
    output_dir: Path | None = None,
) -> Path:
    """Download one complete corpus; reuse only its verified cache on outage.

    Published file hashes come from ``libero/manifest.json``. A receipt is
    written after every selected file has downloaded, then checked on every
    reuse. Ref pointers are scoped to the repository, requested revision and
    version. Historical unversioned layouts require their matching client.
    """
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    if version not in (GPT5, ASTRA):
        raise ValueError("sync_version requires a resolved memory version")
    if not isinstance(revision, str) or not revision.strip():
        raise ValueError("memory revision cannot be empty")
    pinned_commit = revision.lower() if _is_commit(revision) else None
    repo_id = repo_id or os.environ.get("RPENT_MEMORY_HF_REPO", DEFAULT_REPO)
    key = hashlib.sha256(repo_id.encode()).hexdigest()[:20]
    base = Path(cache_dir).resolve() / key
    base.mkdir(parents=True, exist_ok=True)
    ref_key = hashlib.sha256(f"{revision}:{version}".encode()).hexdigest()
    ref = base / f"{ref_key}.json"
    with (base / "sync.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # Resolve the requested ref before consulting its cache. Never fall
        # back to another version, or to a different explicitly pinned commit.
        offline = os.environ.get("HF_HUB_OFFLINE", "").upper() in (
            "1",
            "YES",
            "TRUE",
            "ON",
        )
        info = None
        try:
            if offline:
                raise ConnectionError("HF_HUB_OFFLINE")
            info = HfApi().repo_info(
                repo_id, repo_type="dataset", revision=pinned_commit or revision
            )
        except Exception as exc:
            try:
                if pinned_commit is not None:
                    # An immutable request addresses its snapshot directly,
                    # including when it was originally fetched through a branch.
                    sha = pinned_commit
                else:
                    pointer = json.loads(ref.read_text())
                    if (
                        pointer.get("repo") != repo_id
                        or pointer.get("version") != version
                    ):
                        raise ValueError("cache pointer identity mismatch")
                    sha = pointer["commit"]
                if not _is_commit(sha):
                    raise ValueError("invalid cached commit")
                sha = sha.lower()
                root = base / "snapshots" / sha / version
                receipt = _read_receipt(root, expected_version=version)
                if receipt is None:
                    raise ValueError("incomplete or modified cache")
            except (
                OSError,
                ValueError,
                KeyError,
                TypeError,
                AttributeError,
            ) as cache_exc:
                raise RuntimeError(
                    f"Cannot resolve {repo_id}@{revision}: no complete cache for {version}"
                ) from cache_exc
            logger.warning(
                "Memory Hub unavailable (%s); using verified %s",
                type(exc).__name__,
                root,
            )
        else:
            sha = info.sha
            if not _is_commit(sha) or (
                pinned_commit is not None and sha.lower() != pinned_commit
            ):
                raise ValueError(
                    "Hub response does not match the requested memory commit"
                )
            sha = sha.lower()
            root = base / "snapshots" / sha / version
            receipt = _read_receipt(root, expected_version=version)
            if receipt is None:
                names = [entry.rfilename for entry in info.siblings]
                prefix = f"libero/{version}/"
                selected = [name for name in names if name.startswith(prefix)]
                if not selected:
                    raise ValueError(
                        f"{repo_id}@{sha} has no versioned {version} corpus. "
                        "Download the current versioned dataset; historical "
                        "unversioned layouts require the matching historical client."
                    )
                manifest_path = hf_hub_download(
                    repo_id,
                    "libero/manifest.json",
                    repo_type="dataset",
                    revision=sha,
                )
                manifest = json.loads(Path(manifest_path).read_text())
                expected = manifest["versions"][version]["files"]
                relative = [name.removeprefix(prefix) for name in selected]
                if any(not _safe_relative(name) for name in relative):
                    raise ValueError("Unsafe memory file path")
                if set(relative) != set(expected):
                    raise ValueError(
                        "Memory manifest does not match the selected file list"
                    )
                if "MEMORY.md" not in relative:
                    raise ValueError("Memory corpus is missing MEMORY.md")
                snapshot = Path(
                    snapshot_download(
                        repo_id,
                        repo_type="dataset",
                        revision=sha,
                        allow_patterns=selected,
                    )
                )
                root.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=root.parent) as staging:
                    corpus = Path(staging) / version
                    hashes = {}
                    for name in relative:
                        dest = corpus / name
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(snapshot / prefix / name, dest)
                        hashes[name] = _hash(dest)
                    if hashes != expected:
                        raise ValueError("Memory file checksum mismatch")
                    if root.exists():
                        shutil.rmtree(root)
                    corpus.replace(root)
                    receipt = {"prefix": prefix, "files": hashes}
        origin = {"repo": repo_id, "commit": sha, "version": version}
        # Upgrade verified caches written before receipts included their HF origin.
        receipt_path = root.parent / f"{version}.receipt.json"
        if any(receipt.get(k) != v for k, v in origin.items()):
            receipt.update(origin)
            _write_json(receipt_path, receipt)
        if info is not None:
            _write_json(ref, origin)
    logger.info("memory: %s @ %s, root=%s", version, sha, root)
    if output_dir is not None:
        target = Path(output_dir)
        destination = target.parent.resolve() / target.name
        if destination != root:
            exported_receipt = destination.with_name(f"{destination.name}.receipt.json")
            if destination.exists() or destination.is_symlink():
                raise ValueError(
                    f"Output directory already exists: {destination}; choose a new directory"
                )
            if exported_receipt.exists() or exported_receipt.is_symlink():
                raise ValueError(f"Memory receipt already exists: {exported_receipt}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=destination.parent) as staging:
                copy = Path(staging) / "corpus"
                shutil.copytree(root, copy)
                if not _matches_files(copy, receipt["files"]):
                    raise ValueError("Memory contents changed during export")
                staged_receipt = Path(staging) / "receipt.json"
                staged_receipt.write_text(json.dumps(receipt, indent=2) + "\n")
                exported_receipt.hardlink_to(staged_receipt)
                try:
                    copy.rename(destination)
                except BaseException:
                    exported_receipt.unlink()
                    raise
        root = destination
    return root


def main(argv: list[str] | None = None) -> int:
    """Download a LIBERO corpus without starting robot services."""
    parser = argparse.ArgumentParser(prog="python -m robots.libero.memory")
    commands = parser.add_subparsers(dest="command", required=True)
    sync = commands.add_parser(
        "sync", help="Download one model-specific LIBERO corpus."
    )
    sync.add_argument("--memory-version", choices=MEMORY_VERSIONS, default="auto")
    sync.add_argument("--model", default=None)
    sync.add_argument(
        "--planner",
        choices=["api", "codex", "claude_code", "flash"],
        default="api",
        help="Planner backend (default: api); codex uses CODEX_MODEL when --model is omitted.",
    )
    sync.add_argument("--revision", default="main", help="Hub commit, tag or branch.")
    sync.add_argument(
        "--output-dir", type=Path, help="Copy into a new local corpus directory."
    )
    args = parser.parse_args(argv)
    version = select_version(
        args.memory_version, model=args.model, planner=args.planner
    )
    root = sync_version(
        version=version,
        revision=args.revision,
        cache_dir=get_memory_dir("libero") / ".versions",
        output_dir=args.output_dir,
    )
    print(root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
