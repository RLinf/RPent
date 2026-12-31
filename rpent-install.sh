#!/usr/bin/env bash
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

set -euo pipefail

# Bootstrap rpent-install from a fresh checkout while preserving the caller's
# working directory so relative --venv and --root arguments resolve naturally.
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

if ! command -v uv >/dev/null 2>&1; then
  echo "uv is required to bootstrap rpent-install:" >&2
  echo "https://docs.astral.sh/uv/getting-started/installation/" >&2
  exit 1
fi

export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}"
export RPENT_DEFAULT_ROOT="$repo_root"
export RPENT_INSTALL_BOOTSTRAP=1
export RPENT_CALLER_VENV="${VIRTUAL_ENV:-}"

# Normalize optional leading --root and implied `install` (or RLinf's `embodied` token).
root_args=()
if (($# > 0)); then
  case "$1" in
    --root)
      if (($# >= 2)); then
        root_args=("$1" "$2")
        shift 2
      fi
      ;;
    --root=*)
      root_args=("$1")
      shift
      ;;
  esac
fi

if (($# == 0)); then
  set -- ${root_args[@]+"${root_args[@]}"} --help
else
  case "$1" in
    -h|--help|list|check|install|doctor|--root)
      set -- ${root_args[@]+"${root_args[@]}"} "$@"
      ;;
    embodied)
      shift
      if (($# == 0)); then
        set -- ${root_args[@]+"${root_args[@]}"} install --help
      else
        set -- ${root_args[@]+"${root_args[@]}"} install "$@"
      fi
      ;;
    *)
      set -- ${root_args[@]+"${root_args[@]}"} install "$@"
      ;;
  esac
fi

uv_index_args=()
use_mirror=0
if (($# > 0)); then
  args=("$@")
  for ((i = 0; i < ${#args[@]}; i++)); do
    case "${args[i]}" in
      --index-url)
        if ((i + 1 < ${#args[@]})); then
          uv_index_args=(--default-index "${args[i + 1]}")
        fi
        ;;
      --index-url=*)
        uv_index_args=(--default-index "${args[i]#--index-url=}")
        ;;
      --use-mirror)
        use_mirror=1
        ;;
    esac
  done
fi

if ((use_mirror == 1)); then
  # Trim leading/trailing whitespace and any trailing slashes in pure bash.
  github_prefix="${GITHUB_PREFIX:-}"
  github_prefix="${github_prefix#"${github_prefix%%[![:space:]]*}"}"
  github_prefix="${github_prefix%"${github_prefix##*[![:space:]]}"}"
  if [[ -z "$github_prefix" ]]; then
    github_prefix="https://gh-proxy.com"
  fi
  while [[ "$github_prefix" == */ ]]; do
    github_prefix="${github_prefix%/}"
  done
  if [[ "$github_prefix" == http://* || "$github_prefix" == https://* ]]; then
    github_prefix="${github_prefix}/"
    export GITHUB_PREFIX="$github_prefix"
    if [[ -z "${UV_PYTHON_INSTALL_MIRROR:-}" ]]; then
      export UV_PYTHON_INSTALL_MIRROR="${github_prefix}https://github.com/astral-sh/python-build-standalone/releases/download"
    fi
  fi
  if ((${#uv_index_args[@]} == 0)) && [[ -z "${UV_DEFAULT_INDEX:-}" && -z "${UV_INDEX_URL:-}" ]]; then
    export UV_DEFAULT_INDEX="https://mirrors.aliyun.com/pypi/simple"
  fi
fi

uv_bootstrap_args=(
  --no-project
  --python ">=3.10,<3.13"
  --with packaging
  --with "tomli>=2; python_version < '3.11'"
)
# Strip CWD from sys.path in Python 3.10+ without requiring Python 3.11's -P flag.
bootstrap_py='import runpy, sys; sys.path[:1] == [""] and sys.path.pop(0); runpy.run_module("rpent.cli.install", run_name="__main__", alter_sys=True)'
if ((${#uv_index_args[@]} > 0)); then
  exec uv run "${uv_bootstrap_args[@]}" "${uv_index_args[@]}" -- \
    python -c "$bootstrap_py" "$@"
else
  exec uv run "${uv_bootstrap_args[@]}" -- \
    python -c "$bootstrap_py" "$@"
fi
