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
uv_index_args=()
use_mirror=0
if (($# > 0)); then
  args=("$@")
  for ((i = 0; i < ${#args[@]}; i++)); do
    case "${args[i]}" in
      --index-url)
        if ((i + 1 < ${#args[@]})); then
          uv_index_args=(--index-url "${args[i + 1]}")
        fi
        ;;
      --index-url=*)
        uv_index_args=(--index-url "${args[i]#--index-url=}")
        ;;
      --use-mirror)
        use_mirror=1
        ;;
    esac
  done
fi

if ((use_mirror == 1)); then
  github_prefix="${GITHUB_PREFIX:-https://gh-proxy.com/}"
  github_prefix="${github_prefix%/}/"
  export GITHUB_PREFIX="$github_prefix"
  export UV_PYTHON_INSTALL_MIRROR="${UV_PYTHON_INSTALL_MIRROR:-${github_prefix}https://github.com/astral-sh/python-build-standalone/releases/download}"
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
if ((${#uv_index_args[@]} > 0)); then
  exec uv run "${uv_bootstrap_args[@]}" "${uv_index_args[@]}" -- \
    python -P -m rpent.cli.install "$@"
else
  exec uv run "${uv_bootstrap_args[@]}" -- \
    python -P -m rpent.cli.install "$@"
fi
