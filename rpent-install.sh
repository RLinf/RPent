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

export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}"
export RPENT_DEFAULT_ROOT="$repo_root"
export RPENT_INSTALL_BOOTSTRAP=1
export RPENT_CALLER_VENV="${VIRTUAL_ENV:-}"

# Run rpent.cli.install with repo_root ahead of sys.path and CWD stripped so
# Python 3.10 (which ignores PYTHONSAFEPATH) never imports a shadowed rpent.
bootstrap_code='
import os, runpy, sys
root = os.environ["RPENT_DEFAULT_ROOT"]
sys.path = [root, *[p for p in sys.path if p not in ("", root)]]
runpy.run_module("rpent.cli.install", run_name="__main__", alter_sys=True)
'

# Reuse a compatible local Python interpreter before falling back to `uv run`
# so environments with Python 3.10–3.12 + packaging avoid network downloads.
for py in python3 python3.12 python3.11 python3.10; do
  if command -v "$py" >/dev/null 2>&1 && "$py" -c '
import sys
if sys.prefix != sys.base_prefix or not ((3, 10) <= sys.version_info[:2] < (3, 13)):
    raise SystemExit(1)
import packaging
if sys.version_info[:2] == (3, 10):
    import tomli
' >/dev/null 2>&1; then
    exec "$py" -c "$bootstrap_code" "$@"
  fi
done

if ! command -v uv >/dev/null 2>&1; then
  echo "uv is required to bootstrap rpent-install:" >&2
  echo "https://docs.astral.sh/uv/getting-started/installation/" >&2
  exit 1
fi

uv_index_args=()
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
    esac
  done
fi

if ((${#uv_index_args[@]} > 0)); then
  exec uv run --no-project --python '>=3.10,<3.13' "${uv_index_args[@]}" \
    --with packaging --with "tomli; python_version < '3.11'" -- \
    python -c "$bootstrap_code" "$@"
else
  exec uv run --no-project --python '>=3.10,<3.13' \
    --with packaging --with "tomli; python_version < '3.11'" -- \
    python -c "$bootstrap_code" "$@"
fi
