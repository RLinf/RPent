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

# Thin compatibility wrapper delegating to rpent.install.bootstrap so mirror
# validation and uv invocation live in one Python implementation.
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
py="${RPENT_PYTHON:-python3}"

if command -v "$py" >/dev/null 2>&1 && "$py" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)' >/dev/null 2>&1; then
  exec env \
    PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}" \
    RPENT_DEFAULT_ROOT="$repo_root" \
    "$py" -m rpent.install.bootstrap "$@"
fi

uv_bin="${RPENT_UV:-uv}"
if ! command -v "$uv_bin" >/dev/null 2>&1; then
  echo "uv is required to bootstrap rpent-install:" >&2
  echo "https://docs.astral.sh/uv/getting-started/installation/" >&2
  exit 1
fi

exec env \
  PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}" \
  RPENT_DEFAULT_ROOT="$repo_root" \
  "$uv_bin" run --no-project --python ">=3.10,<3.13" -- python -c \
  'import sys; sys.path[:1] == [""] and sys.path.pop(0); from rpent.install.bootstrap import run_install_command; raise SystemExit(run_install_command(sys.argv[1:]))' \
  "$@"
