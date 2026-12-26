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
#
# Run repository structure checks from a fresh checkout.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

case "${1:-}" in
  layout) module=tests.tooling.layout ;;
  static) module=tests.tooling.static_checks ;;
  *)
    echo "usage: $0 {layout|static} [args...]" >&2
    exit 2
    ;;
esac
shift

probe='import sys; sys.version_info >= (3, 10) or sys.exit(1); __import__("tomllib" if sys.version_info >= (3, 11) else "tomli")'
explicit_python="${PYTHON:-}"
for candidate in "$explicit_python" "${VIRTUAL_ENV:+$VIRTUAL_ENV/bin/python}" .venv-dev/bin/python .venv-unit-cpu/bin/python .venv/bin/python .venv-minimal/bin/python python3.12 python3.11 python3.10 python3; do
  if [[ -z "$candidate" ]]; then
    continue
  fi
  if ! command -v "$candidate" >/dev/null 2>&1; then
    if [[ -n "$explicit_python" && "$candidate" == "$explicit_python" ]]; then
      echo "note: skipping PYTHON='$candidate' (not found)" >&2
    fi
    continue
  fi
  if "$candidate" -c "$probe" >/dev/null 2>&1; then
    exec "$candidate" -m "$module" "$@"
  fi
  if [[ -n "$explicit_python" && "$candidate" == "$explicit_python" ]]; then
    echo "note: skipping PYTHON='$candidate' (requires Python >=3.10 with tomllib/tomli)" >&2
  fi
done

if command -v uv >/dev/null 2>&1; then
  exec uv run --no-project --python 3.11 -- python -m "$module" "$@"
fi
echo "error: requires Python >=3.10 with tomllib (3.11+) or tomli (3.10), or uv" >&2
exit 1
