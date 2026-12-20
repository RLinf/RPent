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

# RLinf-aligned entrypoint delegating to RPent's declarative component installer.
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd "$script_dir/.." && pwd)

print_help() {
  cat <<'EOF'
Usage:
  bash requirements/install.sh [embodied] [options]
  bash requirements/install.sh <list|check|install|doctor> [options]

Component selectors (repeatable; bare names or prefixed IDs both work):
  --robot, --env <name>   Robot integration (e.g. libero -> robot-libero)
  --sim <name>            Simulator service (e.g. libero -> sim-libero)
  --model <name>          Action/perception model (e.g. openpi -> model-openpi)
  --tool <name>           Optional tool (e.g. flywheel -> tool-flywheel)
  --infra <name>          Infrastructure environment (e.g. dev -> infra-dev)

Common options:
  --venv <dir>            Target virtualenv path
  --python <version>      Python version (e.g. 3.11 or 3.12)
  --torch-backend <name>  Set UV_TORCH_BACKEND (auto, cpu, cu124, cu126, cu128)
  --index-url <url>       Override the primary Python package index URL
  --use-mirror            Use China mirrors (PyPI, Python downloads, GitHub)
  --dry-run               Print generated requirements without installing
  --force                 Recreate an existing virtualenv at --venv
  --no-probe              Skip post-install import probes
  -h, --help              Show this help message and exit

Examples:
  bash requirements/install.sh --robot libero --venv .venv-libero
  bash requirements/install.sh --env libero --model openpi --venv .venv-libero --use-mirror
  bash requirements/install.sh --infra dev --venv .venv-dev
  bash requirements/install.sh list
  bash requirements/install.sh doctor --venv .venv-libero
EOF
}

if (($# == 0)); then
  print_help
  exit 0
fi

root_args=()
case "$1" in
  --root)
    if (($# >= 2)); then
      root_args=("$1" "$2")
      shift 2
    else
      exec "$repo_root/rpent-install.sh" "$@"
    fi
    ;;
  --root=*)
    root_args=("$1")
    shift
    ;;
esac

if (($# == 0)); then
  print_help
  exit 0
fi

case "$1" in
  -h|--help)
    print_help
    exit 0
    ;;
  list|check|install|doctor)
    exec "$repo_root/rpent-install.sh" ${root_args[@]+"${root_args[@]}"} "$@"
    ;;
  embodied)
    shift
    if (($# == 0)); then
      print_help
      exit 0
    fi
    exec "$repo_root/rpent-install.sh" ${root_args[@]+"${root_args[@]}"} install "$@"
    ;;
  *)
    exec "$repo_root/rpent-install.sh" ${root_args[@]+"${root_args[@]}"} install "$@"
    ;;
esac
