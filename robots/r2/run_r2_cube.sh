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
# Unified real-R2 Rubik's Cube launcher (ROS 2 Humble + RFrame + /robot_description).
#
# Common examples:
#   bash robots/r2/run_r2_cube.sh --stage recover
#   bash robots/r2/run_r2_cube.sh --stage recover --status-only
#   bash robots/r2/run_r2_cube.sh --unlock --stage check
#   bash robots/r2/run_r2_cube.sh --stage gripper
#   bash robots/r2/run_r2_cube.sh --stage start
#   bash robots/r2/run_r2_cube.sh --stage handoff --save-video
#   bash robots/r2/run_r2_cube.sh --stage vision_static --vision-samples 5 --save-video
#   bash robots/r2/run_r2_cube.sh --stage recenter --already-holding --save-video
#   bash robots/r2/run_r2_cube.sh --stage twist_top --already-holding --roundtrip --trials 3 --save-video
#   bash robots/r2/run_r2_cube.sh --stage twist_side --already-holding --roundtrip --trials 3 --save-video
#   bash robots/r2/run_r2_cube.sh --stage switch_holder --already-holding --roundtrip --save-video
#   bash robots/r2/run_r2_cube.sh --stage reorient_y --already-holding --save-video
#   bash robots/r2/run_r2_cube.sh --stage pickup --table-height 0.90 --save-video
#   bash robots/r2/run_r2_cube.sh --unlock --stage solve --already-holding --scramble-steps 4 --seed 42 --save-video

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BUNDLE_ROOT="${BUNDLE_ROOT:-${HOME}/r2_mujoco_rubiks_foundationpose_bundle}"
if [ -z "${PYTHON_BIN:-}" ]; then
    if [ -n "${VIRTUAL_ENV:-}" ] && [ -x "${VIRTUAL_ENV}/bin/python" ]; then
        PYTHON_BIN="${VIRTUAL_ENV}/bin/python"
    elif [ -x "${REPO_ROOT}/.venv-r2/bin/python" ]; then
        PYTHON_BIN="${REPO_ROOT}/.venv-r2/bin/python"
    else
        PYTHON_BIN=""
    fi
fi

set +u
[ -f /opt/ros/humble/setup.bash ] && source /opt/ros/humble/setup.bash
if [ -z "${PYTHON_BIN}" ]; then
    [ -f /opt/use_py310_for_humble.sh ] && source /opt/use_py310_for_humble.sh
    for setup_file in /opt/robby/r-types-vendors/setup.bash /opt/robby/r-types/setup.bash; do
        [ -f "${setup_file}" ] && source "${setup_file}"
    done
elif "${PYTHON_BIN}" -c 'import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 10) else 1)' 2>/dev/null; then
    for setup_file in /opt/robby/r-types-vendors/setup.bash /opt/robby/r-types/setup.bash; do
        [ -f "${setup_file}" ] && source "${setup_file}"
    done
    export LD_LIBRARY_PATH="/opt/boost_py310/lib:/opt/py310/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    VENV_SP="$(PYTHONPATH="" "${PYTHON_BIN}" -c 'import os, sys; print(os.path.join(sys.prefix, "lib", f"python{sys.version_info.major}.{sys.version_info.minor}", "site-packages"))')"
    CLEAN_PYTHONPATH="$(PYTHONPATH="${PYTHONPATH:-}" "${PYTHON_BIN}" -S -c 'import os; parts = [p for p in os.environ.get("PYTHONPATH", "").split(":") if p and p != "/opt/py310/lib/python3.10/site-packages"]; print(":".join(parts))')"
    PYTHONPATH="${VENV_SP}${CLEAN_PYTHONPATH:+:${CLEAN_PYTHONPATH}}:/opt/py310/lib/python3.10/site-packages"
else
    PYTHONPATH=""
fi
set -u
PYTHON_BIN="${PYTHON_BIN:-python3}"

unset PYTHONNOUSERSITE RMW_IMPLEMENTATION ROS_DOMAIN_ID R2_URDF_PATH
export FASTRTPS_DEFAULT_PROFILES_FILE="${FASTRTPS_DEFAULT_PROFILES_FILE:-/opt/robbyant/dynamic_participant.xml}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export FOUNDATIONPOSE_DIR="${FOUNDATIONPOSE_DIR:-${BUNDLE_ROOT}/foundationpose_assets/FoundationPose}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export _RPENT_R2_BOOTSTRAPPED=1

exec "${PYTHON_BIN}" -m robots.r2.cli "$@"
