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
# Configure an RPent robot-r2 Python 3.10 virtualenv on a physical Robbyant R2
# host so that:
#   1. The virtualenv's site-packages always takes precedence over /opt/py310
#      entries exported in PYTHONPATH by /opt/use_py310_for_humble.sh.
#   2. Onboard ROS 2 Humble, /opt/robby/r-types, and RFrame packages are bridged
#      cleanly after the virtualenv's own packages.
#   3. Optional CUDA PyTorch + FoundationPose dependencies (including offline
#      nvdiffrast from BUNDLE_ROOT) are installed into the virtualenv when
#      available on the R2 host.
#
# Usage:
#   bash robots/r2/setup_r2_host.sh [--venv .venv-r2] [--skip-foundationpose]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
VENV_DIR="${VIRTUAL_ENV:-${REPO_ROOT}/.venv-r2}"
INSTALL_FP=1
BUNDLE_ROOT="${BUNDLE_ROOT:-${HOME}/r2_mujoco_rubiks_foundationpose_bundle}"

while (($# > 0)); do
    case "$1" in
        --venv)
            VENV_DIR="$2"
            shift 2
            ;;
        --venv=*)
            VENV_DIR="${1#--venv=}"
            shift
            ;;
        --skip-foundationpose)
            INSTALL_FP=0
            shift
            ;;
        -h|--help)
            echo "Usage: bash robots/r2/setup_r2_host.sh [--venv .venv-r2] [--skip-foundationpose]"
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 2
            ;;
    esac
done

PYTHON_BIN="${VENV_DIR}/bin/python"
if [ ! -x "${PYTHON_BIN}" ]; then
    echo "Virtualenv Python not found at ${PYTHON_BIN}. Run './rpent-install.sh install robot-r2 --python 3.10 --venv ${VENV_DIR}' first." >&2
    exit 1
fi

UV_BIN="${UV_BIN:-$(command -v uv || echo "${HOME}/.local/bin/uv")}"

SITE_PACKAGES="$(PYTHONPATH="" "${PYTHON_BIN}" -c 'import os, sys; print(os.path.join(sys.prefix, "lib", f"python{sys.version_info.major}.{sys.version_info.minor}", "site-packages"))')"
PTH_FILE="${SITE_PACKAGES}/00_rpent_r2_host.pth"

cat > "${PTH_FILE}" <<'EOF'
import os, sys; sp = os.path.join(sys.prefix, "lib", f"python{sys.version_info.major}.{sys.version_info.minor}", "site-packages"); (sys.path.remove(sp) if sp in sys.path else None); sys.path.insert(1 if sys.path else 0, sp); [((sys.path.remove(p) if p in sys.path else None), sys.path.append(p)) for p in ("/opt/ros/humble/lib/python3.10/site-packages", "/opt/humble_thirdparty/lib/python3.10/site-packages", "/ws/install/lib/python3.10/dist-packages", "/opt/robby/r-types/lib/python3.10/site-packages", "/opt/robby/r-types-vendors/lib/python3.10/site-packages", "/opt/py310/lib/python3.10/site-packages") if os.path.isdir(p)]; os.environ.setdefault("FASTRTPS_DEFAULT_PROFILES_FILE", "/opt/robbyant/dynamic_participant.xml")
EOF
echo "[r2-host] Wrote sys.path priority & ROS 2 bridge: ${PTH_FILE}"

# Bridge onboard RFrame C-extension package (/usr/lib/python3/dist-packages/rframe)
# before falling back to any standalone wheel.
if [ -d "/usr/lib/python3/dist-packages/rframe" ]; then
    if [ -d "${SITE_PACKAGES}/rframe" ] && [ ! -L "${SITE_PACKAGES}/rframe" ]; then
        "${UV_BIN}" pip uninstall --python "${PYTHON_BIN}" rframe >/dev/null 2>&1 || rm -rf "${SITE_PACKAGES}"/rframe "${SITE_PACKAGES}"/rframe-*.dist-info
    fi
    ln -sfn /usr/lib/python3/dist-packages/rframe "${SITE_PACKAGES}/rframe"
    if [ -d "/usr/lib/python3/dist-packages/rframe_ros2" ]; then
        ln -sfn /usr/lib/python3/dist-packages/rframe_ros2 "${SITE_PACKAGES}/rframe_ros2"
    fi
    echo "[r2-host] Linked onboard RFrame from /usr/lib/python3/dist-packages/rframe"
else
    shopt -s nullglob
    RFRAME_WHLS=(/opt/robby/robby-os-agent/lib/rframe/rframe-*.whl)
    shopt -u nullglob
    if ((${#RFRAME_WHLS[@]} > 0)); then
        "${UV_BIN}" pip install --python "${PYTHON_BIN}" --no-deps "${RFRAME_WHLS[0]}"
    fi
fi

if ((INSTALL_FP == 1)); then
    if ! "${PYTHON_BIN}" -c "import torch; assert torch.cuda.is_available()" >/dev/null 2>&1; then
        CUDA_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu130}"
        echo "[r2-host] Installing CUDA PyTorch (trying local uv cache first)..."
        "${UV_BIN}" pip install --python "${PYTHON_BIN}" --offline --index-url "${CUDA_INDEX_URL}" "torch==2.11.0+cu130" "torchvision==0.26.0+cu130" 2>/dev/null || \
        "${UV_BIN}" pip install --python "${PYTHON_BIN}" --offline --index-url "${CUDA_INDEX_URL}" torch torchvision 2>/dev/null || \
        "${UV_BIN}" pip install --python "${PYTHON_BIN}" --index-url "${CUDA_INDEX_URL}" torch torchvision || \
            echo "[r2-host] Warning: could not install CUDA torch from ${CUDA_INDEX_URL}; set TORCH_INDEX_URL if needed." >&2
    fi

    echo "[r2-host] Installing FoundationPose Python dependencies..."
    "${UV_BIN}" pip install --python "${PYTHON_BIN}" --offline \
        kornia kornia-rs ruamel.yaml transformations warp-lang omegaconf joblib psutil pandas matplotlib h5py setuptools wheel 2>/dev/null || \
    "${UV_BIN}" pip install --python "${PYTHON_BIN}" \
        kornia kornia-rs ruamel.yaml transformations warp-lang omegaconf joblib psutil pandas matplotlib h5py setuptools wheel

    if ! "${PYTHON_BIN}" -c "import torch, _nvdiffrast_c" >/dev/null 2>&1; then
        NVDIFFRAST_SRC="${BUNDLE_ROOT}/foundationpose_assets/nvdiffrast"
        if [ -d "${NVDIFFRAST_SRC}" ] && "${PYTHON_BIN}" -c "import torch" >/dev/null 2>&1; then
            echo "[r2-host] Building offline nvdiffrast from ${NVDIFFRAST_SRC}..."
            export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
            export PATH="${CUDA_HOME}/bin:${PATH}"
            "${UV_BIN}" pip install --python "${PYTHON_BIN}" --no-deps --no-build-isolation "${NVDIFFRAST_SRC}"
        fi
    fi
fi

"${PYTHON_BIN}" -c '
import typing_extensions, pydantic_ai
print("[r2-host] Planner check OK:", typing_extensions.__file__)
for mod in ("rclpy", "r2_motion_msgs", "rframe", "torch", "nvdiffrast"):
    try:
        m = __import__(mod)
        loc = getattr(m, "__file__", m)
        print(f"[r2-host] {mod}: OK ({loc})")
    except Exception as exc:
        print(f"[r2-host] {mod}: unavailable ({exc})")
'
