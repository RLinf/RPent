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

unset PYTHONPATH VIRTUAL_ENV CONDA_PREFIX UV_NO_CACHE

if [[ $# -ne 2 ]]; then
  echo "Usage: $0 <output-dir> <venv-cache-root>" >&2
  exit 2
fi

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
out_dir=$1
cache_root=$2
shared_root=${RPENT_SHARED_ROOT:-/mnt/public/rpent_shared}
test_timeout=${RPENT_TEST_TIMEOUT:-45m}
pytest_timeout=${RPENT_GPU_PYTEST_TIMEOUT_SECONDS:-1800}

ROBODOJO_BASE_REPO="https://github.com/RoboDojo-Benchmark/RoboDojo.git"
ROBODOJO_PR87_SHA="688dd74fed9be3b1dd76ad4cd459c0a3e7f83ec5"
XPOLICYLAB_SHA="5d0be1499634d3176258c8f2e31f5fe816497b0a"

if [[ ! "${CUDA_VISIBLE_DEVICES:-}" =~ ^[0-9]+,[0-9]+$ ]]; then
  echo "CUDA_VISIBLE_DEVICES must list two numeric GPU ordinals (got ${CUDA_VISIBLE_DEVICES:-<unset>})" >&2
  exit 1
fi

mkdir -p "$out_dir"
out_dir=$(cd "$out_dir" && pwd)

# Resolve the cached robot-robodojo venv prepared before GPU slot acquisition.
INSTALL_COMPONENT=""
INSTALL_HAS_EVAL="0"
INSTALL_CACHE_HASH=""
INSTALL_MATERIALIZE_PKGS=()
INSTALL_REINSTALL_PKGS=()
INSTALL_POST_CMDS=()
eval "$(python3 "$repo_root/tests/e2e_tests/suite.py" install-meta robot-robodojo)"
venv_dir="$cache_root/robot-robodojo-${INSTALL_CACHE_HASH}"
if [[ ! -f "$venv_dir/.rpent-ci-ready" ]]; then
  echo "Cached robot-robodojo venv is not ready at $venv_dir" >&2
  exit 1
fi
venv_python="$venv_dir/bin/python"

# Ensure editable IsaacLab packages from shared assets are wired into the venv.
SUITE_COMPONENT=""
SUITE_CACHE_HASH=""
SUITE_POST_INSTALL_CMD=()
eval "$(python3 "$repo_root/tests/e2e_tests/suite.py" eval-meta robodojo "$out_dir" "$venv_python")"
if ((${#SUITE_POST_INSTALL_CMD[@]} > 0)); then
  cmd_bin="${SUITE_POST_INSTALL_CMD[0]}"
  if [[ -x "$venv_dir/bin/$cmd_bin" ]]; then
    SUITE_POST_INSTALL_CMD[0]="$venv_dir/bin/$cmd_bin"
  fi
  python3 - "$venv_dir/.rpent-post-install.lock" "${SUITE_POST_INSTALL_CMD[@]}" <<'PY'
import fcntl
import os
import subprocess
import sys

lock_path, *cmd = sys.argv[1:]
fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o666)
try:
    fcntl.flock(fd, fcntl.LOCK_EX)
    subprocess.run(cmd, check=True)
finally:
    fcntl.flock(fd, fcntl.LOCK_UN)
    os.close(fd)
PY
fi

# Assign the larger-memory GPU to VPP2 (auto CPU-offloads on < 60 GiB GPUs) and the other to XPolicyLab.
IFS=',' read -r gpu_a gpu_b <<<"$CUDA_VISIBLE_DEVICES"
read -r env_gpu vpp2_gpu < <(
  python3 - "$gpu_a" "$gpu_b" <<'PY'
import subprocess
import sys

a, b = sys.argv[1], sys.argv[2]
try:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.total", "--format=csv,noheader,nounits"],
        text=True,
    )
    mem = {}
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            mem[parts[0]] = int(parts[1])
    if mem.get(a, 0) > mem.get(b, 0):
        print(f"{b} {a}")
    else:
        print(f"{a} {b}")
except Exception:
    print(f"{a} {b}")
PY
)
echo "[xpolicylab-e2e] env_gpu=$env_gpu vpp2_gpu=$vpp2_gpu venv=$venv_dir"

# Each run owns its source checkouts and results. Reuse only the assets and Git objects.
runtime_root="$out_dir/robodojo-xpolicylab"
seed_root=${RPENT_XPOLICYLAB_ROOT:-$shared_root/assets/robodojo-xpolicylab}
assets_src="$shared_root/assets/robodojo/Assets"
if [[ -e "$seed_root/.git" && -e "$seed_root/XPolicyLab/.git" ]]; then
  git clone --no-checkout "$seed_root" "$runtime_root"
  git -C "$runtime_root" checkout --detach "$ROBODOJO_PR87_SHA"
  git clone --no-checkout "$seed_root/XPolicyLab" "$runtime_root/XPolicyLab"
  if [[ -d "$seed_root/Assets" ]]; then
    assets_src="$seed_root/Assets"
  fi
else
  git -c http.version=HTTP/1.1 clone --no-checkout "$ROBODOJO_BASE_REPO" "$runtime_root"
  git -c http.version=HTTP/1.1 -C "$runtime_root" fetch origin pull/87/head:pr-87
  git -C "$runtime_root" checkout --detach "$ROBODOJO_PR87_SHA"
  git -c http.version=HTTP/1.1 -C "$runtime_root" submodule update --init XPolicyLab
  git -c http.version=HTTP/1.1 -C "$runtime_root/XPolicyLab" fetch origin "$XPOLICYLAB_SHA"
fi
git -C "$runtime_root/XPolicyLab" checkout --detach "$XPOLICYLAB_SHA"
if [[ ! -d "$assets_src" ]]; then
  echo "RoboDojo Assets directory not found at $assets_src" >&2
  exit 1
fi
ln -s "$(realpath "$assets_src")" "$runtime_root/Assets"

# Enable depth and camera calibration outputs per docs/simulators/robodojo.rst.
python3 - "$runtime_root" <<'PY'
import re
import sys
from pathlib import Path

root = Path(sys.argv[1])

arx_path = root / "env_cfg/arx_x5.yml"
arx_text = arx_path.read_text(encoding="utf-8")
for key in ("depth", "intrinsic_matrix", "extrinsic_matrix"):
    arx_text = re.sub(
        rf"(^\s*{key}:\s*)false\b",
        r"\1true",
        arx_text,
        flags=re.MULTILINE,
    )
arx_path.write_text(arx_text, encoding="utf-8")

cam_path = root / "env_cfg/camera/camera_config.yml"
lines = cam_path.read_text(encoding="utf-8").splitlines(keepends=True)
out_lines = []
in_annotator = False
in_target_cam = False
in_depth_block = False
target_cams = {"cam_head:", "cam_left_wrist:", "cam_right_wrist:"}
for line in lines:
    stripped = line.strip()
    indent = len(line) - len(line.lstrip(" "))
    if indent == 0 and stripped:
        in_annotator = stripped == "annotator:"
        in_target_cam = False
        in_depth_block = False
    elif in_annotator and indent == 2 and stripped:
        in_target_cam = stripped in target_cams
        in_depth_block = False
    elif in_target_cam:
        if re.match(r"^\s*enabled:\s*false\b", line):
            line = re.sub(r"false\b", "true", line, count=1)
        elif re.match(r"^\s*#\s*distance_to_image_plane_capture:", line):
            line = re.sub(r"^(\s*)# ?", r"\1", line, count=1)
            in_depth_block = True
        elif in_depth_block:
            if re.match(r"^\s*#\s*(type|device):", line):
                line = re.sub(r"^(\s*)# ?", r"\1", line, count=1)
            elif stripped and not stripped.startswith("#"):
                in_depth_block = False
    out_lines.append(line)
cam_path.write_text("".join(out_lines), encoding="utf-8")
PY

# The generator embeds its working directory in the shared configuration.
# Keep the lock in the shared CI cache so pre-generated assets can be read-only.
(
  assets_root=$(dirname "$(realpath "$runtime_root/Assets")")
  if [[ ! "$assets_root/Assets" -ef "$runtime_root/Assets" ]]; then
    assets_root=$(realpath "$(dirname "$assets_src")")
  fi
  flock -x 9
  if [[ ! -f "$runtime_root/Assets/Robots/x5/curobo.yml" ]]; then
    echo "[xpolicylab-e2e] Generating Assets/Robots/x5/curobo.yml"
    cd "$assets_root"
    "$venv_python" "$runtime_root/utils/update_embodiment_config_path.py"
    test -f "$runtime_root/Assets/Robots/x5/curobo.yml"
  fi
) 9>>"$cache_root/robodojo-curobo.lock"

# Start standalone VPP2 server on vpp2_gpu.
vpp2_python="$shared_root/venvs/vpp2/bin/python"
vpp2_model="$shared_root/models/vpp2"
if [[ ! -x "$vpp2_python" ]]; then
  echo "Shared VPP2 python not found at $vpp2_python" >&2
  exit 1
fi
if [[ ! -d "$vpp2_model" ]]; then
  echo "Shared VPP2 model directory not found at $vpp2_model" >&2
  exit 1
fi

vpp2_port=$(python3 - <<'PY'
import socket
with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
    s.bind(("127.0.0.1", 0))
    print(s.getsockname()[1])
PY
)
vpp2_log="$out_dir/vpp2-server.log"
vpp2_pid=""
pytest_pid=""
session_file="$out_dir/xpolicylab-pytest-session.txt"

cleanup() {
  local status=$?
  if [[ -n "$pytest_pid" ]]; then
    if kill -0 "$pytest_pid" 2>/dev/null; then
      kill -TERM "$pytest_pid" 2>/dev/null || true
      wait "$pytest_pid" || true
    fi
    if ! bash "$repo_root/tests/e2e_tests/run_gpu_suite.sh" verify-cleanup \
        xpolicylab "$out_dir" "$session_file"; then
      if ((status == 0)); then status=1; fi
    fi
  fi
  if [[ -n "$vpp2_pid" ]] && kill -0 "$vpp2_pid" 2>/dev/null; then
    kill -TERM -- "-$vpp2_pid" 2>/dev/null || kill -TERM "$vpp2_pid" 2>/dev/null || true
    for _ in $(seq 1 20); do
      if ! kill -0 "$vpp2_pid" 2>/dev/null; then
        break
      fi
      sleep 0.5
    done
    if kill -0 "$vpp2_pid" 2>/dev/null; then
      kill -KILL -- "-$vpp2_pid" 2>/dev/null || kill -KILL "$vpp2_pid" 2>/dev/null || true
    fi
  fi
  exit "$status"
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

echo "[xpolicylab-e2e] Starting VPP2 server on GPU $vpp2_gpu port $vpp2_port"
CUDA_VISIBLE_DEVICES="$vpp2_gpu" \
  PYTHONPATH="$repo_root" \
  setsid "$vpp2_python" -m components.models.vpp2.server \
    --model-path "$vpp2_model" \
    --host 127.0.0.1 \
    --port "$vpp2_port" \
    >"$vpp2_log" 2>&1 &
vpp2_pid=$!

ready=0
for _ in $(seq 1 150); do
  if ! kill -0 "$vpp2_pid" 2>/dev/null; then
    echo "VPP2 server exited early; tail of $vpp2_log:" >&2
    tail -n 60 "$vpp2_log" >&2 || true
    exit 1
  fi
  if python3 - "$vpp2_port" <<'PY'
import socket, sys
try:
    with socket.create_connection(("127.0.0.1", int(sys.argv[1])), timeout=1):
        sys.exit(0)
except OSError:
    sys.exit(1)
PY
  then
    ready=1
    break
  fi
  sleep 2
done

if ((ready != 1)); then
  echo "Timed out waiting for VPP2 server on port $vpp2_port; tail of $vpp2_log:" >&2
  tail -n 60 "$vpp2_log" >&2 || true
  exit 1
fi
echo "[xpolicylab-e2e] VPP2 server is listening on 127.0.0.1:$vpp2_port"

junit_path="$out_dir/xpolicylab-junit.xml"
cd "$repo_root"
setsid timeout --kill-after=2m "$test_timeout" \
  env \
    CUDA_VISIBLE_DEVICES="$env_gpu" \
    OMNI_KIT_ACCEPT_EULA=YES \
    PYTHONPATH="$repo_root" \
    RPENT_RUN_XPOLICYLAB_INTEGRATION=1 \
    RPENT_XPOLICYLAB_ROOT="$runtime_root" \
    RPENT_ROBODOJO_VLA_ENDPOINT="socket://127.0.0.1:$vpp2_port" \
    RPENT_E2E_OUTPUT_DIR="$out_dir/runs" \
    "$venv_python" -m pytest -v -rs \
      --timeout="$pytest_timeout" \
      --basetemp="$out_dir/pytest-tmp" \
      --junitxml="$junit_path" \
      tests/e2e_tests/robodojo/test_xpolicylab.py &
pytest_pid=$!
echo "$pytest_pid" >"$session_file"
wait "$pytest_pid"

# Fail if pytest skipped all cases instead of running the integration test.
python3 - "$junit_path" <<'PY'
import sys
import xml.etree.ElementTree as ET

root = ET.parse(sys.argv[1]).getroot()
suites = [root] if root.tag == "testsuite" else list(root.findall("testsuite"))
tests = sum(int(s.attrib.get("tests", 0)) for s in suites)
skipped = sum(int(s.attrib.get("skipped", 0)) for s in suites)
failures = sum(int(s.attrib.get("failures", 0)) for s in suites)
errors = sum(int(s.attrib.get("errors", 0)) for s in suites)
if tests == 0 or skipped == tests or failures > 0 or errors > 0:
    print(
        f"Unexpected JUnit summary: tests={tests} skipped={skipped} failures={failures} errors={errors}",
        file=sys.stderr,
    )
    sys.exit(1)
print(f"[xpolicylab-e2e] Passed {tests - skipped}/{tests} integration test(s)")
PY
