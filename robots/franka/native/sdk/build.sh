#!/usr/bin/env bash
# Rebuild the optional waypoint extension. Never install over the shared Franky wheel.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
py=$("${RPENT_PYTHON_BIN:-python3}" -c 'import sys; print(sys.executable)')
repo=$PWD
src="$repo/robots/franka/native/sdk"
mkdir -p build
work=$(mktemp -d "$repo/build/waypoint-build-XXXXXXXX")
echo "Build directory $work"
site=$("$py" -c 'import site;print(site.getsitepackages()[0])')
libs=$site/franky_control.libs
lib=("$libs"/libfranka-*.so.0.19.0)
[[ ${#lib[@]} -eq 1 && -f "${lib[0]}" ]] || {
    echo "Expected the franky-control 1.1.3 wheel linked to libfranka 0.19.0." >&2
    exit 1
}
fetch_source() {
    local name="$1" url="$2" revision="$3" submodule="$4"
    git init -q "$work/$name"
    git -C "$work/$name" remote add origin "$url"
    git -C "$work/$name" fetch --depth 1 origin "$revision"
    git -C "$work/$name" checkout -q --detach "$revision"
    git -C "$work/$name" submodule update --init --depth 1 "$submodule"
}
fetch_source franky https://github.com/Brunch-Life/franky.git 0d01ec73bc51f20c0487fd8365d0e35c8bb1dd8d ruckig
fetch_source libfranka https://github.com/frankarobotics/libfranka.git 4df37dd2b527f41ef34b76d6d4d3805864b09993 common
git -C "$work/franky" apply --unidiff-zero "$src/bind.patch"
cp "$src/continuous_cartesian_motion.hpp" "$work/franky/python/"
uv pip install --python "$py" --target "$work/deps" --no-deps pybind11==2.13.6
cat > "$work/FrankaConfig.cmake" <<CMAKE
set(Franka_VERSION "0.19.0")
add_library(Franka::Franka SHARED IMPORTED)
set_target_properties(Franka::Franka PROPERTIES IMPORTED_LOCATION "${lib[0]}" INTERFACE_INCLUDE_DIRECTORIES "$work/libfranka/include;$work/libfranka/common/include")
CMAKE
cmake -S "$work/franky" -B "$work/obj" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
    -DBUILD_SHARED_LIBS=OFF -DBUILD_CLOUD_CLIENT=OFF -DBUILD_EXAMPLES=OFF \
    -DBUILD_TESTS=OFF -DBUILD_PYTHON_STUBS=OFF -DBUILD_PYTHON_MODULE=ON \
    -DFranka_DIR="$work" -DPYTHON_EXECUTABLE="$py" \
    -Dpybind11_DIR="$work/deps/pybind11/share/cmake/pybind11" \
    -DCMAKE_INTERPROCEDURAL_OPTIMIZATION=OFF -DCMAKE_BUILD_RPATH="$libs" \
    -DCMAKE_MODULE_LINKER_FLAGS=-Wl,--disable-new-dtags \
    -DCMAKE_EXE_LINKER_FLAGS=-Wl,--disable-new-dtags
cmake --build "$work/obj" --target _franky-lib --parallel "${JOBS:-4}"
mkdir -p "$work/sdk/franky"
cp "$work/franky/franky/"*.py "$work/obj/"_franky*.so "$work/sdk/franky/"
PYTHONPATH="$work/sdk" "$py" -c 'from franky import ContinuousCartesianWaypointMotion, CartesianImpedanceTracker'
# Publish atomically. An already-running process keeps its original binaries.
ln -s "$work/sdk" "$work/new-sdk"
mv -Tf "$work/new-sdk" "$repo/build/waypoint-sdk"
echo "Restart the Franka RPC when both grippers and the motion area are clear."
