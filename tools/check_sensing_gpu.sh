#!/usr/bin/env bash
# Run on the GPU-visible host. No ROS nodes, physical sensors or motor commands.
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
out_dir="${RKSIM_GPU_RESULTS:-}"
python_bin="${RKSIM_PYTHON:-python3}"
appimage_path="${1:-${RKSIM_APPIMAGE:-$HOME/RoboKeeperSim-0.5.0-x86_64.AppImage}}"

nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
"$python_bin" - <<'PY'
import ctypes
lib = ctypes.CDLL('libcuda.so.1')
lib.cuInit.argtypes = [ctypes.c_uint]
lib.cuInit.restype = ctypes.c_int
status = lib.cuInit(0)
if status:
    raise SystemExit(f'CUDA initialization failed: {status}. Run in the GPU-visible host terminal.')
import numpy, scipy, yaml
print('CUDA and Python dependencies available', flush=True)
PY

if [[ -z "$out_dir" ]]; then
    out_dir="$(PYTHONPATH="$repo_root" "$python_bin" -B -c "from rk_sim.result_paths import new_run; print(new_run('sim2real', 'sensing_gpu'))")"
fi
mkdir -p "$out_dir"
if [[ -z "${RGL_LIB:-}" && -f "$repo_root/third_party/rgl/libRobotecGPULidar.so" ]]; then
    export RGL_LIB="$repo_root/third_party/rgl/libRobotecGPULidar.so"
fi
if [[ -z "${AIRY_CORE_LIB:-}" && -f "$repo_root/lib/libairy_core.so" ]]; then
    export AIRY_CORE_LIB="$repo_root/lib/libairy_core.so"
fi
if [[ -z "${RGL_LIB:-}" || -z "${AIRY_CORE_LIB:-}" ]]; then
    if [[ ! -f "$appimage_path" ]]; then
        echo 'Provide RGL_LIB/AIRY_CORE_LIB, or pass the local AppImage path as the first argument.' >&2
        exit 2
    fi
    cache_dir="$out_dir/appimage_libs"
    if [[ ! -f "$cache_dir/usr/share/robokeepersim/lib/libairy_core.so" ]]; then
        image_offset="$("$appimage_path" --appimage-offset)"
        unsquashfs -no-progress -processors 2 -offset "$image_offset" -dest "$cache_dir" "$appimage_path" \
            usr/share/robokeepersim/third_party/rgl usr/share/robokeepersim/lib
    fi
    export RGL_LIB="${RGL_LIB:-$cache_dir/usr/share/robokeepersim/third_party/rgl/libRobotecGPULidar.so}"
    export AIRY_CORE_LIB="${AIRY_CORE_LIB:-$cache_dir/usr/share/robokeepersim/lib/libairy_core.so}"
fi
[[ -f "$RGL_LIB" && -f "$AIRY_CORE_LIB" ]] || { echo 'GPU library file missing' >&2; exit 2; }
export RKSIM_RESULTS="$out_dir"
export PYTHONDONTWRITEBYTECODE=1
export RKSIM_NO_ROS=1

for profile in historical_20261110 recent_20261201; do
    echo "Testing sensing timing: $profile"
    "$python_bin" "$repo_root/tools/run_regress.py" "$repo_root/scenarios/R02_low_slow.yaml" \
        --timing-profile "$profile" --out "$out_dir/$profile"
done
echo "Both GPU regressions passed. Reports: $out_dir"
