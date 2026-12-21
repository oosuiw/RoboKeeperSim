#!/usr/bin/env bash
# RoboKeeperSim AppImage 빌드 (BeaconSim packaging/build_appimage.sh 와 같은 방식).  사용: packaging/build_appimage.sh [버전]
#  - 파이썬 3.10 독립 런타임(python-build-standalone) + numpy/scipy/PyYAML/PyTorch CPU + 코드·리소스 + RGL core + Godot 4 + C++ 핫패스(lib/)
#  - 실행 PC 에 ROS2 Humble 이 있으면 AppRun 이 setup.sh 를 읽어 rclpy 사용 (없으면 --no-ros 와 같게 동작)
#  - NVIDIA GPU + Vulkan 필요 (RGL 은 CUDA/OptiX 를 드라이버에서 씀)
set -euo pipefail
export PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME
cd "$(dirname "$(readlink -f "$0")")/.."
VER="${1:-$(python3 -c 'import sys; sys.path.insert(0,"."); from rk_sim.server import __version__ as v; print(v)')}"
PY_URL="https://github.com/astral-sh/python-build-standalone/releases/download/20261009/cpython-3.10.22%2B20261009-x86_64-unknown-linux-gnu-install_only.tar.gz"
RGL_URL="https://github.com/RobotecAI/RobotecGPULidar/releases/download/v0.21.0/RGL-core-linux-x64.zip"
TOOL_URL="https://github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-x86_64.AppImage"
GV=4.7.2
# Keep the AppDir and downloaded dependencies separate from published files.
build_results="${RKSIM_RESULTS:-$HOME/RoboKeeperSim_results}/experiments/빌드/local/appimage"
B="$(realpath -m "${RKSIM_BUILD_DIR:-$build_results}")"
mkdir -p "$B"
stage="$(realpath -m "${RKSIM_BUILD_DIR:-.local/appimage}")"
APPDIR=$stage/RoboKeeperSim.AppDir
DL=$stage/downloads
BDL=../../BeaconSim/build/appimage/downloads          # 같은 PC 에 BeaconSim 빌드가 있으면 내려받은 파일 재사용
rm -rf "$APPDIR"; mkdir -p "$APPDIR/usr" "$DL"

fetch() { [ -f "$2" ] && return; [ -f "$BDL/$(basename "$2")" ] && { cp "$BDL/$(basename "$2")" "$2"; return; }; curl -fL --retry 3 -o "$2" "$1"; }
fetch "$PY_URL" "$DL/python.tar.gz"
fetch "$TOOL_URL" "$DL/appimagetool"; chmod +x "$DL/appimagetool"

echo "== 파이썬 런타임"
tar -xzf "$DL/python.tar.gz" -C "$APPDIR/usr"          # → usr/python
PY="$APPDIR/usr/python/bin/python3"
# Use the same tested runtime versions as setup.sh, excluding the test runner.
grep -v '^pytest==' requirements-training.txt > "$stage/runtime-requirements.txt"
sed -i "s|^-r requirements.txt|-r $PWD/requirements.txt|" "$stage/runtime-requirements.txt"
"$PY" -m pip install --disable-pip-version-check -q -r "$stage/runtime-requirements.txt"
"$PY" -m pip check
"$PY" -c "import numpy, scipy, yaml; print('패키지 확인 OK', numpy.__version__, scipy.__version__)"
find "$APPDIR/usr/python" -name '__pycache__' -type d -prune -exec rm -rf {} +
rm -rf "$APPDIR/usr/python/lib/python3.10/idlelib" "$APPDIR/usr/python/lib/python3.10/tkinter" "$APPDIR/usr/python/lib/python3.10/ensurepip"

echo "== 앱 리소스"
R="$APPDIR/usr/share/robokeepersim"
mkdir -p "$R/third_party/rgl" "$R/third_party/godot" "$R/LICENSES" "$R/lib"
cp -r rk_sim config assets scenarios tools godot launch docs README.md "$R/"
# Offline experiments are not part of the runtime.
rm -rf "$R/tools/sim2real"
mkdir -p "$R/rl"
cp rl/{__init__,common,direction,ball_direction,early_direction,motion,p2,p2_input,scan_data}.py "$R/rl/"
cp rl/{ball_presence,roi_semantic,observed_zone,live_p3,joint_onset,zone_*}.py "$R/rl/"
mkdir -p "$R/models/p3"
cp models/p3/{gate.pt,observer.pt,policy.pt,manifest.json} "$R/models/p3/"
# PPO has its own continuous warm start.
rm -f "$R/tools/"{pretrain_p2,warm_continuous}.py
model_dir="${RKSIM_RESULTS:-$HOME/RoboKeeperSim_results}/continuous_v7"
warm="$model_dir/ball_direction.pt"
[[ -f "$warm" ]] || warm="$model_dir/warm.pt"
cp "${RKSIM_WARM:-$warm}" "$R/config/continuous_warm.pt"
chmod -R a+rX "$APPDIR/usr/python" "$R/config/continuous_warm.pt"
rm -rf "$R/godot/.godot"; find "$R" -name '__pycache__' -prune -exec rm -rf {} +
if [[ cpp/airy_core.cpp -nt lib/libairy_core.so ]]; then
    echo "C++ 코어를 먼저 빌드하세요. cmake -S cpp -B build && cmake --build build" >&2
    exit 1
fi
cp lib/libairy_core.so "$R/lib/"
readelf -d "$R/lib/libairy_core.so" | grep -q 'ORIGIN' || { echo "lib/libairy_core.so 의 rpath 가 \$ORIGIN 이 아님: cmake -S cpp -B build && cmake --build build 로 다시 빌드"; exit 1; }

echo "== Godot 4 (MIT)"
GB=$(find third_party/godot -name 'Godot_v4*_linux.x86_64' -print 2>/dev/null | sort | tail -1 || true)
if [ -z "$GB" ]; then
  fetch "https://github.com/godotengine/godot/releases/download/${GV}-stable/Godot_v${GV}-stable_linux.x86_64.zip" "$DL/godot.zip"
  unzip -q -o "$DL/godot.zip" -d "$DL/godot"; GB="$DL/godot/Godot_v${GV}-stable_linux.x86_64"
fi
cp "$GB" "$R/third_party/godot/"
fetch https://raw.githubusercontent.com/godotengine/godot/master/LICENSE.txt "$DL/GODOT-LICENSE"; cp "$DL/GODOT-LICENSE" "$R/LICENSES/Godot-MIT.txt"

echo "== RGL core (Apache-2.0)"
if [ -f third_party/rgl/libRobotecGPULidar.so ]; then cp third_party/rgl/libRobotecGPULidar.so "$R/third_party/rgl/"
else fetch "$RGL_URL" "$DL/rgl.zip"; unzip -q -o "$DL/rgl.zip" -d "$DL/rgl"; cp "$(find "$DL/rgl" -name libRobotecGPULidar.so | head -1)" "$R/third_party/rgl/"; fi
fetch https://raw.githubusercontent.com/RobotecAI/RobotecGPULidar/v0.21.0/LICENSE "$DL/RGL-LICENSE"; cp "$DL/RGL-LICENSE" "$R/LICENSES/RobotecGPULidar-Apache-2.0.txt"
cp godot/fonts/OFL-Pretendard.txt "$R/LICENSES/"
cp packaging/THIRD_PARTY.md "$R/LICENSES/"
[ -f LICENSE ] && cp LICENSE "$R/LICENSE"

echo "== AppRun / desktop / 아이콘"
cp packaging/AppRun "$APPDIR/AppRun"; chmod +x "$APPDIR/AppRun"
cp packaging/robokeepersim.desktop "$APPDIR/"
"$PY" packaging/make_icon.py "$APPDIR/robokeepersim.png"
mkdir -p "$APPDIR/usr/share/icons/hicolor/256x256/apps"; cp "$APPDIR/robokeepersim.png" "$APPDIR/usr/share/icons/hicolor/256x256/apps/"

echo "== 동봉 파이썬으로 연속 지령 점검"
( cd "$R" && "$PY" -I -B - <<'PYTHON'
import sys, tempfile
sys.path.insert(0, ".")
import torch
from rl.p2 import Trainer
from rl.p2_input import CHANNELS
from pathlib import Path
from tools.train_live_p3 import LivePolicy, fingerprints, setup
bundle = Path("models/p3")
policy = LivePolicy(bundle/'observer.pt', bundle/'gate.pt', bundle/'policy.pt')
policy.actor = setup(bundle, fingerprints(bundle))
assert policy.actor.first_count > 0
with tempfile.TemporaryDirectory() as out:
    trainer = Trainer(out)
    logits, _, _, _ = trainer.net.step(torch.zeros(1, CHANNELS))
    assert logits.shape == (13,) and torch.isfinite(logits).all()
    assert not any('robokeeper_infer_mlp' in key for key in sys.modules)
    trainer.close()
PYTHON
)

echo "== 동봉 파이썬으로 자체 점검 (헤드리스 회귀 1개)"
( cd "$R" && RKSIM_RESULTS=/tmp/rksim_build_check PYTHONPATH="$R" "$PY" -I -B tools/run_regress.py scenarios/R02_low_slow.yaml --out /tmp/rksim_build_check/reg >/tmp/rksim_build_check.log 2>&1 ) && echo "   회귀 OK" || { echo "   회귀 실패 → /tmp/rksim_build_check.log"; tail -5 /tmp/rksim_build_check.log; exit 1; }

echo "== AppImage"
OUT="$B/RoboKeeperSim-${VER}-x86_64.AppImage"
runtime=()
if [ -f "$DL/runtime-x86_64" ]; then runtime=(--runtime-file "$DL/runtime-x86_64"); fi
ARCH=x86_64 "$DL/appimagetool" --appimage-extract-and-run --no-appstream "${runtime[@]}" "$APPDIR" "$OUT" >/dev/null
# Ship a companion launcher pointing at the exact image just built.
sed "s|RoboKeeperSim-[0-9.]*-x86_64.AppImage|$(basename "$OUT")|" packaging/continuous.sh > "$B/RoboKeeperSim_Train.sh"
chmod +x "$B/RoboKeeperSim_Train.sh"
(cd "$B" && sha256sum "$(basename "$OUT")" RoboKeeperSim_Train.sh > SHA256SUMS)
ls -la "$OUT" "$B/RoboKeeperSim_Train.sh" "$B/SHA256SUMS"
