# 개발 문서

소스에서 실행하기, 제3자 자료, 실제 스택 연동, AppImage 빌드, 구성. 처음이라면 [README](../README.md)부터 보세요.

## 설치 (소스)

요구 사항: Ubuntu 22.04, NVIDIA RTX GPU + 드라이버 515 이상(RGL 이 CUDA/OptiX 를 드라이버에서 씀), Vulkan(Godot 화면), (선택) ROS 2 Humble.

```bash
git clone https://github.com/oosuiw/RoboKeeperSim.git && cd RoboKeeperSim
pip install -r requirements.txt      # numpy scipy PyYAML. ROS 를 쓰면 Humble 과 같은 Python 3.10 환경에 설치
```

### 직접 내려받을 제3자 자료 (저장소에 포함하지 않음)

| 넣을 위치 | 내용 | 받는 곳 |
|---|---|---|
| `third_party/rgl/libRobotecGPULidar.so` | RGL v0.21.0 **core** 빌드 (ROS 확장 없는 것) | [RobotecGPULidar 릴리스](https://github.com/RobotecAI/RobotecGPULidar/releases) → `RGL-core-linux-x64.zip` |
| `third_party/rgl_src/include/rgl/api/core.h` | RGL 헤더 (C++ 핫패스 빌드에만 필요) | 같은 릴리스의 소스 또는 저장소 `include/` |
| `third_party/godot/Godot_v4.7.2-stable_linux.x86_64` | Godot 4 (MIT) — 앱 화면 | [godotengine.org](https://godotengine.org/download/linux/) → Linux x86_64 (압축 해제) |

경로는 환경변수로 바꿀 수 있습니다: `RGL_LIB`, `RKSIM_GODOT`, `AIRY_CORE_LIB`.

### C++ 핫패스

```bash
cmake -S cpp -B build && cmake --build build     # → lib/libairy_core.so (rpath $ORIGIN/../third_party/rgl)
```

없으면 파이썬 백엔드로 자동 대체되지만(`AirySensor(backend='auto')`) 두 센서 실시간은 어렵습니다. 배포용으로 `-march=x86-64-v3` 로 빌드하며, 이 PC 전용이면 `cpp/CMakeLists.txt` 의 플래그를 `-march=native` 로 바꿔도 됩니다.

## 실행

```bash
python3 tools/app.py                                   # 시작 화면 (개발 / 시험 / 회귀)
python3 tools/app.py --mode dev --no-ros               # 바로 개발 모드, ROS 끔
python3 tools/app.py --mode test --scenario scenarios/R01_random_ideal.yaml
python3 tools/run_regress.py scenarios/                # 헤드리스 회귀 → results/regress/<시각>/report.md (FAIL 있으면 exit 1)
python3 tools/app.py --no-ros --selftest results/selftest   # UI 자체 시험 + 스크린샷
```

옵션: `--window 1500x900`, `--shot 경로 --shot-delay 초`(화면 저장 뒤 종료), `--view N`, `--max-fps`.

### 실제 스택 폐루프

실제 워크스페이스(비공개)가 같은 PC 에 빌드돼 있을 때:

```bash
source /opt/ros/humble/setup.bash && source /path/to/ws/install/setup.bash
python3 tools/app.py --mode dev                        # ROS 탭에서 실제 스택 시작, 또는
python3 tools/run_regress.py scenarios/ --ros --stack  # 회귀를 실제 스택 MLP 가 키퍼를 조종하는 상태로
```

`launch/sim_stack.launch.py` 가 실제 스택의 서브셋(TF, 교차 발행, 타이밍 모니터, 인지, 레코더, MLP)을 띄웁니다. 드라이버·PTP·모터·UI 노드는 제외합니다.
워크스페이스 위치는 `RKSIM_WS` 로 줍니다(기본: 상위 폴더의 `Robokeeper_ws`). 레코더는 GUI 노드 안에 있어 `QT_QPA_PLATFORM=offscreen` 으로 띄웁니다.

## AppImage 빌드

```bash
packaging/build_appimage.sh [버전]      # → build/appimage/RoboKeeperSim-<버전>-x86_64.AppImage
```

python-build-standalone 3.10 + numpy/scipy/PyYAML + PyTorch 2.5.1 CPU + RGL core + Godot 4.7.2 + `lib/libairy_core.so` + 코드·설정·모캡·시나리오·문서를 담고,
동봉 파이썬으로 연속 지령 모델 초기화와 추론, 헤드리스 회귀 1개를 점검합니다. 먼저 C++ 핫패스를 빌드해 두어야 하고, 같은 PC 에 BeaconSim 빌드가 있으면 내려받은 파일을 재사용합니다.
`packaging/AppRun` 은 ROS 2 Humble 이 있으면 `setup.sh` 를 읽고, 결과를 `~/RoboKeeperSim_results`(`RKSIM_RESULTS`)에 둡니다. 라이선스 표기는 `packaging/THIRD_PARTY.md`.

빌드 경로는 `RKSIM_BUILD_DIR`로 바꿀 수 있습니다. 기존 점군 정책에서 `python3 tools/warm_continuous.py`로 이동 시작 판정층을 보정합니다. 기본 입력은 `~/RoboKeeperSim_results/continuous/best.pt`이고 출력은 `~/RoboKeeperSim_results/continuous_v5/warm.pt`입니다. v4 또는 v5 입력은 기존 구역 예측 파라미터를 유지한 채 ROI 점군에서 현재 스캔과 1·2·4스캔 전의 차이를 학습합니다. v3 입력은 이전 보정 경로도 지원합니다. 학습용 시드로만 보정하고 고정 검증과 독립 평가 데이터는 제외합니다. 시뮬레이션 정답과 측정 시각으로 만든 움직임 표시는 학습과 채점에만 쓰입니다. 빌드 시 `RKSIM_WARM`으로 다른 보정 파일을 지정할 수 있습니다. AppImage에는 실행용 점군 모델, 헤드리스 학습과 평가가 포함됩니다. 실기 MLP와 학습 기록은 포함하지 않습니다. `packaging/continuous.sh`는 AppImage와 함께 설치하며 파일명은 `RKSIM_APPIMAGE`로 지정할 수 있습니다.


## 구성

```
cpp/airy_core.cpp          C++ 핫패스: RGL 레이캐스트 + 서브레이 strongest 선택 + 조직화 프레임
rk_sim/airy.py             AiryPattern(셀별 방향표), AirySensor(backend auto|cpp|python), AiryFrame
rk_sim/scene.py            실내·골대·몸통·공·키커 메시 (개체 ID: FLOOR 1 CEILING 2 WALL 3 GOAL 4 BODY 5 BALL 6 PROP 7 KICKER 8)
rk_sim/ball.py             공 물리 (RK4, 항력, 마그누스, 너클, 바운드/굴림), solve_shot(표적 → 초속)
rk_sim/keeper.py           MD1K 응답 모델 + 키퍼 각도 사이클 (목표각·몸통 회전 최대 ±82°, 복귀)
rk_sim/shots.py            슛 수준·회전 프로파일
rk_sim/mocap.py            CMU 모캡 키커 (assets/mocap/cmu)
rk_sim/engine.py           센서 2대 + 씬 + 공 + 키퍼를 시간 순으로 진행
rk_sim/ros_bridge.py       PointCloud2(900×96, step 27) 발행, 실시간 페이싱, DIFOP, 정답 토픽, 목표각 구독
rk_sim/server.py           앱 백엔드 (Godot 클라이언트와 소켓, 세션·시험·회귀)
rk_sim/runner.py, evaluate.py   슛 실행과 채점
godot/                     Godot 4 앱 화면 (client.gd, sidebar.gd, form.gd, fx.gd, selftest.gd)
tools/                     app.py, run_regress.py, run_batch.py, 평가·bag 분석 도구
rl/                        학습 데이터 생성, 오라클, 인지 모델 (실험 중)
scenarios/                 회귀 시나리오 YAML
config/                    Airy 방향표(npz)·타이밍(json)
packaging/                 AppImage 빌드, AppRun, 아이콘, 제3자 고지
```

## 실제 값을 기다리는 임시 값

- 세기(intensity) 모델: 미보정. 거리·기하는 bag 과 맞췄으나 세기는 임시 곡선.
- 키퍼 모터 매개변수: 무부하 실측 근사. 부하 장착 실측(수신 → ±2° 중앙값 318 ms)보다 약간 빠름.
- 기본 바닥은 z=0 m이다. 골대 깊이는 1.8 m로 가정한다. 저장된 회전과 두 센서의 명목 광학 발사 높이 0.05 m를 사용한다. 공은 바닥에서 출발하며 받침대는 제거했다. 모캡 발 접촉 높이는 클립에 따라 다르다.


## Airy 빔 기하 및 장착 TF

`config/sim_dual_lidar_calibration.yaml`을 심 렌더러와 심 스택의 TF/interleaver가 함께 사용한다.
실기 활성 보정 파일은 수정하지 않는다. 명목 발사 높이 0.05 m에서 SDK 로컬 광학 오프셋을 제외한 TF 높이는 약 0.00468 m다.
원시 발사 기록과 DIFOP로 만든 `config/airy_pattern.npz`, `config/airy_calibration.json`은 저장소에 포함되어 런타임에 DB/실기 워크스페이스가 필요 없다.
SDK normal-mode 채널 발사 간격은 센서 모델에, 헤더 지터/발행 지연/결손은 기존 TimingModel에 둔다.

```bash
python3 tools/build_airy_pattern.py /path/to/20261112_firing_banks_v3
cmake -S cpp -B build && cmake --build build
python3 -m pytest tests -q
RKSIM_GPU_TESTS=1 python3 -m pytest tests/test_airy_gpu.py -q
```

`build_airy_pattern.py`는 재생성할 때만 원시 firing bank가 필요하다. `extract_airy_pattern.py`의 관측 XYZ 방향표는 진단용이며 운영 패턴을 생성하지 않는다.
새 광학 원점 인자를 추가한 C++ 라이브러리는 재빌드가 필요하며, 구버전을 잘못 호출하지 않도록 별도 ABI 심볼을 검사한다.
[실제 C++ SDK·GPU 검증과 미검증 범위](airy_beam_validation_20261203.md).
