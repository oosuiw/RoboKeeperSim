# 동봉된 제3자 구성요소

| 구성요소 | 라이선스 |
|---|---|
| Robotec GPU Lidar (RGL) v0.21.0 core — `third_party/rgl/libRobotecGPULidar.so` | Apache-2.0 (`RobotecGPULidar-Apache-2.0.txt`) |
| Godot Engine 4.7 — `third_party/godot/` | MIT (`Godot-MIT.txt`) |
| Pretendard 폰트 | SIL OFL 1.1 (`OFL-Pretendard.txt`) |
| Font Awesome 6 Free Solid 폰트 | SIL OFL 1.1 (https://fontawesome.com/license/free) |
| CPython 3.10 (python-build-standalone) | PSF License 등 (`usr/python` 안 라이선스 파일) |
| numpy, scipy, PyYAML | 각 패키지 라이선스 (`usr/python/lib/python3.10/site-packages/*/LICENSE*`) |
| PyTorch 2.5.1 CPU 및 의존 패키지 | PyTorch BSD 및 각 패키지 라이선스 (`usr/python/lib/python3.10/site-packages/*.dist-info/`) |
| CMU Graphics Lab Motion Capture Database — `assets/mocap/cmu/` (피험자 10·11 킥 클립) | 연구·상업 사용 자유. "The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217." |

포함하지 않은 것: 실기 ROS2 스택(Robokeeper_ws)과 bag. ROS 폐루프 시험은 실행 PC 에 ROS2 Humble + Robokeeper_ws 가 있을 때만 동작한다
(AppRun 이 /opt/ros/humble/setup.sh 를 읽고, 스택은 ../Robokeeper_ws 대신 `RKSIM_WS` 환경변수로 지정).
