<p align="center">
  <img src="docs/images/hero.jpg" alt="키커 중계 시점: 모션캡처 키커가 찬 공이 골문으로 날아가고, 키퍼 막대가 정답 구역으로 돌아가는 화면. 천장·벽에 두 Airy 라이다의 점군" width="100%">
</p>

<h1 align="center">RoboKeeperSim</h1>

<p align="center">
  듀얼 RoboSense Airy 라이다 로봇 골키퍼를 위한 점군 수준 시뮬레이터
</p>

<p align="center">
  <a href="https://github.com/oosuiw/RoboKeeperSim/releases/latest"><img src="https://img.shields.io/github/v/release/oosuiw/RoboKeeperSim?label=release&color=2ea44f" alt="release"></a>
  <img src="https://img.shields.io/badge/status-beta-f0ad4e" alt="status: beta">
  <img src="https://img.shields.io/badge/platform-Linux%20x86__64-555" alt="platform">
  <img src="https://img.shields.io/badge/ROS%202-Humble-22314E" alt="ROS 2 Humble">
  <img src="https://img.shields.io/badge/Godot-4.7-478CBF" alt="Godot 4.7">
  <img src="https://img.shields.io/badge/lidar-RGL%20(CUDA)-76B900" alt="RGL">
  <img src="https://img.shields.io/badge/license-all%20rights%20reserved-lightgrey" alt="license">
</p>

---

로봇 골키퍼는 골문 앞 피벗에 선 막대가 모터로 좌우로 돌아 공을 막는 장치입니다. 골문 양옆의 RoboSense Airy 라이다 2대가 공을 보고,
인지·추적·구역 추론 스택이 목표각을 내면 모터가 그 각으로 돕니다. 공이 8.5 m 에서 15~31 m/s 로 날아오면 비행시간이 0.3~0.6 s 뿐이라,
실제로는 슛 몇 백 번을 모으는 데도 며칠이 걸리고 조건을 통제하기 어렵습니다.

RoboKeeperSim 은 그 라이다 2대가 보는 것을 **실제 드라이버와 같은 형식의 ROS 2 토픽**(`/lidar1/points`, `/lidar2/points`, 조직화 96×900 PointCloud2)으로 내보내서,
실제 스택을 **한 줄도 바꾸지 않고** 그 위에 돌립니다. 슛 수준·회전, 모션캡처 키커, 실제 모터 응답, bag 에서 잰 발행 타이밍이 들어 있고,
시드 하나로 같은 슛을 다시 만들 수 있습니다. 목적은 두 가지입니다. 실제 스택의 폐루프 회귀 시험, 그리고 라이다 점군 → 키퍼 목표각 학습 모델의 데이터 생성과 강화학습 환경입니다.

<p align="center">
  <img src="docs/images/goal.jpg" alt="골문 뒤 시점: 12 구역 선, 정답 구역(초록)과 명령 구역(보라), 키퍼 막대, 통과 예정점" width="100%">
</p>

## 화면

<table>
  <tr>
    <td width="50%"><img src="docs/images/runup.jpg" alt="키커 도움닫기"><br><sub>키커 도움닫기. CMU 모션캡처 킥 클립, 몸 방향 속임각, 키 1.66~1.90 m 무작위</sub></td>
    <td width="50%"><img src="docs/images/labels.jpg" alt="정답 라벨 점 색"><br><sub>점군을 정답 라벨(바닥·천장·벽·골대·키퍼·공·키커)로 칠한 화면</sub></td>
  </tr>
  <tr>
    <td><img src="docs/images/start.jpg" alt="시작 화면"><br><sub>시작 화면. 개발 / 시험 / 회귀 모드와 조건 프리셋</sub></td>
    <td><img src="docs/images/palette.jpg" alt="명령 팔레트"><br><sub>명령 팔레트(Ctrl+K)와 설정 검색(Ctrl+F)</sub></td>
  </tr>
</table>

## 바로 실행

[릴리스](https://github.com/oosuiw/RoboKeeperSim/releases/latest)에서 AppImage 를 받습니다. Ubuntu 22.04, NVIDIA RTX GPU(드라이버 515 이상), Vulkan 이 필요합니다.

```bash
chmod +x RoboKeeperSim-*-x86_64.AppImage
./RoboKeeperSim-*-x86_64.AppImage                                      # 앱 (시작 화면: 개발 / 시험 / 회귀)
./RoboKeeperSim-*-x86_64.AppImage --mode dev --no-ros                  # 바로 개발 모드, ROS 끔
./RoboKeeperSim-*-x86_64.AppImage regress [YAML|폴더] [--ros --stack]  # 회귀 일괄 (기본: 동봉 scenarios/)
./RoboKeeperSim-*-x86_64.AppImage --no-ros --selftest ~/rk_selftest    # UI 자체 시험 + 스크린샷
```

ROS 2 Humble 이 깔려 있으면 토픽을 바로 내보내고 `/robokeeper/infer/target_angle_deg` 를 받습니다. 끄려면 `RKSIM_NO_ROS=1`.
결과는 `~/RoboKeeperSim_results/`(`RKSIM_RESULTS`), 설정은 `~/.config/robokeepersim/` 에 남습니다.
실제 스택 폐루프(`--stack`)는 같은 PC 에 빌드된 실제 워크스페이스가 있을 때 `RKSIM_WS=/path/to/ws` 로 위치를 줍니다.

## 센서

라이다는 [RGL](https://github.com/RobotecAI/RobotecGPULidar)로 GPU 광선 추적을 합니다. 빔은 저장된 원시 발사 방위각·장치별 DIFOP 각도표·SDK 광학 원점으로 만들고, 발행 타이밍과 결손 패턴은 bag 측정값을 사용합니다.
장착 TF는 `config/sim_dual_lidar_calibration.yaml`이며 두 센서 Z는 사용자 지정 0.05m입니다. [검증 범위와 결과](docs/airy_beam_validation_20261203.md)를 참고하세요. 느린 부분(레이캐스트 → 서브레이 strongest 선택 → 조직화 프레임)은 C++ 로 옮겨 두 센서를 실시간보다 빠르게 돌립니다.

| 항목 | 내용 |
|---|---|
| **RoboSense Airy × 2** | 96 채널, 장치별 보정 고도각(약 −0.24~88.68°), 방위 900 블록(0.4°), 10 Hz. 두 센서가 50 ms 교대로 발행 |
| 토픽 형식 | rslidar_sdk 와 같은 조직화 `PointCloud2`(900×96, point_step 27 B, x y z intensity ring timestamp) + DIFOP 패킷 1 Hz + `/tf_static` |
| 타이밍 | bag 측정값: 발행 지연, 주기 지터, 앞 블록 결손(10 % 프레임), 뒤 블록 탈락 확률(`config/airy_timing.json`) |
| 잡음·열화 | 거리 잡음, 입사각 컷, 세기 모델(임시), 서브레이 발산 0.20° × 7 |
| 공 물리 | 중력, 공기 저항, 마그누스(감아차기·톱스핀·백스핀), 너클 흔들림, 바닥 반발·굴림, 몸통 충돌 반발. RK4 1 ms |
| 키퍼 모터 | 실제 MD1K 응답 근사(데드타임 16 ms, 620°/s, 9000°/s², PD)와 실제 각도 사이클(±75° 클램프, 80° 초과 FAULT, 2 s 뒤 복귀) |

## 슛과 키커

| 대상 | 조절 항목 |
|---|---|
| 슛 수준 | 초등(15±2.5 m/s) · 고등(23±3) · 아마추어(24±3) · 프로(28±3) · 직접 지정, 표적 y ±1.25 m · 높이 0.25~1.8 m |
| 회전 | 무회전 · 직선 · 감아차기 · 톱스핀 · 백스핀, 너클 흔들림, 무작위 풀 |
| 키커 | CMU 모션캡처 킥 클립 6종, 좌우 반전, 키 1.66~1.90 m, 몸 방향 속임각 N(0, 6°), 도움닫기 시간, 캡슐 뼈대 점군(라벨 8) |
| 배치 절차 | 실제 로봇과 같은 P1(8.5 m) 정지 3프레임 뒤 출발. 수동(배치 P → 킥 K) 또는 자동 연속(A) |
| 키퍼 조종 | 실제 스택 MLP(ROS), 이상 응답(정답 구역 + 지연), 키보드 ±15° 수동 개입 |

지연별 차단 한계(8.5 m 직선 슛): 첫 명령 0.19 s 면 구석 83 km/h 까지, 0.10 s 면 108 km/h 까지 막습니다. 센서 발행 지연 때문에 어떤 모델도 첫 명령 0.07 s 아래로는 못 내려갑니다 ([근거](docs/shot_profiles.md)).

## 개발, 시험, 회귀

| 모드 | 용도 |
|---|---|
| **개발** | 센서·실제 스택·키퍼 응답을 자유롭게 보며 디버깅. 조건을 바꾸면 바로 재시작. 시점 5종(슈터·옆·골 뒤·위·키커 중계), 배속 0.25~4× |
| **시험** | 조건 1세트로 슛 N회를 쏘고 차단율·구역 일치·명령 지연·점 수를 채점해 PASS/FAIL 리포트. 조건은 잠기고 결과 폴더에 재현용 YAML 이 남음 |
| **회귀** | `scenarios/` 의 YAML 을 차례로 실행. 화면 없이 실시간보다 빠르게, 실패가 하나라도 있으면 종료 코드 1 (CI 용) |

기본 시나리오는 7종입니다: 무작위 슛 이상 응답, 느린 슛, 구석 슛 FAULT 확인, 수준별 속도, 중앙 슛, 배치 절차, 정지 공 점수.
지표는 차단율, 구역 일치율, 최대 구역 오차, 첫 명령 지연, 명령 발생률, 비행 중 공 점 수, FAULT 횟수입니다. 센서 고장(발행 중단) 구간도 넣을 수 있습니다.

<p align="center">
  <img src="docs/images/help.jpg" alt="조작 도움말" width="70%">
</p>

## 정답 데이터와 학습

센서와 같은 순간의 정답을 함께 냅니다. 점마다 개체 라벨(바닥 1, 천장 2, 벽 3, 골대 4, 키퍼 몸통 5, 공 6, 소품 7, 키커 8), 공 실제 위치·속도,
통과점(y, z)·통과 시각·정답 구역, 키퍼각, 단계(hold / runup / flight), 슛 조건(수준·속도·회전·키커 클립·속임각)이 슛별 CSV 와 이벤트에 남습니다.

- `rl/gen_shots.py` 슛 점군 시퀀스 대량 생성(키퍼는 정답과 무관하게 움직여 라벨 누출을 막음), `rl/oracle.py` 탄도 피팅 오라클(차단율 상한),
  `rl/perc.py` 레인지 이미지 공 검출 모델, `rl/track.py` 통과점 예측, `rl/decide.py` 결정층(PPO). 진행 중인 실험 코드입니다.
- `rl/live_infer.py` 학습한 가중치로 심을 닫힌 고리로 돌리며 추론 과정을 실시간으로 보여 줍니다(ROS 없음). 가중치 4개
  (`perc_best.pt`, `track.pt`, `ppo.pt`, `bg.npz`)를 `results/rl/models/` 에 두고 `python3 rl/live_infer.py` (q 끝, space 멈춤).
  인지 가중치와 배경은 현재 SDK 빔 설정 식별자가 일치해야 하며, 이전 빔으로 학습한 가중치는 새 심에 바로 적용하지 않습니다.
  `--source ros` 를 주면 같은 추론이 토픽(`/lidar1/points`, `/lidar2/points` → `/robokeeper/infer/target_angle_deg`)으로 붙어
  AppImage(ROS 모드)나 실제 장비를 조종합니다. 실제 장비는 `--profile real` (먼저 `--no-publish` 로 관찰만 권장).
- 모델 설계와 검토: [모델 제안 v2](docs/e2e_model_proposal.md)(하이브리드·결정층), [Self-play RL 계획](docs/selfplay_rl_plan.md).

## 주요 토픽

| 토픽 | 내용 |
|---|---|
| `/lidar1/points`, `/lidar2/points` | Airy 조직화 점군 (실제 드라이버 형식) |
| `/lidar1/rslidar_packets_difop`, `/lidar2/...` | DIFOP 패킷 1 Hz |
| `/tf_static` | 센서 장착 TF |
| `/ground_truth/ball`, `/ground_truth/keeper_angle` | 공 위치, 키퍼각 정답 |
| `/sim/events` | 배치·킥·통과·차단 이벤트 |
| `/robokeeper/infer/target_angle_deg` (받음) | 실제 스택 목표각 → 키퍼 모터 모델 |

## 소스에서 실행

```bash
git clone https://github.com/oosuiw/RoboKeeperSim.git && cd RoboKeeperSim
pip install -r requirements.txt                # numpy scipy PyYAML (ROS 를 쓰면 Humble 의 Python 3.10)
cmake -S cpp -B build && cmake --build build   # C++ 핫패스 → lib/libairy_core.so
python3 tools/app.py                           # 앱
python3 tools/run_regress.py scenarios/        # 헤드리스 회귀 → results/regress/<시각>/report.md
```

RGL 과 Godot 은 저장소에 없어서 따로 받아 `third_party/` 에 넣습니다. 받는 곳, 실제 스택 폐루프, AppImage 빌드, 세부 동작은 [개발 문서](docs/DEVELOPMENT.md)를 보세요.

## 문서

| 문서 | 내용 |
|---|---|
| [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) | 설치, 제3자 자료, 실제 스택 연동, AppImage 빌드, 구성 |
| [docs/sensing_timing.md](docs/sensing_timing.md) | 중첩 관측의 시간 일관성, 배속, 실측 타이밍 프로파일 |
| [docs/sensing_fix_validation.md](docs/sensing_fix_validation.md) | 센싱 1~4번 수정 결과와 CPU/GPU 검증 방법 |
| [docs/sim_status_20261202.md](docs/sim_status_20261202.md) | 구성과 검증 현황, 실제 bag 대비 측정 |
| [docs/app_ui.md](docs/app_ui.md) | 앱 UI, 키퍼 각도 사이클, 성능 메모 |
| [docs/shot_profiles.md](docs/shot_profiles.md) | 슛 수준·회전 프로파일, 지연별 차단 한계 |
| [docs/kicker_mocap.md](docs/kicker_mocap.md) | 키커 모션캡처 |
| [docs/e2e_model_proposal.md](docs/e2e_model_proposal.md) | 모델 제안 v2 와 검토 결과 |
| [docs/selfplay_rl_plan.md](docs/selfplay_rl_plan.md) | Self-play RL 계획 |

## 라이선스

Copyright (c) 2026 RoboKeeperSim authors. All rights reserved. 코드는 참고용으로 공개하며, 사용·수정·배포하려면 저작권자의 서면 허락이 필요합니다.
함께 쓰는 제3자 구성요소(RGL, Godot, Pretendard, Font Awesome, Python 패키지)와 CMU 모션캡처 데이터는 각자의 라이선스를 따릅니다 ([THIRD_PARTY.md](packaging/THIRD_PARTY.md)).
실제 ROS 2 스택과 bag 은 포함하지 않습니다.
