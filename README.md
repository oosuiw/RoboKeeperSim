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

소스에서 P3 QR-SAC을 학습하려면 저장소 루트에서 `./setup.sh`로 독립 Python 환경을 만듭니다. 초기 가중치는 `models/p3/`에 포함돼 있습니다. [GPU 라이다 준비 및 학습 실행 방법](docs/ZONE_RL.md#시뮬레이터에서-매번-새-슛으로-p3-qr-sac-학습하기)을 확인하세요.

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

일반 PPO 학습은 `continuous_v7/`에서 이어집니다. 이전 모델은 `archive/`, 새 학습 후보·시험·회귀 기록은 `experiments/`, 실측 라이다 분석은 `sim2real/`에 둡니다. 소스 도구에서 출력 경로를 생략하면 새 실험마다 시간과 고유 번호가 붙습니다. 직접 지정한 출력 경로는 그대로 사용합니다.

여러 단계를 같은 폴더에 모으려면 저장소에서 `out=$(python3 -m rk_sim.result_paths paired)`를 실행하고 각 도구의 출력 경로로 `"$out/파일명"`을 지정합니다. 실측 비교에는 `--sim2real`을 추가합니다.
실제 스택 폐루프(`--stack`)는 같은 PC 에 빌드된 실제 워크스페이스가 있을 때 `RKSIM_WS=/path/to/ws` 로 위치를 줍니다.

## 센서

센서 탭에서 [실측 공 점군 (실험)](docs/empirical_ball.md)을 켜면 공의 채널별 반환과 거리를 실측 기록에 맞춰 보정합니다. 일반 실행의 기본값은 광선 추적입니다. 학습 데이터 생성기와 내장 추론은 실측 보정이 기본이며 `--no-empirical-ball`로 끌 수 있습니다.

라이다는 [RGL](https://github.com/RobotecAI/RobotecGPULidar)로 GPU 광선 추적을 합니다. 빔은 저장된 원시 발사 방위각·장치별 DIFOP 각도표·SDK 광학 원점으로 만들고, 발행 타이밍과 결손 패턴은 bag 측정값을 사용합니다.
장착 TF는 `config/sim_dual_lidar_calibration.yaml`이며 두 센서의 명목 빔 발사 원점이 바닥 위 5cm가 되도록 SDK 광학 오프셋을 뺀 TF 높이를 사용합니다. 기본 바닥은 Z=0m이고, 바닥 위 공 중심은 Z≈0.1098m입니다. 라이다2의 기존 회전은 유지하므로 회전 광학 원점은 명목 높이 주위에서 약 ±0.095mm 변합니다. 바닥 값을 별도로 바꾸면 센서와의 상대 높이도 달라집니다. [검증 범위와 결과](docs/airy_beam_validation_20261203.md)를 참고하세요. 느린 부분(레이캐스트 → 서브레이 strongest 선택 → 조직화 프레임)은 C++ 로 옮겨 두 센서를 실시간보다 빠르게 돌립니다.

| 항목 | 내용 |
|---|---|
| **RoboSense Airy × 2** | 96 채널, 장치별 보정 고도각(약 −0.24~88.68°), 방위 900 블록(0.4°), 10 Hz. 두 센서가 50 ms 교대로 발행 |
| 토픽 형식 | rslidar_sdk 와 같은 조직화 `PointCloud2`(900×96, point_step 27 B, x y z intensity ring timestamp) + DIFOP 패킷 1 Hz + `/tf_static` |
| 타이밍 | bag 측정값: 발행 지연, 주기 지터, 앞 블록 결손(10 % 프레임), 뒤 블록 탈락 확률(`config/airy_timing.json`) |
| 잡음·열화 | 거리 잡음, 입사각 컷, 세기 모델(임시), 서브레이 발산 0.20° × 7 |
| 공 물리 | 중력, 공기 저항, 마그누스(감아차기·톱스핀·백스핀), 너클 흔들림, 바닥 반발·굴림, 몸통 충돌 반발. RK4 1 ms |
| 키퍼 모터 | MD1K 응답 근사(데드타임 16 ms, 620°/s, 9000°/s², PD), 기본 목표각 한계와 최대 몸통 회전각 ±82°, 2 s 뒤 복귀 |

## 슛과 키커

개발 모드와 이 소스로 빌드한 AppImage는 실내에서 측정한 공(400 g, 지름 21 cm, 게이지압 6 psi)을 기본으로 사용한다. 슛 조준과 발사에 같은 물리 설정을 적용한다. 1 m와 2 m 높이에서 놓은 공의 첫 충돌 간격은 각각 681 ms와 953 ms였다. 놓을 때 공 중심이 표시 높이에 있었다고 가정하고, 공기 저항을 고려해 구한 유효 반발계수 0.805와 0.782의 평균을 반올림해 0.79로 설정했다.

- 공기 밀도는 20 °C, 습도 50%, 1기압 기준이다. 접촉 마찰 0.4와 수평 속도 변화 상한 10%는 가정값이다. 공기압은 실험 조건으로 기록하며 압력 변화에 따른 변형은 계산하지 않는다.
- ‘한 번 바운드’는 위로 출발한 공이 한 번 튄 뒤 굴러가지 않고 목표에 도달하는 초기 속도를 찾는다. 조건을 만족하는 해가 없으면 슛 생성에 실패할 수 있다.
- [실측 공 점군 모드](docs/empirical_ball.md)와 학습용 센서 비교에는 기존 둘레 69 cm의 기준 반지름을 사용한다. 공 반지름을 별도로 지정하면 일반 모드에서 그 값을 유지한다.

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

## 첫 움직임부터 연속 지령

AppImage 시작 화면의 **연속 지령 학습** 또는 **연속 지령 평가**를 선택한다. CLI는 `--train-continuous`, `--eval-continuous`, `--headless-train`, `--headless-eval`을 지원한다.

- 각각 10 Hz인 두 Airy의 96채널 점군을 도착 순으로 처리한다. 시뮬레이션 시간으로 평균 약 50 ms 간격이며 GPU 연산 속도에 따라 화면 진행 속도는 달라진다.
- base_link 기준 x 0.15~8.7 m, y ±1.5 m, z 상한 2 m다. 하한은 x 0.15~6 m에서 0.20→0.10 m로 내려간다. 구조물을 제외한 ROI의 모든 점을 입력한다. 특징은 좌표, 스캔 내 상대 시각, 링, 센서 정보, 주변 점의 분포와 거리를 사용한다.
- 기존 점군 모델을 불러와 움직임 시작 판단과 구역 예측을 각각 학습한다. 감지 전에도 GRU가 갱신된다. 최초 감지 스캔부터 골라인 통과 전까지 매 스캔에 1~12 중 하나를 내보낸다. 공 점이 누락된 스캔과 동일한 구역의 반복도 포함한다. 각 지령은 가상 모터에 전달된다. 기존 응답 모델로 몸체가 회전하면서 다음 스캔의 가림이 바뀐다. 골라인 통과 뒤에는 0°로 복귀한다. 복귀 명령은 구역 예측으로 세지 않는다. 공과 키퍼의 충돌 및 차단 채점, 실제 모터와 ROS 발행은 꺼져 있다.
- 정지 시간과 도움닫기 길이를 매번 바꾼다. 킥을 1 ms 물리 시계에 예약해 센서 스캔 중간에도 출발한다. 기본 학습에서 약 0.4%는 30초 이상 기다리고, 15%는 키커 없이 발사한다. 키커가 있는 경우 15%는 공을 그대로 둔 채 헛발질한 뒤 실제 슛을 찬다. 두 동작 사이에 모델 상태를 초기화하지 않는다.
- v0.4.7의 첫 지령은 ROI 점군만으로 학습한 두 움직임 판정기의 출력을 결합해 정한다. 공일 확률, 높이, 2·4스캔 전 점군과의 유사도를 연속값으로 사용한다. 거리별로 과거 점과 얼마나 비슷한지 계산하고 그 정보가 두 판정에 미치는 영향은 학습한다. 특정 거리에 점이 남아 있다는 이유로 발행을 강제로 막지 않는다. 과거 스캔이 모자랄 때도 기존 GRU로 판단한다. 빈 입력으로 처음 출발하지 않으며, 일단 첫 지령을 내면 스캔마다 계속 발행한다.
- 구역 예측기는 현재와 1·2스캔 전 점군 특징 차이 및 수신 간격도 사용한다. 절대 시간, 대기 기간, 킥 시각과 공의 실제 위치는 입력하지 않는다. 시뮬레이션 GT는 채점과 지도학습에 쓴다. 첫 움직임 기준은 ROI에 킥 이후 공 점이 처음 들어온 스캔이다. 첫 스캔에 처음 발행해 맞혔을 때만 첫 정답으로 센다. 조기·지연·미발행도 분모에 포함한다.
- 첫 움직임부터 정답 보상은 +20, +10, +5, +3, +2, 이후 +1이다. 첫 오답은 정답과의 구역 차이가 1, 2, 3, 4 이상일 때 각각 −2, −5, −8, −12다. 이후에는 해당 스캔의 정답 보상에 비례해 감점한다. 연속 지령의 구역 차이 k에 대해 `0.1k² + 0.2k`를 빼며 정답에 가까워지면 20%만 적용한다. 정답을 벗어나면 추가로 2점을 빼고, 직전 두 지령으로부터 A→B→A로 되돌아가면서 정답에 가까워지지 않으면 1점을 더 뺀다. 처음부터 끝까지 정답을 유지하면 +10을 더한다.
- 첫 움직임 전에 명령하면 −20과 관측 구간 전체의 최대 기본 보상만큼 감점한다. 움직임 이후 지령이 없는 스캔은 −15에서 해당 정답 보상의 60%를 더 뺀다. 관측할 수 있는 움직임이 전혀 없고 명령도 없으면 보상은 0이며 미발행으로 기록한다.
- 움직임 판단기는 조기·지연·단일 점 관측을 포함하여 별도 지도학습으로 갱신한다. 첫 4스캔이 모두 움직임 관측 전이면 이 구간을 반복한 무지령 예시도 감지기에만 추가한다. 구역 정답은 물리 엔진이 계산한 골라인 통과점으로 정한다. 슛이 끝나면 첫 관측부터 지령을 놓친 스캔까지 20·10·5·3·2·1… 가중치로 지도학습한다. 구역 손실 계수는 1, 공 점 분류 손실 계수는 0.2다. PPO는 첫 관측 이후 발행한 지령만 학습한다. 기존 실기 스택과 클러스터링 결과는 사용하지 않는다. 평가 시에는 가장 확률이 높은 구역을 선택한다. 공을 한 점만 관측한 경우 정확한 측정 시각과 스캔 도착 시각을 분리해서 기록한다.

기본 결과 폴더는 `~/RoboKeeperSim_results/continuous_v7/`다. `RKSIM_RESULTS`로 상위 폴더를 지정한다. 이전 `continuous_v6/`의 학습 이력과 분리했다. `warm.pt` 또는 AppImage 내장 초기 모델에서 시작해 PPO 갱신마다 두 학습기의 상태를 `latest.pt`에 저장한다. 다시 실행하면 마지막 지점부터 이어진다. GUI와 백그라운드 학습은 같은 폴더에 동시에 저장할 수 없다.

```bash
~/RoboKeeperSim_Train.sh gui
~/RoboKeeperSim_Train.sh start
~/RoboKeeperSim_Train.sh watch
~/RoboKeeperSim_Train.sh status
~/RoboKeeperSim_Train.sh stop
~/RoboKeeperSim_Train.sh holdout
~/RoboKeeperSim_Train.sh stationary
```

`stationary`는 가중치를 바꾸지 않고 30초 이상 정지한 공을 두 번 검증한다. 한 번은 키커가 헛발질한 뒤 차고 한 번은 키커 없이 발사한다. `stationary.json`에는 킥 전 및 첫 공 움직임 관측 전의 지령 수, 첫 관측과 첫 지령의 시차, 구역 정답을 따로 기록한다. 시차가 0이면 첫 관측과 같은 스캔에서 지령을 냈다는 뜻이다. 센서 자체의 전송 지연과 실제 모터 응답 시간은 별개다.

백그라운드에서는 시작 시점과 이후 512슛마다, GUI에서는 512슛마다 고정 120슛을 검증한다. 각 구역의 실제 골라인 통과가 10회가 되도록 하고 구역당 2회는 출발 위치 범위의 한쪽 가장자리를 사용한다. 실제 단일 점 관측 수는 라이다 측정 결과로 집계한다. 검증마다 가상 모터를 회전시키며 점군을 다시 생성한다. `summary.md`와 `validation_shots.json`에서 성적과 세부 지령을 확인할 수 있다. 첫 정답 수에서 조기·미발행은 건당 2점, 지연은 1점을 뺀 점수로 `best.pt`를 선정한다. 동점이면 조기가 적고 정시가 많고 평균 보상이 높은 순으로 고른다. 정시 발행이 0건이면 제외한다.

기본 실행의 학습량에는 상한이 없다. 누적 1,024슛 이상에서 8회 연속 선정 기준 개선이 없고, 최근 8회 모두 정시 발행이 있으며 앞뒤 4회 평균 차이가 첫 정답·정시·조기 각각 1건 및 보상 1점 이내이면 자동 종료한다. 보상 최고 기록은 0.25점 초과 개선을 기준으로 한다. `--patience`, `--min-shots`, `--interval`, `--validation-shots`로 백그라운드 기준을 바꿀 수 있다. 120 이외의 검증 수는 무작위로 생성한다. `--reuse-validation`으로 시작하면 체크포인트 해시, 누적 학습량, 시드, 보상 버전, 검증 구성과 완료 기록이 일치할 때 시작 검증을 재사용한다. `--shots`는 별도 상한을 두며 `--validation-shots 0`은 검증과 자동 정체 종료를 끈다.

실행 스크립트의 `start`와 `train`은 정체 종료 시 `--holdout-on-convergence`로 최고 모델을 별도 시드의 무작위 1,000슛에서 평가한다. `holdout`으로도 실행할 수 있다. 결과는 `holdout.json`에 따로 저장하며 모델 선택과 정체 판정에는 사용하지 않는다. 실기 검증은 별도로 필요하다.

백그라운드와 터미널 학습은 CPU 가용 코어 수와 GPU 여유 메모리로 병렬 상한을 정한다. GPU 메모리는 600 MiB를 남기고 일반 환경에서는 작업자당 1,350 MiB로 계산한다. 검증을 켜면 검증 간격보다 많은 환경을 만들지 않는다. `--workers 1`은 단일 실행, `--workers N`은 가용 한도 안에서 최대 N개를 사용한다. `--workers 0`은 같은 슛을 여러 병렬 구성에서 측정하고 첫 프레임 이후 초당 처리량이 가장 높은 구성을 선택한다. 측정 슛은 학습에서 제외한다.

**단일 RTX 4090**에서는 기본 8개 환경으로 32슛마다 갱신한다. 백그라운드 학습과 터미널 학습에서 전용 CUDA MPS를 시작하고 작업자당 활성 스레드 비율을 25%로 설정한다. 작업자당 704 MiB를 잡고 자동 측정은 최대 18개, 직접 지정은 최대 32개까지 허용한다. 예를 들어 `./RoboKeeperSim_Train.sh start --workers 24`는 24개를 확보하면 배치가 96슛으로 바뀐다. MPS 실행 파일이 없거나 시작에 실패하면 작업자당 2,200 MiB, 최대 8개로 제한한다. `RKSIM_MPS=0`으로 이 구성을 직접 선택할 수도 있다. 다른 GPU와 다중 GPU, 기존 MPS 파이프를 지정한 프로세스는 기존 자동 측정을 기본으로 사용한다.

수집 중 CUDA 주소 오류가 발생하면 해당 수집분을 폐기하고 작업자 수를 절반으로 줄여 한 번 재시도한다. 이때 시드, 슛 순서와 배치 크기를 유지한다. 같은 풀에서 다시 발생하면 오류를 보고한다. `progress.json`의 `workers`는 실제 작업자 수, `logical_workers`는 배치를 나눈 수, `gpu_recoveries`는 해당 풀의 복구 횟수다.

각 프로세스는 같은 정책으로 서로 다른 슛을 수집한다. 한 학습기가 환경당 4슛, 최소 8슛을 모아 PPO를 한 번 갱신한다. 검증 경계와 종료 시점에는 작은 배치도 저장한다. GPU 메모리 부족 또는 수집 프로세스 비정상 종료 시 실패한 수집분을 버리고 환경 수를 절반 이하로 줄여 다시 시도한다. 1개에서도 실패하면 오류를 표시한다. 고정 검증은 한 환경만 사용하고 화면 모드는 단일 환경을 유지한다. `progress.json`과 `summary.md`에서 측정 결과와 선택한 환경 수, 배치, 축소 횟수를 볼 수 있다.

`start`는 사용자 서비스로 학습을 시작한다. 터미널에서는 훈련 보상 32슛 이동평균과 고정 검증 보상 그래프를 표시한다. 2번 키로 최근 100슛의 첫 정답률 추이를 볼 수 있다. Ctrl+C로 모니터만 닫고, `watch`로 다시 열며, `stop`으로 학습을 저장하고 끝낸다. 로그인 세션을 유지하고 절전 모드를 피한다. GUI에서도 보상 그래프와 가상 모터 각도를 확인할 수 있다.

## 도면 기반 골키퍼

`config/keeper_shape.json`은 제공된 DWG의 외곽과 장착 구멍을 삼각형으로 변환한 형상이다. 폭 560 mm, 높이 2,290.046 mm이며 바닥에서 260 mm 위의 구멍을 회전축으로 사용한다. 도면의 우측을 +Y로 해석했다. 실물 판 두께는 35 mm이며 라이다 기준 앞면 X는 +100 mm, 뒷면은 +65 mm다. 판의 중심은 +82.5 mm에 두며 X 방향으로 뻗은 축과 센서 TF는 유지한다. 장면 설정에서 앞면 좌표와 두께를 변경할 수 있다. 조립 상태에서는 위 구멍은 볼트, 아래 구멍은 흰 면으로 막혀 있어 라이다가 두 구멍을 통과하지 않는다. 공 충돌은 판의 외곽과 두께를 사용한다.

실행 중 숫자 5는 키퍼 정면, 6은 뒤쪽 회전축, 7은 발판, 1은 슈터 시점이다. 근접 시점은 점군과 구역선을 일시적으로 숨기며 상단 버튼으로 다시 켤 수 있다. 표시용 인쇄 그림과 후면 프레임, 볼트, 센서 외장은 영상에서 보이는 부분을 참고한 근사 형상이다. 이 부품은 라이다와 공 충돌에 추가하지 않는다.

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
python3 tools/run_regress.py scenarios/        # 헤드리스 회귀 → ~/RoboKeeperSim_results/experiments/regress/<실행>/report.md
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
