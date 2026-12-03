# RoboKeeperSim 현황 (2026-12-02)

점군 수준 로봇 골키퍼 시뮬레이터. 듀얼 RoboSense Airy(96링 반구형, 10 Hz, 50 ms 교대)를 RGL(Robotec GPU Lidar)로
재현해 `/lidar1/points`, `/lidar2/points` 로 내보내고, **실제 Robokeeper_ws 스택을 한 줄도 바꾸지 않고** 그 위에 돌린다.

## 구성

```
RoboKeeperSim/
  cpp/airy_core.cpp        C++ 핫패스: RGL 레이캐스트 + 서브레이 strongest 선택 + 조직화 프레임 (libairy_core.so)
  rk_sim/airy.py           AiryPattern(셀별 방향표), AirySensor(backend auto|cpp|python), AiryFrame
  rk_sim/airy_core.py      ctypes 바인딩
  rk_sim/scene.py          실내·골대·몸통·공 메시 (개체 ID: FLOOR 1 CEILING 2 WALL 3 GOAL 4 BODY 5 BALL 6 PROP 7)
  rk_sim/ball.py           공 물리(RK4, 항력, 마그누스, 바운드/굴림), solve_shot(표적 → 초속)
  rk_sim/keeper.py         MD1K 응답 모델 (데드타임 16 ms, 620°/s, 9000°/s², PD) — 실측 29 ms / 265 ms / 3.5° / 770 ms 근사 + 실제 각도 사이클(±75°, 80° 초과 FAULT, 2 s 뒤 0° 복귀, 2 s 정착; docs/app_ui.md)
  rk_sim/engine.py         센서 2대 + 씬 + 공 + 키퍼를 시간 순으로 진행 (chunk 서브스텝으로 움직이는 물체 재현)
  rk_sim/ros_bridge.py     PointCloud2(900×96, step 27) 발행, 실시간 페이싱, DIFOP 패킷, 정답 토픽, 목표각 구독
  launch/sim_stack.launch.py  실제 스택 서브셋(TF, 교차 발행, 타이밍 모니터, 인지, 레코더, MLP) — 드라이버/PTP/모터/UI 제외
  tools/extract_airy_pattern.py  실제 bag → config/airy_pattern.npz (셀별 방향표)
  tools/compare_static_ball.py   실제 bag 정지 공 vs 심 (점수·z 범위·구 피팅)
  tools/run_sim.py         시나리오 YAML 1회 실행 (헤드리스 / --ros)
  tools/run_batch.py       실제 스택 위에서 슛 N회 연속 (P1 배치 → 슛 → 정리)
  tools/record_topics.py   평가용 토픽 JSONL 기록
  tools/evaluate_shot.py, tools/evaluate_batch.py  정답 구역·차단·지연 평가
  scenarios/*.yaml         static_ball, shot_center, shot_from_placement
  rk_sim/timing.py         실제 bag 에서 잰 타이밍 모델(config/airy_timing.json): 헤더 지터, 블록 결손, 발행 지연, 링 오프셋
  tools/analyze_bag_timing.py  bag → 타이밍 통계 JSON (period, phase, rx−hdr, height 분포, 결손 위치, 링 오프셋)
  rk_sim/godot_link.py     Godot 뷰어 연동: 장면 glb 내보내기, TCP 프레이밍(BeaconSim 프로토콜), 점군·상태 송신, 명령 수신
  godot/main.gd            Godot 4.7 뷰어(단일 스크립트): 장면·점군·HUD·12구역 선·시점 프리셋·키보드 명령
  tools/run_viewer.py      뷰어 대화식 실행 (--ros 면 실제 스택과 동시에)
```

## Godot 뷰어

**2026-12-03: BeaconSim 식 앱 UI(개발/시험/회귀, 사이드바·대시보드·결과 창)로 대체. 사용법은 [app_ui.md](app_ui.md). 아래는 예전 뷰어 설명.**

```bash
python3 tools/run_viewer.py            # 뷰어만: P 공 배치, K 킥, ←/→ 키퍼, Space 정지, [ ] 배속, V 시점, 1/2 라이다, Q 종료
python3 tools/run_viewer.py --ros      # + /lidar1,/lidar2 발행 → 실제 스택과 폐루프 (MLP 목표각이 HUD '목표' 에 보임)
python3 tools/run_sim.py scenarios/shot_from_placement.yaml --godot     # 시나리오 재생
python3 tools/run_batch.py --n 10 --out results/b.jsonl --godot         # 배치 관전
```

- 파이썬이 TCP 서버, Godot 이 클라이언트. 프레임 = `<u32 json><u32 bin><json><bin>`, 배열은 json['arrays'] 로 기술.
- 좌표: ROS(x 전방, y 좌, z 상) → Godot(x, z, −y). 원점 축 표시: 빨강 x, 초록 y, 파랑 z.
- 점군: lidar1 청록, lidar2 주황(세기로 밝기), 공에 맞은 점은 빨강. 골문 평면에 피벗 기준 15° 방사선(12구역).
- 폰트: Pretendard(OFL) 를 FontFile.load_dynamic_font 로 읽어 가져오기 캐시(.godot) 없이 동작.
- 시험용: `--screenshot 경로 --shot-delay 초` 로 화면 PNG 저장, `--auto --auto-kick 초` 로 자동 배치·킥.
- 검증: 실제 스택 active + 뷰어 동시 실행에서 MLP 목표각 −82° 를 키퍼가 따라가는 장면 저장(results/viewer_shot4.png).

## 듀얼 라이다 타이밍 (bag 측정 → 재현)

tools/analyze_bag_timing.py 로 original_20261110T174847Z(303프레임)·trail_filter_aba(400프레임)를 재서 config/airy_timing.json 에 두고, rk_sim/timing.py(TimingModel) 가 엔진에서 프레임마다 적용한다(`Engine(timing_enabled=False)` 면 이상적 타이밍).

| 항목 | bag | 심(120프레임 검증) |
|---|---|---|
| 헤더 주기 | 100.000 ms, 순수 지터 sd 0.04 ms, 10프레임마다 ±4.6 ms 점프 쌍 | 100.00 ms, sd 0.85(점프 포함), 95.4/104.6 |
| lidar2−lidar1 위상 | 50.06 ms (sd 0.5), 드리프트 −0.6 µs/s | 50.06 ms (sd 0.85) |
| 발행 − 헤더 | 116.8 / 117.2 ms (sd 1.8, 111~126) | 117.0 ms (sd 1.8) |
| 블록 수 | 900 (81%), 899 (8%), 859~861 (10%, 1 Hz 로 앞 41블록 결손) | 900/899/858~860 |
| 블록 간격 | 111.1031 µs | 111.07 µs(패턴 파일 값) |
| 블록 안 링 발사 | 8링씩 12그룹, 0/5.7/12.4/19.1/25.8/33.4/42.0/50.5/59.1/70.3/81.8/93.2 µs | 동일 |

결과 PointCloud2 height 는 859~900 으로 변하고, header.stamp 는 결손 프레임의 20% 에서 +4.56 ms 이동한다(bag 의 104.6/95.4 ms 주기 쌍).
실제 lidar_timing_monitor 판정: OK, phase 50.07 ms. 재현하지 않는 것: 두 센서 시계 오프셋(bag 에서 rx−hdr 차 0.4 ms 로 구분 불가), 드리프트(무시 가능), trail bag 에만 있던 드문 792/918 블록 프레임.

## 빌드·실행

```bash
# C++ 핫패스 (한 번)
cmake -S cpp -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j      # → lib/libairy_core.so

# 실제 스택 (Robokeeper_ws 는 colcon 빌드 완료 상태; angles 헤더는 third_party/ros_deps 오버레이)
source /opt/ros/humble/setup.bash && source ../Robokeeper_ws/install/setup.bash
ros2 launch launch/sim_stack.launch.py infer:=true publish_mode:=active     # shadow 면 목표각 미발행

# 슛 1회 (실시간, 20 Hz 교대)
python3 tools/run_sim.py scenarios/shot_from_placement.yaml --ros
# 배치 + 평가
python3 tools/run_batch.py --n 20 --out results/batch.jsonl && python3 tools/evaluate_batch.py results/batch.jsonl
# 헤드리스 (ROS 없음, 60~90 fps)
python3 tools/run_sim.py scenarios/shot_center.yaml
```

## 성능 (RTX 4060 Ti, 정지 씬, 프레임 = 900×96 빔 × 7 서브레이)

| 백엔드 | chunk 15 블록 | chunk 30 | chunk 60 |
|---|---|---|---|
| python(numpy) | 42 ms, 23.6 fps | 35 ms | 32 ms |
| **cpp (기본)** | **16.7 ms, 60 fps** | 12.9 ms, 77 fps | 11.2 ms, 89 fps |

실시간 요구는 20 fps(두 센서 합). 두 백엔드의 히트 수·공 점수는 프레임 단위로 동일하다(검증됨).
ROS 발행은 PointCloud2.data 를 `array('B')` 로 넘겨야 10 Hz 가 나온다(bytes 로 주면 rclpy 가 요소 검사로 3.7 Hz).

## 실제 스택 연결 검증 결과

- lidar_timing_monitor: lidar1 9.999 Hz, lidar2 9.999 Hz, 출력 19.998 Hz, phase 49.99995 ms → **OK**
- perception_monitor OK. 정지 공(8.5 m): lidar2 4~5점 → 클러스터 → 공 1개(READY).
- 레코더(획득) 로직은 `robokeeper_infer_mlp_gui` 안에 있어 Qt offscreen 으로 켠다. 센서 준비 검사(SensorReadiness)가
  DIFOP 패킷(1248 B, 헤더 a5ff005a11115555, [301:303]=0101, 시각)을 요구하므로 브리지가 1 Hz 로 발행한다.
- 추적기 절차: **P1(x 7.5~9.0)에 공이 lidar1 로 3프레임 이상 정지 관측 → x<7.8 통과 시 추적 시작.** 따라서 슛 시나리오는
  `place_before: true` 로 공을 먼저 올려 둔다(shot_from_placement). 6 m 에서 바로 던지면 추적기가 잡지 않는다.
- 폐루프(active) 1회: 출발 후 0.107 s 추적기 첫 비행 검출, 0.111 s 첫 목표각, 통과(0.598 s) 시 키퍼 −52.7°(정답 −50.2°) → 차단.
- 배치 6회: P1 포착 6/6, 기록점 9~13/슛, 첫 명령 0.12~0.17 s, 차단 6/6. MLP 최종 구역은 정답보다 한 구역 바깥으로
  치우치는 경향(6/6) — 심 궤적(항력 0.25, 무회전)과 실제 학습 분포의 차이이거나 모델의 의도적 바깥 편향일 수 있음. 미해결 관찰.

## 좌표·부호 규약

- base_link: x 전방(슈터 쪽), y 좌, z 상. 라이다 장착은 실제 캘리브레이션 값(engine.DEFAULT_MOUNTS).
- 키퍼각 = 실제 **화면각**: 0 수직, + 는 몸통 끝이 +y(구역 1~6), − 는 −y(구역 7~12). 구역 k 대표각 = 82.5 − 15(k−1).
  구역은 피벗(골문 중앙, 바닥 위 0.26 m)에서 본 통과점의 수직 기준 각으로 정한다(실제 angle_layout 과 일치 확인).
- MLP 토픽 `/robokeeper/infer/target_angle_deg` 는 모터각 = −화면각 → 브리지 target_sign=−1 로 되돌린다.

## 가정·알려진 차이 (사용자 확인 필요)

1. **바닥 높이 z = −0.21** 은 가정(라이다로 바닥 관측 불가). 구역 각도와 차단 판정이 이 값에 의존한다.
2. 실제 lidar1 ring 0 이 1.4~2.3 m, z≈0.094 수평면에 막히는 현상은 재현하지 않는다(단 prop 기본 꺼짐). 공 방위에서
   ring 0(1.14°)과 ring 1(1.10°) 고도각 차가 0.04° 뿐이어서 상자 모델로는 ring 1 까지 막혀 실제 로봇과 어긋났다.
3. 빔 발산 반각 0.2° + 추정 세기 기준 strongest 로 정지 공 점수 lidar1 6(실제 8), lidar2 5(실제 4.8), z 범위 일치.
4. 세기(intensity) 값은 임시 모델(미보정). 반환 탈락은 입사각 80° 컷만.
5. lidar2 피치 +0.1~0.2° 차이 가능성(정지 공 하단 링 히트 재현에서 관찰).
6. Godot 뷰어는 표시 전용(렌더링이 센서에 영향 없음). 골망은 x = goal_x − 1 에서 공을 치우는 것으로 대신한다.
   키퍼 몸통에 맞은 공은 튕긴다(engine._collide_body: 반발 0.55, 접선 0.75 — 가정). 정리(settle) 시각이나 전방 벽 밖에서 치운다.
   2026-12-03 수정: 일반·일괄 슛은 공 중심을 `floor_z + ball_radius`로 계산해 바닥에서 출발한다. 예전 저장 설정의
   `shot.z0`는 무시한다. 기본값에서는 중심 z=−0.105 m이며, 뷰어의 받침대도 제거했다. YAML은 `ball.on_ground: true`로
   같은 조건을 사용한다. 기본 센서의 GPU 검사에서는 두 타이밍 프로필 모두 8.5 m 바닥 공의 반환점이 센서별 5프레임에서
   모두 0이었다. 바닥 공의 P1 포착은 미해결이며, 결과는 `results/ground_placement_check/geometry_gpu.json`에 남겼다. 센서는 base_link 위 5 cm
   (현재 가정 바닥 위 0.26 m)에 있고 기둥을 그려 표시한다. 실제 바닥·센서 위치 기준은 추가 확인이 필요하다.
7. 골대 깊이 프레임(바닥 측면 바 2개 + 뒤 가로 바 + 뒤 기둥 1.2 m)은 기둥에서 **뒤(−x)로 1.8 m**. bag 에서 x 0~1.8 에 보이던
   고반사 바(rails)는 골대 앞으로 튀어나오는 모양이라 기본 꺼짐(scene_params rails=dict(...) 로 되살릴 수 있음). 실물 치수 확인 필요.
