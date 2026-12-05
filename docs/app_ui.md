# RoboKeeperSim 앱 (Godot UI) — 개발 / 시험 / 회귀

`python3 tools/app.py` 로 띄운다. BeaconSim 의 UI 골격(시작 화면·사이드바 폼·재생 바·대시보드·토스트·팔레트·결과 창·회귀 실행기)을 그대로 가져와 RoboKeeper 용으로 바꿨다.
ROS 를 쓰려면 먼저 `source /opt/ros/humble/setup.bash && source ../Robokeeper_ws/install/setup.bash`.

```
python3 tools/app.py                                  # 시작 화면 (지난 조건·모드 기억: ~/.config/robokeepersim/app.json)
python3 tools/app.py --mode dev                       # 바로 개발 모드
python3 tools/app.py --mode test --scenario scenarios/R01_random_ideal.yaml
python3 tools/app.py --no-ros                         # ROS 발행 끔
python3 tools/app.py --no-ros --selftest results/selftest   # UI 자체 시험 (마우스·키 주입, 스크린샷 저장)
python3 tools/run_regress.py scenarios/ [--ros --stack]     # 회귀: 화면 없이 일괄 실행 → results/regress/<시각>/report.md
```

## 모드
- **개발**: 수동 슛(P 배치 → K 킥), 자동 연속 슛(A), 조건을 바꾸면 "적용 (재시작)" 배지. 슛/시험/키퍼 출처 등은 재시작 없이 다음 슛부터 반영.
- **시험**: 슛 N 회를 자동으로 쏘고 기준(차단율·구역 일치율·첫 명령 지연·공 점수·P1/타이밍(ROS))으로 PASS/FAIL. 결과는 `results/gui/<시각>_<이름>/{report.md,result.json,shots.csv,scenario.yaml}`. 결과 창에서 "회귀 시나리오로 저장" → `scenarios/`.
- **회귀**: `scenarios/*.yaml` 중 `cond`/`criteria` 가 있는 것만 목록. 선택해서 실행하면 `tools/run_regress.py` 하위 프로세스가 돌고 진행·PASS/FAIL 을 시작 화면에 보여 준다. "ROS 연동" 체크면 실시간 + 실제 스택 MLP.

## 사이드바 탭
슛(슛 유형: 수준 초등/고등/아마추어/프로/직접 + 회전 무회전/직선/감아차기/톱스핀/백스핀, 아이콘 세그먼트와 무작위 풀 토글 — docs/shot_profiles.md · 키커(모션캡처) 카드 — docs/kicker_mocap.md · 표적·범위·P1 타이밍·배치/킥 버튼·현재 슛 정보) · 키퍼(명령 출처 auto/ros/ideal/none, 이상 응답 지연·구역 오차, 응답 모델, 각도 사이클: 기본 목표각 한계 및 최대 회전각 ±82°, 복귀 대기 2 s, 정착 2 s, 방어/복귀 RPM) · 센서(빔 발산·서브레이·잡음·청크, bag 타이밍 모델, lidar1/2 발행 끄기 = 고장 주입) · 장면(골대·몸통·실내·단·레일) · ROS(발행, DIFOP, P1 포착 대기, 실제 스택 자동 실행/모드, 스택 시작·종료 버튼, 스택 상태) · [시험](이름·슛 횟수·판정 기준·고장 주입 구간) · 보기(점군 표시, 점 색 세기/센서/정답 라벨, 구역·채움·궤적·통과점·몸통·벽·천장·라벨·범례, 시점 프리셋, UI 배율) · 저장(결과 폴더).

## 화면 요소
- 골문 평면: 12 구역 선(피벗에서 15° 간격), 초록 부채꼴 = 정답 구역, 보라 = 마지막 명령 구역, 하늘색 선 = 키퍼 목표각, 초록 공 = 통과 예정점, 주황 선 = 공 궤적.
- 점군: lidar1 파랑 · lidar2 주황(세기 밝기), 공에 맞은 점 빨강. 점 색 모드 "정답 라벨" 은 바닥/천장/벽/골대/몸통/공/소품 별 색.
- 대시보드: 공 x·속도·통과까지, 현재 슛(정답 구역·표적), 통과 결과(차단/실점 + 겹침·빗나감 거리), 키퍼 화면각·목표·첫 명령 지연, 집계(슛·차단·구역 일치·명령), 실제 스택(타이밍 모니터·인지·레코더 P1·MLP 상태), 점군 수.
- 재생 바: 일시정지, 배속 0.25~4x, 배치·킥·연속·재시작, 시간/RTF/프레임 계산 시간, 키퍼 출처 칩, ROS 칩, 타이밍 모니터 칩, 표시 토글(L1 L2 구역 궤적), 적용 배지, 대시보드·팔레트·도움말.
- 단축키: P 배치 · K 킥 · X 치우기 · A 연속 · ←/→ 키퍼 ±15°(수동 개입으로 기록) · ↓ 0° · Space · [ ] 배속 · R 재시작 · 1 2 3 4 V 시점 · F 공 따라가기 · Z T C W 표시 · Ctrl+K 팔레트 · Ctrl+F 검색 · Ctrl+B 사이드바 · F1 도움말.

## 구조
- `rk_sim/server.py` Backend(모드·조건·엔진 재생성·ROS 링크·스택·세션·메시지 루프) + GodotLink(창 실행·TCP·페이싱). 송신 소켓은 블로킹(큰 점군이 끊기지 않게), 수신은 MSG_DONTWAIT.
- `rk_sim/ui_schema.py` 탭·항목 정의, 값 읽기/쓰기, 요약, mode/info 메시지. `rk_sim/runner.py` ShotSequencer(슛 단계기·명령 기록·판정 포착), `rk_sim/evaluate.py` 기준·지표, `rk_sim/session.py` TestSession/RegressRun/프리셋, `rk_sim/roslink.py` ROS 브리지 + 실제 스택 상태 구독, `rk_sim/stack.py` 스택 하위 프로세스.
- `godot/client.gd` 3D 장면·점군·오버레이·카메라·UI 조립. `godot/{ui_kit,fx,form,sidebar,start,ux,result_dialog}.gd` 는 BeaconSim 공용(문구만 수정). `godot/selftest.gd` UI 자체 시험. `godot/main.gd` 진입점.
- 예전 `tools/run_viewer.py` 는 `app.py --mode dev` 로 넘긴다. `run_sim.py --godot`, `run_batch.py --godot` 는 `GodotViewer`(godot_link.py) 가 새 클라이언트 프로토콜로 보낸다.

## 검증 (2026-12-03)
- `--selftest`: 시작 화면 3모드 → 개발 시작 → 배치·킥·차단 → 라이브 변경(lidar2 끔) → 재시작 필요 변경(골 폭)과 적용 → 점 색 모드·시점 → 일시정지·배속 → 팔레트·도움말·사이드바 → 시험 2슛 PASS 결과 창. 스크린샷 `results/selftest/*.png`.
- ROS 폐루프(개발 모드, 실제 스택 자동 실행, 키퍼 auto→ros): P1 포착 → 킥 → MLP 첫 명령 0.14~0.19 s → 키퍼 이동·차단. 타이밍 모니터 OK. 구역 일치는 3/7 (실제 MLP 가 한 구역 바깥을 고르는 경향, 이전 관찰과 같음).
- 회귀 `scenarios/R01, R02` 헤드리스 PASS (약 2.7× 실시간).

## 키퍼 각도 사이클
- 기본 목표각 한계와 최대 몸통 회전각은 ±82°다. 1번부터 12번 구역의 목표각은 +82°, +67.5°, +52.5°, +37.5°, +22.5°, +7.5°, −7.5°, −22.5°, −37.5°, −52.5°, −67.5°, −82°다. 이전 ROS 발행기의 구역 1·12 명령인 ±82.5°는 수신할 때 ±82°로 변환한다.
- |각| ≤ 82°인 명령을 받으면 설정한 목표각 한계로 클램프하고 DEFEND로 전환한다. 범위 초과 명령은 기본 설정에서 FAULT가 되며 다음 슛 배치 때 해제된다. `keeper.over_limit`을 `clamp`로 설정하면 목표각 한계로 클램프한다.
- 마지막 목표각 뒤 2 s(recovery_duration_s) 가 지나면 RECOVERY: 0° 로 복귀(속도 = 최고 각속도 × return_rpm/target_rpm). |각| ≤ 1° 로 2 s(idle_duration_s) 정착하면 IDLE. 전이 판정은 50 Hz 폴링 틱.
- 슛 종료 시 심이 따로 복귀 명령을 내지 않는다(예전 return_zero 제거). 대시보드 키퍼 칩에 상태(대기/방어/복귀 중/FAULT) 표시. 모델 점검: `python3 rk_sim/keeper.py`.


## 성능 메모 (2026-12-03)
- 점군은 Godot MultiMesh 로 그린다: 파이썬이 인스턴스 버퍼(변환 12 + 색 4 float)를 만들어 보내고 GDScript 는 `buffer` 대입만 한다(이전엔 43k 점 루프가 프레임마다 돌아 버벅였다). 점 색 모드(세기/센서/라벨)는 서버가 다음 프레임부터 반영.
- 모캡 클립은 npz 캐시(첫 실행만 2 s). 엔진 준비 0.2 s, 재시작 0.05 s (`준비 시간:` 로그).
- 시작 지연(창 뜨고 UI 까지 10 s, 첫 점군 20 s)의 원인과 수정: (1) 폰트를 UI 생성 뒤에 올려 한글 라벨마다 시스템 폰트 대체 검색 → `_prepare_fonts` 를 UI 생성 전에(10→4 s). (2) 남은 8 s 는 컨테이너를 트리에 붙일 때 부모의 THEME_CHANGED → `_size_changed` 가 자식 라벨 최소 크기를 먼저 묻고, 그 시점 자식의 테마 캐시가 아직 **Godot 기본 테마 폰트(Open Sans, 한글 없음)** 라서 한글 단어(스크립트 런)마다 fontconfig `FcFontMatch`(≈12 ms)가 돌았다(gdb 중단점으로 확인: 패턴 가족 "Open Sans SemiBold", 문자 1개씩 4396회). 헤드리스는 시스템 폰트 조회가 없어 재현되지 않는다. `ThemeDB.get_default_theme().default_font = font_body` 로 기본 테마 폰트를 Pretendard 로 바꿔 해결 — 창 연결 1.0 s, 4 s 시점에 점군까지 표시. 접근성 끄기·텍스트 드라이버 교체·아이콘 캐시는 효과 없었다.
- 배포: `packaging/build_appimage.sh` → AppImage(README "바로 실행"). 결과 폴더는 `RKSIM_RESULTS`(AppRun 이 `~/RoboKeeperSim_results` 로 설정).
