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
python3 tools/run_regress.py scenarios/                # 헤드리스 회귀 → ~/RoboKeeperSim_results/experiments/regress/<실행>/report.md (FAIL 있으면 exit 1)
python3 tools/app.py --no-ros --selftest "${RKSIM_RESULTS:-$HOME/RoboKeeperSim_results}/experiments/selftest"   # UI 자체 시험 + 스크린샷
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
packaging/build_appimage.sh [버전]      # → ~/RoboKeeperSim_results/experiments/빌드/local/appimage/
```

python-build-standalone 3.10 + numpy/scipy/PyYAML + PyTorch 2.5.1 CPU + RGL core + Godot 4.7.2 + `lib/libairy_core.so` + 코드·설정·모캡·시나리오·문서를 담고,
동봉 파이썬으로 연속 지령 모델 초기화와 추론, 헤드리스 회귀 1개를 점검합니다. 먼저 C++ 핫패스를 빌드해 두어야 하고, 같은 PC 에 BeaconSim 빌드가 있으면 내려받은 파일을 재사용합니다.
`packaging/AppRun` 은 ROS 2 Humble 이 있으면 `setup.sh` 를 읽고, 결과를 `~/RoboKeeperSim_results`(`RKSIM_RESULTS`)에 둡니다. 라이선스 표기는 `packaging/THIRD_PARTY.md`.

빌드 경로는 `RKSIM_BUILD_DIR`로 바꿀 수 있습니다. v0.4.7의 점군 움직임 판정기를 준비하려면 아래처럼 구역 모델과 참조 움직임 모델을 지정합니다.

```bash
python3 tools/warm_continuous.py --source ~/RoboKeeperSim_results/archive/continuous_v6/warm.pt \
    --prior ~/RoboKeeperSim_results/archive/continuous_v5/best.pt --seed 31001 --shots 300 \
    --out ~/RoboKeeperSim_results/continuous_v7/warm.pt
```

두 모델의 움직임 인코더와 GRU가 같은지 확인하고, 참조 모델에서 움직임 판정층만 가져옵니다. 입력 점군에서 공일 확률과 높이에 따른 가중치를 계산하고, 2·4스캔 전 점군과의 연속적인 유사도를 여러 공간 척도에서 계산합니다. 이 척도는 거리 기준으로 지령을 차단하는 조건이 아닙니다. 두 모델의 출력을 조합하는 계수와 편향을 시뮬레이터의 스캔별 정지·이동 라벨로 학습합니다. 초기 보정 단계에서는 조기 발행의 영향을 줄이기 위해 정지 스캔 손실을 25배로 둡니다. 이후 학습에서는 참조 판정층을 고정하고 현재 판정층과 결합 계수를 갱신합니다. 구역과 공 분류 가중치는 초기 보정 중 유지합니다.

위 명령은 새 시뮬레이션을 생성합니다. 고정 검증과 독립 평가 시드는 학습에서 제외합니다. `--prior` 없이 단일 판정층을 보정할 수도 있습니다. v6 이하 체크포인트를 v7 코드에서 직접 평가할 때는 예전 2cm 조건을 적용하지 않으므로 원본과 비교할 때는 이전 버전 실행 파일을 사용합니다.

빌드 시 `RKSIM_WARM`으로 다른 보정 파일을 지정할 수 있습니다. AppImage에는 실행용 점군 모델, 헤드리스 학습과 평가가 포함됩니다. 실기 MLP와 학습 기록은 포함하지 않습니다. `packaging/continuous.sh`는 AppImage와 함께 설치하며 파일명은 `RKSIM_APPIMAGE`로 지정할 수 있습니다.


## 슛 감지와 방향 예측 분리

소스 실행 시 명시한 체크포인트나 재개할 `latest.pt`가 없으면 모델 폴더의 `ball_direction.pt`, `warm.pt`, 앱 내장 가중치 순으로 초기화합니다. 구버전 가중치는 기존 구조를 유지합니다. 현재 소스로 새로 빌드할 때도 `ball_direction.pt`가 우선이며 `RKSIM_WARM`이 설정되어 있으면 해당 파일을 사용합니다.

공 전용 모델은 슛 감지에 전체 ROI를 사용합니다. 방향 예측은 점별 분류와 같은 스캔 안에서의 깊이 비교로 공으로 분류한 점만 사용합니다. 자세 보정층, 주변 점 특징, 전체 점군의 GRU 구역 점수는 방향 계산에 전달되지 않습니다. 공과 발이 겹치면 공 분류 자체가 틀릴 수 있으므로 자세를 바꾼 같은 슛을 쌍으로 평가합니다.

`python3 tools/fit_ball_direction.py SOURCE OUTPUT TRAIN_LIST DEV_LIST`로 기존 독립 감지기를 유지한 채 공 분류와 방향 예측을 지도학습합니다. 두 목록에는 서로 겹치지 않는 캡처 파일의 경로를 한 줄에 하나씩 넣습니다. 구역 학습에는 물리 엔진이 표시한 공 표면 점과 실제 도착 구역을 쓰고, 개발 검증부터는 모델이 고른 점을 씁니다. 출력은 새 파일에만 저장합니다.

## 유효 방위각 종료 시점의 로컬 평가

`tools/capture_onset_cases.py`와 `tools/eval_early.py`의 `--window-delivery`를 켜면 각 센서의 허용 방위각을 통과한 마지막 빔까지만 GPU에서 생성합니다. 현재 Airy 패턴은 총 900블록 중 696블록까지 사용합니다. 두 센서의 회전 주기와 위상은 유지합니다. 모델 입력의 시간 특성은 스캔 시작에 고정 117ms를 더한 시각을 기준으로 정규화합니다. 실제 전달 시각은 마지막 유효 블록이 끝나는 시각과 마지막 빔 측정 시각 중 늦은 쪽으로 정합니다.

이 실험은 드라이버의 프레임 조립이 끝나기 전에 유효 구간을 꺼낼 수 있다고 가정합니다. 일반 평가와 ROS 발행은 기존 드라이버 지연 설정을 계속 사용합니다. 고정 홀드아웃은 실험 옵션을 허용하지 않습니다. 캡처 파일의 `entity`, `stamp_ms`, `start_ms`는 오프라인 검증용으로만 저장되며 추론 입력에 추가하지 않습니다.

## 첫 움직임과 구역 지도학습

`tools/fit_sparse_onset.py --balance-motion`은 일반 슛과 움직인 공 점이 1~2개인 슛, 첫 공 점을 킥 후 1ms 이내에 관측한 슛, 헛발질 2회 이상 뒤의 슛을 따로 채점합니다. 훈련과 분리된 `--dev`가 필요합니다. 킥 직후의 점 측정 시각은 캡처의 `acquired`에서, 헛발질 횟수는 같은 이름의 JSON에 있는 `kicker.feint_count`에서 읽습니다. 정보가 없는 장면에는 해당 조건의 추가 가중치를 주지 않습니다. 두 값 모두 추론 입력에는 들어가지 않습니다.

```bash
python3 tools/fit_sparse_onset.py --source "$base" --out "$out/balanced.pt" \
    --train "$out"/train/*.pt --dev "$out"/dev/*.pt --balance-motion
```

이 옵션은 움직임 감지 출력층만 조정합니다. 개발 검증의 조기 발행을 우선 줄이고, 조기 발행 수가 같을 때 각 그룹의 첫 반응 수가 원본보다 줄어드는 후보를 피합니다. 후보를 확정한 후 별도의 평가 자료를 처음부터 재생해 시작 직후 4스캔과 정지 구간도 확인합니다.

헛발질을 연속으로 기록하려면 `feint` 또는 `switch`에 `--feint-count 3`을 붙입니다. 기본값은 1입니다. `feint`는 같은 발로 헛발질한 뒤 슛을 하고, `switch`는 마지막 슛에서만 발을 바꿉니다. 중간에 감지기 상태를 초기화하지 않도록 한 장면에 모든 시도를 저장합니다. 좌우 비교 시 양쪽에 같은 횟수를 지정합니다.

아래는 새 실험 폴더에서 실행하는 예입니다. train은 가중치 학습, dev는 모델 선택, eval은 최종 비교에만 사용합니다. 각 좌우 쌍은 시드와 슛 수를 맞춥니다. 각 조건에서 두 발의 실제 골라인 통과점과 발사 시각이 일치하는지 비교기가 확인합니다.

```bash
out=$(python3 -m rk_sim.result_paths paired)
base="$HOME/RoboKeeperSim_results/continuous_v7/warm.pt"
for split in train dev eval; do
    case "$split" in train) seed=501000 ;; dev) seed=502000 ;; eval) seed=503000 ;; esac
    for kind in direct fixed feint switch; do
        seed=$((seed+1))
        for foot in left right; do
            python3 tools/capture_onset_cases.py "$out/$split" "$kind" "$foot" "$seed" 12
        done
    done
    python3 tools/capture_onset_cases.py "$out/$split" solo right "$((seed+1))" 8
done
python3 tools/fit_sparse_onset.py --source "$base" --out "$out/onset.pt" --train "$out"/train/*.pt
python3 tools/fit_early_zones.py --source "$out/onset.pt" --out "$out/combined/warm.pt" \
    --train "$out"/train/*.pt --dev "$out"/dev/*.pt --epochs 55 --lr .001 --augment
python3 tools/fit_sparse_onset.py --source "$out/combined/warm.pt" --startup-only \
    --train "$out"/train/*.pt --out "$out/final/warm.pt"
python3 tools/compare_onset_cases.py "$out/eval" "$base" "$out/final/warm.pt" --out "$out/result.json"
```

- `direct`는 무작위 시점, `fixed`는 고정 시점, `solo`는 키커가 없는 슛입니다. `feint`는 본 슛과 같은 발, `switch`는 반대 발로 먼저 25cm 옆을 빗찹니다. 왼발은 오른발 모캡을 반전합니다. 헛발질 뒤 도움닫기 동작을 다시 재생해서 자세가 불연속적일 수 있습니다.
- 첫 킥 후 공 점이 ROI에 들어온 스캔이 정시 기준입니다. 움직임 판정층은 정지 스캔에 75배, 첫 공 점이 1~2개인 스캔에 4배 손실 가중치를 둡니다. 공 개체 ID, 킥 시각과 공 점 수는 지도학습과 채점에만 사용합니다.
- `--startup-only`는 과거 스캔이 4개 미만일 때 사용할 별도 판정층을 학습합니다. 시퀀스를 여러 위치에서 잘라 첫 스캔부터 공이 움직이는 경우도 포함합니다. 학습 중 공 점을 가린 예제를 추가해 사람만 보일 때의 오작동을 줄입니다. 기존 체크포인트에는 기존 GRU의 판정층을 그대로 사용합니다.
- 구역 모델은 물리 엔진의 골라인 통과 구역을 정답으로 사용합니다. 첫 다섯 스캔의 가중치는 20, 10, 5, 3, 2이고 이후에는 1입니다. 좌우 반전 증강은 학습 자료에만 적용합니다. 개발 자료에서 첫 구역 정답, 초기 세 스캔과 전체 정답 수를 확인해 새 가중치의 반영 비율을 선택합니다. 추론 시 추가 모델을 실행하지 않습니다.
- 같은 기록을 두 모델에 순차 재생합니다. 지령으로 모터가 움직여 달라지는 가림은 이 비교에 포함되지 않습니다. 첫 지령 정답은 제때 발행하고 실제 구역까지 맞힌 슛만 셉니다.

### 첫 움직임이 한두 점일 때의 지도학습

시뮬레이터에서 공을 찬 뒤 처음으로 움직이는 공 점이 관측된 스캔을 정답으로 사용한다. 같은 스캔에 킥 전의 공 점도 함께 들어올 수 있으므로 점별 측정 시각으로 구분한다. 공을 차지 않는 정지·헛발질 기록은 모든 스캔에 `moving_count=0`, `target=-1`을 저장한다. 좌우 한 쌍은 같은 분할에 넣고, 최종 시험 시드는 학습과 개발에서 제외한다.

```bash
python3 tools/fit_sparse_onset.py --source "$base" --out "$out/sparse/warm.pt" \
    --train "$out"/train/*.pt --dev "$out"/dev/*.pt
```

`--dev`를 주면 첫 관측 1~2점 손실 가중치 1·4·16과 보정 비율 25~100%를 비교한다. 움직임 감지층의 점군 통계에만 학습을 적용하고 공 분류기와 구역 예측은 고정한다. 개발 자료에서 먼저 조기 발행 장면을 최소화한다. 3점 이상 정시율이 기존보다 1%p 넘게 하락하면 후보 순위를 낮추고, 한두 점 정시 건수에 2배 가중치를 준다. 개선되는 후보가 없으면 원래 가중치를 유지한다. 모델 선택은 시작 전용 판정층이 담당하는 첫 네 스캔을 제외한다. 최종 검증에서는 첫 스캔부터 실제 지령 경로를 순차 재생해야 한다.

정시 발행률과 처음에 맞힌 구역의 비율을 분리한다. 첫 스캔 정시는 물리적 킥부터 지연이 0이라는 뜻이 아니다. 공 점의 측정 시각과 스캔 도착 시각을 따로 기록한다. 헛발질 후 실제로 차는 사례에서는 킥 전 발행과 킥 후 첫 움직임 점이 도착하기 전 발행을 구분한다. 헛발질만 한 경우는 한 번이라도 지령을 보내면 해당 장면 전체를 오발행으로 센다.

### 일반 슛의 첫 방향 지도학습

`tools/fit_first_direction.py`는 방향 예측층이 하나 있는 지도학습 체크포인트에서 시작한다. 움직임 감지, 공 인식, 점군 인코더는 고정한다. 한 예측층은 기존 가중치에서 시작해 첫 관측에서 1~6번과 7~12번을 구별하고, 세 번째 관측부터는 기존 모델의 분포를 유지하는 손실을 추가한다. 다른 두 예측층은 서로 다른 초기값으로 구역 정답과 초반 한 칸 오차를 함께 학습한다. 세 예측층은 같은 점군 요약과 과거 이력을 사용한다. 구역별 점수를 평균한 뒤 기존 순환 신경망의 점수와 합쳐 스캔마다 지령 한 개를 계산한다. 첫 움직임이 1~2점인 슛의 가중치를 낮춘다. 점 수와 킥 시각은 추론에 사용하지 않는다.

```bash
python3 tools/fit_first_direction.py --source "$out/direction/warm.pt" \
    --train "$out"/train/*.pt --out "$out/first/warm.pt"
```

일반 슛은 킥 시점과 속도, 회전, 타깃을 무작위로 생성하고 왼발과 오른발 수를 맞춘다. 조기 발행과 지연을 포함한 모든 슛을 분모로 첫 반응, 좌우 일치, ±1구역 이내, 정확한 구역 일치를 각각 집계한다. 6번과 7번은 인접하면서도 좌우가 다르다. 무작위 일반 슛과 구역별 개수를 맞춘 평가 자료는 따로 비교한다. 검증에서 기존 모델보다 떨어질 수 있으므로 학습 결과는 별도 경로에 저장한다.

### 초기 방향 예측과 부분점수 비교

첫 움직임이 ROI에서 관측된 스캔을 1번으로 센다. 시각은 센서 발행 간격에 따라 달라지므로 학습에서는 스캔 순서를 사용한다. 조기·지연·미발행은 첫 지령 점수가 0이다.

| 실제 구역과의 차이 | 첫 스캔 | 두 번째 | 세 번째 이후 |
|---|---:|---:|---:|
| 정답 | 1 | 1 | 1 |
| 한 칸 | 0.5 | 0.25 | 0 |
| 두 칸 이상 | 0 | 0 | 0 |

학습 시 `--partial-credit`를 지정하면 처음 두 스캔에서 정답 교차 엔트로피와 예상 부분점수의 음의 로그를 절반씩 합산한다. 세 번째부터 정답 교차 엔트로피만 사용한다. (1, 12)는 서로 이웃하지 않는다. 6번과 7번 사이의 예측은 한 칸 차이인 동시에 반대쪽 지령이다. 평가에서 방향과 거리를 따로 집계한다.

`fit_early_zones.py`는 기존 시계열 가중치를 조정한다. `fit_direction.py`는 공일 확률과 거리를 연속 가중치로 삼아 ROI 반환점의 위치와 분산을 요약한다. 현재와 이전 최대 8개 스캔의 변화에서 12개 구역의 순서와 예측 폭을 학습하고 기존 예측과 합친다. 기존 점 인코더, 공 분류와 움직임 판정을 고정한다. 구역별 각도는 15도, 낮은 반환점의 높이 기준은 16cm로 둔다. 희소하거나 가려진 스캔에서는 방향 정보가 불충분할 수 있다. 실제 킥 시각, 목표 구역, 공 라벨, 미래 스캔은 추론 입력에 포함하지 않는다.

위 예시에서 만든 `$out`과 움직임 학습이 끝난 모델을 사용해 다음처럼 비교할 수 있다. 훈련과 개발 자료는 서로 다른 시드로 수집하고 최종 평가 자료를 후보 선택에 사용하지 않는다. 구역별 개수를 맞추려면 `capture_onset_cases.py`에 `--balanced`를 붙여 12의 배수만큼 수집한다. 물리 엔진의 실제 통과 구역이 요청한 구역과 다르면 슛을 다시 생성한다. 이 옵션은 기존 균형 검증의 출발 위치 층화 규칙도 적용하므로 한 묶음이 60슛 미만이면 음의 Y 끝부분에서 출발하는 슛이 빠진다.

```bash
source_model="$out/final/warm.pt"
python3 tools/fit_direction.py --source "$source_model" --out "$out/exact/warm.pt" \
  --train "$out"/train/*.pt --dev "$out"/dev/*.pt
python3 tools/fit_direction.py --source "$source_model" --out "$out/partial/warm.pt" \
  --train "$out"/train/*.pt --dev "$out"/dev/*.pt --partial-credit
python3 tools/eval_zone_progress.py --data "$out/eval" --model base="$source_model" \
  --model exact="$out/exact/warm.pt" --model partial="$out/partial/warm.pt" --out "$out/zone_progress.json"
```

`first_exact`는 첫 지령이 정시에 정확한 구역으로 발행된 슛 비율이다. `first_within_one`은 정시 발행 중 정답 또는 옆 구역을 맞힌 슛을 전체 슛 수로 나눈다. `first_score`는 위 표대로 계산한 첫 스캔 평균 점수다. `third_plus_exact`는 세 번째 이후 실제 존재한 모든 스캔에 대한 정확한 구역 일치율이다. 같은 시드와 슛 번호로 만든 좌우 쌍은 신뢰구간을 계산할 때 함께 재표집한다. 모터 차단 여부는 이 비교에서 사용하지 않는다.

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

### 두 슛 감지 출력층 비교

`python3 tools/combine_motion_heads.py primary.pt alternate.pt combined.pt`는 센서 설정, 방향 예측부, 움직임 특징과 정규화 통계가 동일한 지도학습 체크포인트를 결합합니다. 두 출력층의 차이를 버퍼로 저장하고 이전 스캔과 현재 점군의 특징은 한 번만 계산합니다. 두 감지 점수 중 큰 값을 사용하므로 각 모델의 조기 반응도 함께 발생할 수 있습니다. 배포 전에 정지, 헛발질, 실제 슛 장면을 각각 처음부터 재생해 확인합니다. 원래 가중치 파일은 그대로 유지합니다.
