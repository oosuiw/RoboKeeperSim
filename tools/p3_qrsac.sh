#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")/.."
unit=robokeeper-p3-qrsac
py="${RKSIM_PYTHON:-$(command -v python3)}"
py=$(command -v "$py")
export RKSIM_RESULTS="${RKSIM_RESULTS:-$HOME/RoboKeeperSim_results}"
root="$RKSIM_RESULTS/experiments/학습"
bundle="${RKSIM_BUNDLE:-$root/p3_bundle}"
runs="$root/p3_live"
action="${1:-watch}"
if [[ "$action" == start ]]; then
    mkdir -p "$runs"
    exec 9>"$runs/start.lock"
    flock -n 9 || { echo '다른 시작 요청이 진행 중입니다.'; exit 1; }
    if systemctl --user is-active --quiet "$unit"; then
        echo '이미 학습 중입니다.'
        exit 0
    fi
    for f in "$bundle"/{observer.pt,gate.pt,policy.pt,manifest.json}; do
        [[ -s "$f" ]] || { echo "파일 확인 필요  $f"; exit 1; }
    done
    warm=()
    if [[ "${2:-}" == "--resume" ]]; then
        prior=$(realpath -e "$runs/latest/last.pt")
        warm=(--warm "$prior")
    elif [[ -n "${2:-}" ]]; then
        echo 'start [--resume]' >&2
        exit 2
    fi
    out=$("$py" -B -c "from rk_sim.result_paths import new_run; print(new_run('experiments/학습','p3_live'))")
    systemd-run --user --unit="$unit" --collect --working-directory="$PWD" \
        --setenv=OMP_NUM_THREADS=1 --setenv=MKL_NUM_THREADS=1 --setenv=OPENBLAS_NUM_THREADS=1 \
        --property="StandardOutput=append:$out/background.log" --property=StandardError=inherit \
        --property=TimeoutStopSec=90 --setenv="RKSIM_RESULTS=$RKSIM_RESULTS" --setenv="PYTHONPATH=$PWD${PYTHONPATH:+:$PYTHONPATH}" "$py" -B -u -m tools.train_live_p3 "$bundle" "$out" "${warm[@]}"
    ln -s "$out" "$runs/.latest.$$"
    mv -Tf "$runs/.latest.$$" "$runs/latest"
    echo "$out"
    exit 0
fi
if [[ "$action" == stop ]]; then
    exec systemctl --user stop "$unit.service"
fi
[[ -d "$runs/latest" ]] || { echo '아직 실행 기록이 없습니다.'; exit 1; }
out=$(realpath "$runs/latest")
case "$action" in
    watch|status)
        echo "$out"
        args=()
        if [[ "$action" == status ]] || ! systemctl --user is-active --quiet "$unit"; then
            systemctl --user is-active "$unit" || true
            args+=(--once)
        fi
        exec "$py" -B -m tools.train_monitor --p3 "$out" "${args[@]}" ;;
    log) exec tail -n 15 -F "$out/background.log" ;;
    *) echo 'start | watch | status | log | stop'; exit 2 ;;
esac
