#!/usr/bin/env bash
# Companion to the installed AppImage. No Python/ROS environment needed on the host.
set -euo pipefail
dir="$(dirname "$(readlink -f "$0")")"
app="${RKSIM_APPIMAGE:-$dir/RoboKeeperSim-0.4.7-x86_64.AppImage}"
unit=robokeeper-continuous
export RKSIM_RESULTS="${RKSIM_RESULTS:-$HOME/RoboKeeperSim_results}"
out="$RKSIM_RESULTS/continuous_v7"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
# Use the updated read-only dashboard on a source installation.
# The portable distribution still works with the bundled Python runtime.
monitor() {
    local viewer="$dir/RoboKeeperSim/tools/train_monitor.py"
    if [[ -r "$viewer" ]] && command -v python3 >/dev/null; then
        exec python3 -I -B "$viewer" "$@"
    fi
    exec "$app" --appimage-extract-and-run --monitor "$@"
}
action="${1:-gui}"
# Use the same dashboard for the active simulator trainer. PPO controls stay intact.
if [[ "$action" = watch || "$action" = ui || "$action" = status ]] &&
   [[ -x "$dir/RoboKeeperSim_QRSAC.sh" ]] &&
   systemctl --user is-active --quiet robokeeper-p3-qrsac &&
   ! systemctl --user is-active --quiet "$unit"; then
    exec "$dir/RoboKeeperSim_QRSAC.sh" "${action/ui/watch}"
fi
if [ "$#" -gt 0 ]; then shift; fi
case "$action" in
  start|background)
    mkdir -p "$out"
    # Keep the job in the user's service manager when this terminal closes.
    if ! flock -n "$out/training.lock" true; then
      echo '이미 학습 중입니다. 실행 중인 학습을 먼저 저장하고 종료하세요.' >&2
      exit 1
    fi
    if systemctl --user is-active --quiet "$unit.service"; then
      echo '이미 학습 서비스가 실행 중입니다.' >&2
      exit 1
    fi
    rm -f "$out/stop.request"
    systemd-run --user --unit="$unit" --collect \
      --setenv="RKSIM_STOP_FILE=$out/stop.request" \
      --setenv="RKSIM_MPS=${RKSIM_MPS:-1}" --setenv="RKSIM_RESULTS=$RKSIM_RESULTS" --setenv=OPENBLAS_NUM_THREADS=1 --setenv=OMP_NUM_THREADS=1 \
      --property="StandardOutput=append:$out/background.log" --property=StandardError=inherit \
      --property=TimeoutStopSec=90 --description='RoboKeeperSim continuous policy training' \
      "$app" --appimage-extract-and-run --headless-train --holdout-on-convergence "$@"
    if [[ -t 1 && "${RKSIM_WATCH:-1}" = 1 ]]; then
      monitor
    fi ;;
  stop)
    # Stopping the whole cgroup at once kills MPS before its CUDA clients.
    # Let the trainer save, close its workers and quit its private daemon first.
    if ! systemctl --user is-active --quiet "$unit.service"; then exit 0; fi
    job=$(systemctl --user show --value -p InvocationID "$unit.service")
    if [[ -d "$out" ]]; then
      touch "$out/stop.request"
      for ((i=0; i<90; i++)); do
        if [[ $(systemctl --user show --value -p InvocationID "$unit.service") != "$job" ]]; then exit 0; fi
        sleep 1
      done
    fi
    if [[ $(systemctl --user show --value -p InvocationID "$unit.service") == "$job" ]]; then
      exec systemctl --user stop "$unit.service"
    fi ;;
  status)
    systemctl --user is-active "$unit.service" || true
    if [ -e "$out/summary.md" ]; then cat "$out/summary.md"; fi ;;
  watch|ui) monitor "$@" ;;
  log) exec tail -n 12 -F "$out/background.log" ;;
  stationary) exec "$app" --appimage-extract-and-run --headless-eval --stationary --out "$out/stationary.json" "$@" ;;
  holdout) exec "$app" --appimage-extract-and-run --headless-eval --heldout "$@" ;;
  --menu|menu) exec "$app" --appimage-extract-and-run "$@" ;;
  --eval-p2|--eval-early|--eval-continuous|eval) exec "$app" --appimage-extract-and-run --eval-continuous "$@" ;;
  --train-p2|--train-early|--train-continuous|gui) exec "$app" --appimage-extract-and-run --train-continuous "$@" ;;
  train) exec "$app" --appimage-extract-and-run --headless-train --holdout-on-convergence "$@" ;;
  *) echo 'gui | eval | stationary | holdout | train | start | watch | status | log | stop | menu' >&2; exit 2 ;;
esac
