#!/usr/bin/env bash
# Install the Python environment for simulator-only P3 training.
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
unset PYTHONHOME PYTHONPATH
if [[ ! -x .venv/bin/python ]]; then
    python3 -m venv .venv
fi
py="$PWD/.venv/bin/python"
"$py" -I -c 'import sys
from pathlib import Path
if Path(sys.prefix).resolve() != Path(".venv").resolve() or sys.prefix == sys.base_prefix:
    sys.exit("독립 .venv 환경을 확인하세요.")'
"$py" -I -m pip install --disable-pip-version-check -r requirements-training.txt
"$py" -I -m pip check
"$py" -B -c 'import numpy, scipy, torch, yaml
from tools.train_live_p3 import train
print("P3 학습 환경 준비 완료", torch.__version__)'
