#!/usr/bin/env bash
set -euo pipefail

XR1_ROOT="${XR1_ROOT:-/data/hep/panhe/xr1_posttrain}"
PYTHON="${PYTHON:-$XR1_ROOT/.venv/bin/python}"

cd "$XR1_ROOT"
[[ -x "$PYTHON" ]] || { echo "Missing Python: $PYTHON" >&2; exit 2; }
PYTHONPATH="$XR1_ROOT${PYTHONPATH:+:$PYTHONPATH}" \
  "$PYTHON" -m pytest -q \
  tests/test_phase21_sampler.py \
  tests/test_phase21_distributed_loss.py \
  tests/test_phase21_teleop_split.py
