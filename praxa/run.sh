#!/usr/bin/env bash
# Force-aware ultrasound teleoperation demo on the PandaPhantom scene.
#
#   praxa/run.sh sweep       the stock scripted sweep, with the force printed, displayed and logged
#   praxa/run.sh teleop      you steer with the keyboard; the controller holds the target force
#   praxa/run.sh demo        a scripted scan with nobody driving
#   praxa/run.sh selftest    a scripted scan that also trips the hard cap, then grades the log
#   praxa/run.sh stress      scripted sweeps at 8 N and 10 N, graded
#   praxa/run.sh show <mode> print the command instead of running it
#   praxa/run.sh check <csv> grade the log of a selftest or stress run again
#   praxa/run.sh test        run the CPU tests
#   praxa/run.sh --help      every option
#
# To watch in the browser, prefix a run with LIVESTREAM=2. See praxa/NOTES.md.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="$ROOT/arena/.venv/bin/python"
if [ ! -x "$PYTHON" ]; then
  echo "praxa/run.sh: $PYTHON is missing; run ./setup.sh first (see praxa/NOTES.md)" >&2
  exit 2
fi
cd "$ROOT"

if [ "${1:-}" = test ]; then
  shift
  exec env -u VIRTUAL_ENV "$PYTHON" -m pytest praxa/tests -q -p no:cacheprovider "$@"
fi
exec env -u VIRTUAL_ENV "$PYTHON" "$ROOT/praxa/launch.py" "$@"
