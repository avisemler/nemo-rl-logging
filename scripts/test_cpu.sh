#!/usr/bin/env bash
# The CPU test: log format and reconstruction on a tiny model (seconds; fine on a login node).
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$ROOT" && python -m pytest -q tests/test_reconstruct_cpu.py "$@"
