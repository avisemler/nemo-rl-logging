#!/usr/bin/env bash
# The GPU test (tests/test_gpu_run.py): a real 3-update NeMo-RL GRPO run on one GPU, then its reconstruction, followed
# by the CPU test. About 15 minutes, most of it NeMo starting up. Needs an NVIDIA driver >= 580 (CUDA 13); without
# one, use scripts/modal_gpu_test.py. On a cluster, wrap this in your scheduler (e.g. srun --gres=gpu:1).
set -euo pipefail
source "$(dirname "$0")/env.sh"
cd "$ROOT" && PYTHONUNBUFFERED=1 python -m pytest -s -q tests/test_gpu_run.py tests/test_reconstruct_cpu.py "$@"
