#!/bin/bash
#SBATCH --job-name=nul-gpu-test
#SBATCH --partition=compute
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=logs/gpu-test-%j.out
# The GPU test (tests/test_gpu_run.py): a real 3-update NeMo-RL GRPO run, then its reconstruction. Submit from the
# repository root: sbatch scripts/test_gpu.sbatch
set -euo pipefail
nvidia-smi -L
cd "$SLURM_SUBMIT_DIR"
source scripts/env.sh
# /ephemeral is node-local and was full on the compute node (2026-12-19); NFS caches are slower but reliable.
CACHE=${NUL_CACHE:-$HOME/.cache/nemo-update-log}
export HF_HOME=$CACHE/hf HF_DATASETS_CACHE=$CACHE/hf-datasets UV_CACHE_DIR=$CACHE/uv
export PYTHONUNBUFFERED=1
mkdir -p "$HF_HOME" "$HF_DATASETS_CACHE" "$UV_CACHE_DIR"
python -m pytest -s -q tests/test_gpu_run.py tests/test_reconstruct_cpu.py "$@"
