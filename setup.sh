#!/usr/bin/env bash
# One-time setup (safe to re-run): NeMo-RL v0.7.0 with the update-log patch applied, and NeMo's Python environment.
#   ./setup.sh
# Then: ./scripts/test_cpu.sh (seconds), and sbatch scripts/test_gpu.sbatch (a real 3-update GRPO run, ~15 min).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd)
NEMO=$ROOT/third_party/nemo-rl
PATCH=$ROOT/patches/nemo-rl-v0.7.0-update-log.patch
UV_VERSION=0.11.18  # NeMo-RL v0.7.0's Ray integration does not work with the environment layout of uv >= 0.12

git -C "$ROOT" submodule update --init third_party/nemo-rl
git -C "$NEMO" submodule update --init --recursive --depth 1
if git -C "$NEMO" apply --reverse --check "$PATCH" 2>/dev/null; then
  echo ">> patch already applied"
else
  git -C "$NEMO" apply "$PATCH"
  echo ">> applied $(basename "$PATCH")"
fi

if ! "$ROOT/.tools/uv" --version 2>/dev/null | grep -q "^uv 0\.11\."; then
  curl -LsSf "https://astral.sh/uv/$UV_VERSION/install.sh" | env UV_INSTALL_DIR="$ROOT/.tools" UV_NO_MODIFY_PATH=1 sh
fi
export PATH="$ROOT/.tools:$PATH"
cd "$NEMO"
uv venv --allow-existing           # Python from NeMo's .python-version
uv sync --locked --group test       # NeMo's base environment plus pytest; the GPU workers' environments are
                                    # built by NeMo itself on first use (under third_party/nemo-rl/venvs)
echo ">> ready: $NEMO/.venv"
