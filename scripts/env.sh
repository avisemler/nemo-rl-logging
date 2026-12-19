# Sourced by the scripts: NeMo's environment, this repository on the path, the private uv first.
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export PATH="$ROOT/.tools:$ROOT/third_party/nemo-rl/.venv/bin:$PATH"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
