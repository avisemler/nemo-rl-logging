"""The GPU test (tests/test_gpu_run.py) on a Modal H100, for machines whose GPU driver is too old for NeMo-RL v0.7.0's
CUDA 13 build.

    modal run scripts/modal_gpu_test.py          # ~30 min the first time (the 18 GB image is pulled), then ~15 min

The image is NVIDIA's own NeMo-RL v0.7.0 container (nvcr.io/nvidia/nemo-rl:v0.7.0: NeMo in /opt/nemo-rl, its
environment and the GPU workers' environments prebuilt), with this repository's patch applied to /opt/nemo-rl by
`git apply`, as setup.sh does to the submodule. The container's NeMo commit (19244a09, release branch r0.7.0) differs
from the v0.7.0 tag only in documentation and the version string. Both NeMo's main process and its workers import
nemo_rl from /opt/nemo-rl, so both run the patched code. Its prebuilt kernels target Hopper and Blackwell, hence H100.

This repository's code is mounted at /repo at run time, with /repo/third_party/nemo-rl pointing at /opt/nemo-rl, so
the test runs unchanged. The run folder (update log, NeMo logs, reconstruction.txt) is kept on the Modal volume
`nemo-update-log-runs`: `modal volume get nemo-update-log-runs <run> <local dir>`.
"""

import subprocess
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
PATCH = ROOT / "patches" / "nemo-rl-v0.7.0-update-log.patch"

image = (
    modal.Image.from_registry("nvcr.io/nvidia/nemo-rl:v0.7.0")
    .entrypoint([])
    .add_local_file(PATCH, "/tmp/update-log.patch", copy=True)
    .run_commands(
        "cd /opt/nemo-rl && git apply /tmp/update-log.patch && git status --short",
        "mkdir -p /repo/third_party && ln -s /opt/nemo-rl /repo/third_party/nemo-rl",
        "python -c 'import pytest' 2>/dev/null || uv pip install --python /opt/nemo_rl_venv/bin/python pytest",
    )
    .env({"HF_HOME": "/vol/hf", "PYTHONUNBUFFERED": "1", "PYTHONPATH": "/repo"})
    .add_local_dir(ROOT / "nemo_update_log", "/repo/nemo_update_log", ignore=["**/__pycache__"])
    .add_local_dir(ROOT / "tests", "/repo/tests", ignore=["**/__pycache__"])
    .add_local_dir(ROOT / "configs", "/repo/configs")
)
runs = modal.Volume.from_name("nemo-update-log-runs", create_if_missing=True)
hf = modal.Volume.from_name("nemo-update-log-hf", create_if_missing=True)
app = modal.App("nemo-update-log-gpu-test", image=image)


@app.function(gpu="H100", cpu=8, memory=65536, timeout=2 * 3600, volumes={"/repo/runs": runs, "/vol/hf": hf})
def gpu_test() -> int:
    subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], check=False)
    try:
        return subprocess.run(["python", "-m", "pytest", "-v", "-s", "-rA", "-p", "no:cacheprovider",
                               "tests/test_gpu_run.py", "tests/test_reconstruct_cpu.py"], cwd="/repo").returncode
    finally:
        runs.commit()
        hf.commit()


@app.local_entrypoint()
def main() -> None:
    code = gpu_test.remote()
    print(f"pytest exit code {code}")
    raise SystemExit(code)
