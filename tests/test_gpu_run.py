"""The real check: a 3-update NeMo-RL GRPO run (configs/tiny_grpo_lora.yaml) on one GPU with the patched NeMo, then
every logged update is reconstructed from the log alone and compared with what NeMo did. Skipped without a GPU.

    sbatch scripts/test_gpu.sbatch          # about 15 minutes on one L40, most of it NeMo starting up

Set NEMO_UPDATE_LOG_RUN to an existing run directory to only redo the reconstruction.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from nemo_update_log import reconstruct

ROOT = Path(__file__).resolve().parents[1]
NEMO = ROOT / "third_party" / "nemo-rl"
CONFIG = ROOT / "configs" / "tiny_grpo_lora.yaml"
STEPS = 3

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.fixture(scope="module")
def run_dir() -> Path:
    if os.environ.get("NEMO_UPDATE_LOG_RUN"):
        return Path(os.environ["NEMO_UPDATE_LOG_RUN"])
    out = ROOT / "runs" / f"gpu-test-{os.environ.get('SLURM_JOB_ID', os.getpid())}"
    out.mkdir(parents=True)
    command = [sys.executable, "examples/run_grpo.py", "--config", str(CONFIG),
               f"grpo.update_log_dir={out / 'update_log'}", f"logger.log_dir={out / 'logs'}"]
    print(" ".join(command), flush=True)
    subprocess.run(command, cwd=NEMO, check=True)
    return out


def test_every_update_is_logged(run_dir):
    assert reconstruct.steps(run_dir / "update_log") == list(range(1, STEPS + 1))


def test_updates_reconstruct(run_dir):
    results = reconstruct.reconstruct(run_dir / "update_log", device="cuda")
    table = reconstruct.format_table(results)
    print(table)
    (run_dir / "reconstruction.txt").write_text(table + "\n")
    failures = [f"step {r.step}: {f}" for r in results for f in r.failures(reconstruct.DEFAULT_TOLERANCES)]
    assert not failures, "\n".join([table, *failures])
