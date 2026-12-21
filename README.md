# nemo-update-log

A small patch to [NeMo-RL](https://github.com/NVIDIA-NeMo/RL) v0.7.0 that makes GRPO training write, at every update,
everything needed to recompute that update offline. It also includes a script that does the recomputation, and tests
showing that it reproduces NeMo's updates.

It is the barebones core of the `gradient_estimators` project: the data. Readout sets, behaviors, predicted changes,
selection/coupling and reports are left out; they can all be computed afterwards from this log.

## What gets logged

Set `grpo.update_log_dir: <dir>` in the NeMo config, or `++grpo.update_log_dir=<dir>` on the command line
(`++` because the key is not in NeMo's stock configs). Update N, the one that produces NeMo's checkpoint `step_N`, writes `<dir>/step_<N:06d>/`:

| file | written by | holds |
| --- | --- | --- |
| `batch.pt` | the main process, just before `policy.train` | every tensor of the training batch exactly as trained on: `input_ids`, `input_lengths`, `token_mask`, `sample_mask`, `advantages`, `prev_logprobs`, `generation_logprobs`, `reference_policy_logprobs`; each rollout's reward and GRPO group (`rewards`, `group_ids`); the loss config; the policy settings the update depends on (model, precision, batch sizes, LoRA, optimizer, clipping) |
| `worker.pt` | the policy workers, gathered to rank 0 | trainable weights before and after the update; the gradient before clipping; the AdamW state before the update; the optimizer hyperparameters and learning rate actually used; the clipping threshold and NeMo's gradient norm; the training sampling parameters |

For a LoRA run on a 0.6B model this is about 100 MB per update. Only trainable parameters are logged, so the patch is
meant for LoRA. With full fine-tuning it would write the whole model several times per update.

The patch (`patches/nemo-rl-v0.7.0-update-log.patch`, about 200 lines) adds `nemo_rl/utils/update_log.py` and makes
two small changes: in `grpo_train`, save the batch and tell the workers where to write; in the DTensor-V2 policy
worker's `train`, record weights, optimizer state and gradient around the optimizer step. With `update_log_dir`
unset, NeMo behaves exactly as before.

Refused when `update_log_dir` is set, with a message saying why:
- several optimizer steps per update (`policy.train_global_batch_size` must equal prompts x generations);
- async GRPO, dynamic sampling, and backends other than DTensor V2 (`policy.dtensor_cfg._v2: true`).

## Setup

You need Linux, git and curl. NeMo-RL needs uv 0.11; `setup.sh` installs it under `.tools/` without touching any other
uv you have.

```bash
git clone --recurse-submodules <this repository> && cd nemo-update-log
./setup.sh            # applies the patch, builds NeMo's environment (third_party/nemo-rl/.venv); 10-30 min
```

To train with logging, run NeMo as usual, from `third_party/nemo-rl` with its environment:

```bash
cd third_party/nemo-rl
uv run examples/run_grpo.py --config <your config> ++grpo.update_log_dir=/path/to/update_log
```

## Recomputing updates

```bash
source scripts/env.sh
python -m nemo_update_log.reconstruct /path/to/update_log --check
```

For each update, `nemo_update_log/reconstruct.py` starts from the logged weights and does three things:
1. **Gradient.** It loads the Hugging Face model, adds the LoRA weights, computes the batch's token log-probabilities,
   evaluates NeMo's `ClippedPGLossFn` with NeMo's normalizers and backpropagates. The result is compared with NeMo's
   gradient.
2. **Optimizer step.** It clips the logged gradient and takes a `torch.optim.AdamW` step from the logged state. The
   result is compared with the logged weights after the update, which checks the optimizer part on its own.
3. **Whole update.** It does the same from the recomputed gradient, which is the full reconstruction from data alone.

It also checks that each update starts where the previous one ended, and that NeMo's reported gradient norm is right.
`loss_gradient(..., rows=[i])` gives rollout i's part of the gradient. NeMo's loss is a sum over rollouts with
whole-batch normalizers, so these per-rollout gradients add up to the full gradient (checked in the CPU test).
The only part of NeMo it uses is the loss function, so the model forward, the log-probabilities, LoRA, the
backward pass, clipping and optimizer are all recomputed independently.

It works with models that NeMo runs through their Hugging Face implementation (e.g. Qwen3, OLMo-2). For
architectures where NeMo's Automodel uses its own implementation (Llama, Qwen2, ...), the parameter names may not
match; the script then says so. Setting `policy.dtensor_cfg.automodel_kwargs.force_hf: true` makes NeMo use the HF
implementation.

## Tests

```bash
./scripts/test_cpu.sh                  # no GPU: log format and reconstruction on a tiny model
modal run scripts/modal_gpu_test.py    # the real check on a Modal H100, ~15 min (both tests)
./scripts/test_gpu.sh                  # the same on your own GPU (driver >= 580)
```

NeMo-RL v0.7.0 is built for CUDA 13, which needs an NVIDIA driver of 580 or newer. `scripts/modal_gpu_test.py` runs the
tests in NVIDIA's own NeMo-RL v0.7.0 container (`nvcr.io/nvidia/nemo-rl:v0.7.0`) with the patch applied by `git apply`,
so it needs neither a local GPU nor `setup.sh`.

Result of the GPU test (2026-12-19, H100, float32), relative errors per update:

| update | gradient | AdamW step from NeMo's gradient | whole update from the log alone | gradient norm | starts where the last ended |
| --- | --- | --- | --- | --- | --- |
| 1 | 0 | 6e-8 | 6e-8 | 8e-8 | - |
| 2 | 1.5e-6 | 3.0e-6 | 1.2e-5 | 1e-7 | exactly |
| 3 | 1.4e-6 | 2.4e-6 | 9.5e-6 | 1e-7 | exactly |

- `tests/test_reconstruct_cpu.py`: a tiny random Qwen3 with LoRA takes three GRPO updates in a stand-in for NeMo's
  worker. The stand-in uses NeMo's loss and clipping, AdamW, and writes the log with the patched `update_log` module.
  The reconstruction must reproduce every update to float64 precision. It also checks that the comparison catches a
  corrupted batch.
- `tests/test_gpu_run.py`: a real NeMo-RL GRPO run (`configs/tiny_grpo_lora.yaml`: NeMo's smoke recipe, Qwen3-0.6B
  on GSM8K, LoRA, float32, 3 updates with a changing learning rate). Every update is then reconstructed and checked
  against `reconstruct.DEFAULT_TOLERANCES`. The run, its log and `reconstruction.txt` stay in `runs/gpu-test-<time>/`.

## Layout

```
patches/nemo-rl-v0.7.0-update-log.patch   the patch (apply to third_party/nemo-rl, pinned at v0.7.0)
third_party/nemo-rl                       NeMo-RL v0.7.0 (git submodule)
nemo_update_log/reconstruct.py            reading the log and recomputing updates
configs/tiny_grpo_lora.yaml               the GPU test's NeMo config
tests/                                    CPU and GPU tests
setup.sh, scripts/                        setup and test entry points
```

To change the patch, edit the files in `third_party/nemo-rl`, then regenerate it:
`cd third_party/nemo-rl && git add -N nemo_rl/utils/update_log.py && git diff > ../../patches/nemo-rl-v0.7.0-update-log.patch`.
