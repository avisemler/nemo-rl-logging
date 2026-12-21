"""Recomputes logged NeMo-RL GRPO updates and compares them with what NeMo did.

    python -m nemo_update_log.reconstruct <update_log_dir> [--steps 1 2] [--device cuda]

Run it in NeMo-RL's Python environment (third_party/nemo-rl/.venv): it uses NeMo's loss function, nothing else of NeMo.

For each logged update (see nemo_rl/utils/update_log.py in the patched NeMo-RL), from the weights before the update:
1. gradient: load the Hugging Face model, put the logged LoRA weights on its linear layers, compute the token
   log-probabilities of the logged batch, evaluate NeMo's `ClippedPGLossFn` with NeMo's normalizers, backpropagate.
   Compared with the gradient NeMo logged before clipping.
2. optimizer step: clip and apply `torch.optim.AdamW` from the logged optimizer state, to the logged gradient.
   Compared with the logged weights after the update (checks the optimizer part on its own).
3. whole update: the same step from the recomputed gradient. Compared with the logged weights after the update.
Also checked: each update starts from the weights the previous one ended at, and the gradient norm NeMo reported.

Only what the logged runs use is supported: LoRA on linear layers, AdamW, a single optimizer step per update,
no sequence packing semantics are needed (each row is evaluated on its own, as NeMo's padded batches are).
"""

import argparse
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

BATCH_FILE, WORKER_FILE = "batch.pt", "worker.pt"
_STEP = re.compile(r"^step_(\d+)$")
_LORA = re.compile(r"^(?P<module>.+)\.lora_(?P<which>[AB])\.weight$")

# Relative errors above which `--check` fails. The defaults suit a float32 run; bfloat16 runs need looser ones.
DEFAULT_TOLERANCES = {"gradient": 1e-3, "optimizer_step": 1e-5, "whole_update": 1e-3, "chain": 0.0, "grad_norm": 1e-4}


# Reading the log --------------------------------------------------------------------------------------------------
def steps(log_dir: Path) -> list[int]:
    found = sorted(int(m.group(1)) for p in Path(log_dir).iterdir() if (m := _STEP.match(p.name)))
    if not found:
        raise FileNotFoundError(f"no step_<N> directories in {log_dir}")
    return found


def load_step(log_dir: Path, step: int) -> tuple[dict, dict]:
    directory = Path(log_dir) / f"step_{step:06d}"
    batch = torch.load(directory / BATCH_FILE, map_location="cpu", weights_only=False)
    worker = torch.load(directory / WORKER_FILE, map_location="cpu", weights_only=False)
    return batch, worker


# The model with LoRA ----------------------------------------------------------------------------------------------
class LoRALinear(torch.nn.Module):
    """y = base(x) + scale * B(A(x)), the LoRA NeMo's Automodel uses (scale = alpha / rank, no dropout)."""

    def __init__(self, base: torch.nn.Linear, a: torch.Tensor, b: torch.Tensor, scale: float) -> None:
        super().__init__()
        self.base = base
        self.lora_A = torch.nn.Parameter(a.clone())
        self.lora_B = torch.nn.Parameter(b.clone())
        self.scale = scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lora = torch.nn.functional.linear(torch.nn.functional.linear(x.to(self.lora_A.dtype), self.lora_A), self.lora_B)
        return self.base(x) + (self.scale * lora).to(x.dtype)


def load_model(policy: dict, *, device: str, dtype: torch.dtype | None = None) -> torch.nn.Module:
    from transformers import AutoConfig, AutoModelForCausalLM

    dtype = dtype or getattr(torch, policy["precision"])
    config = AutoConfig.from_pretrained(policy["model_name"])
    for key, value in (policy.get("hf_config_overrides") or {}).items():
        setattr(config, key, value)
    model = AutoModelForCausalLM.from_pretrained(policy["model_name"], config=config, torch_dtype=dtype,
                                                 attn_implementation="sdpa")
    model.requires_grad_(False)
    return model.to(device).eval()


def attach_lora(model: torch.nn.Module, weights: dict[str, torch.Tensor], lora_cfg: dict) -> dict[str, torch.nn.Parameter]:
    """Replace each linear layer named in `weights` by a LoRALinear holding those weights. Returns the LoRA
    parameters under the logged names. Every logged weight must be a LoRA weight of a linear layer."""
    if lora_cfg.get("dropout", 0.0):
        raise NotImplementedError("LoRA dropout makes the gradient random; the log cannot reproduce it")
    scale = lora_cfg["alpha"] / lora_cfg["dim"]
    modules: dict[str, dict[str, torch.Tensor]] = {}
    for name, value in weights.items():
        match = _LORA.match(name)
        if match is None:
            raise NotImplementedError(f"{name}: only LoRA weights are supported")
        modules.setdefault(match["module"], {})[match["which"]] = value
    params = {}
    device = next(model.parameters()).device
    for path, pair in modules.items():
        parent_path, _, child = path.rpartition(".")
        parent = model.get_submodule(parent_path)
        base = getattr(parent, child)
        if not isinstance(base, torch.nn.Linear):
            raise TypeError(f"{path} is a {type(base).__name__}, not a linear layer: does NeMo use its own model "
                            "implementation for this architecture? (try policy.dtensor_cfg.automodel_kwargs.force_hf)")
        lora = LoRALinear(base, pair["A"].to(device), pair["B"].to(device), scale)
        setattr(parent, child, lora)
        params[f"{path}.lora_A.weight"] = lora.lora_A
        params[f"{path}.lora_B.weight"] = lora.lora_B
    return params


def set_lora(params: dict[str, torch.nn.Parameter], weights: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for name, p in params.items():
            p.copy_(weights[name])


# 1. the gradient --------------------------------------------------------------------------------------------------
def loss_gradient(model: torch.nn.Module, params: dict[str, torch.nn.Parameter], batch: dict, worker: dict, *,
                  rows: list[int] | None = None, micro_batch_size: int | None = None) -> dict[str, torch.Tensor]:
    """The gradient of NeMo's loss on the logged batch, at the model's current LoRA weights, float32 on CPU.

    With `rows`, only those rollouts' part of the loss: the loss is a sum over rollouts with whole-batch normalizers,
    so the per-rollout gradients (`rows=[i]` for each i) add up to the full gradient."""
    from nemo_rl.algorithms.loss.loss_functions import ClippedPGLossConfig, ClippedPGLossFn
    from nemo_rl.distributed.batched_data_dict import BatchedDataDict

    device = next(model.parameters()).device
    loss_fn = ClippedPGLossFn(ClippedPGLossConfig(**batch["loss_fn"]))
    sampling = worker.get("sampling_params") or {}
    if sampling.get("top_k") not in (None, -1) or sampling.get("top_p", 1.0) != 1.0:
        raise NotImplementedError("top-k / top-p sampling: the training log-probabilities would need NeMo's filtering")
    temperature = sampling.get("temperature", 1.0)
    data = {key: value.to(device) for key, value in batch["data"].items()}
    # NeMo's normalizers for one global batch (nemo_rl/models/automodel/data.py: process_global_batch)
    global_valid_seqs = data["sample_mask"].sum()
    global_valid_toks = (data["token_mask"][:, 1:] * data["sample_mask"].unsqueeze(-1)).sum()
    if rows is not None:
        data = {key: value[rows] for key, value in data.items()}

    size = micro_batch_size or batch["policy"]["train_micro_batch_size"]
    for p in params.values():
        p.grad = None
    for start in range(0, data["input_ids"].shape[0], size):
        micro = BatchedDataDict({key: value[start:start + size] for key, value in data.items()})
        input_ids = micro["input_ids"]
        positions = torch.arange(input_ids.shape[1], device=device).expand_as(input_ids)
        logits = model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), position_ids=positions,
                       use_cache=False).logits
        logits = logits[:, :-1].float() / temperature  # NeMo scales by the temperature before the loss
        logprobs = logits.log_softmax(-1).gather(-1, input_ids[:, 1:, None])[..., 0]  # position k predicts token k+1
        loss, _ = loss_fn(next_token_logprobs=logprobs, data=micro, global_valid_seqs=global_valid_seqs,
                          global_valid_toks=global_valid_toks)
        loss.backward()  # the loss is already normalized by whole-batch counts: microbatch gradients add up
    return {name: p.grad.detach().float().cpu().clone() for name, p in params.items()}


# 2. the optimizer step --------------------------------------------------------------------------------------------
_ADAMW_ARGS = ("lr", "betas", "eps", "weight_decay", "amsgrad", "maximize")


def optimizer_step(weights: dict[str, torch.Tensor], state: dict[str, dict], gradient: dict[str, torch.Tensor],
                   hyper: dict, max_grad_norm: float | None) -> tuple[dict[str, torch.Tensor], float]:
    """Clip `gradient` to `max_grad_norm` (as torch.nn.utils.clip_grad_norm_) and take one AdamW step from
    `weights` with optimizer state `state` (empty for the first step). Returns (new weights, norm before clipping).

    Computed in the logged weights' own dtype (float32), as NeMo's optimizer does. That matters: an update is about
    1e-5 per weight, so NeMo rounding the new weights to float32 already changes the update by about 1e-4 relative
    where the weights are large (LoRA's A matrices); a float64 step would not reproduce that rounding."""
    if hyper["class"].rsplit(".", 1)[-1] != "AdamW":
        raise NotImplementedError(f"optimizer {hyper['class']}: only AdamW is supported")
    names = list(weights)
    params = [torch.nn.Parameter(weights[n].clone()) for n in names]
    for p, n in zip(params, names, strict=True):
        p.grad = gradient[n].to(p.dtype).clone()
    norm = float(torch.nn.utils.clip_grad_norm_(params, max_grad_norm if max_grad_norm is not None else math.inf))
    kwargs = {key: hyper[key] for key in _ADAMW_ARGS if key in hyper}
    kwargs["betas"] = tuple(kwargs.get("betas", (0.9, 0.999)))
    optimizer = torch.optim.AdamW(params, **kwargs)
    for p, n in zip(params, names, strict=True):
        if state[n]:
            optimizer.state[p] = {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in state[n].items()}
    optimizer.step()
    return {n: p.detach() for n, p in zip(names, params, strict=True)}, norm


# Comparing --------------------------------------------------------------------------------------------------------
def _flat(tensors: dict[str, torch.Tensor], names) -> torch.Tensor:
    return torch.cat([tensors[n].double().reshape(-1) for n in names])


def relative_error(got: torch.Tensor, want: torch.Tensor) -> float:
    return float((got - want).norm() / want.norm().clamp_min(1e-30))


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(a @ b / (a.norm() * b.norm()).clamp_min(1e-30))


@dataclass
class StepResult:
    step: int
    gradient: float  # relative error, recomputed vs logged gradient
    gradient_cosine: float
    optimizer_step: float  # relative error of the update (after - before), AdamW from the logged gradient
    whole_update: float  # relative error of the update, AdamW from the recomputed gradient
    whole_update_cosine: float
    grad_norm: float  # relative error, norm of the logged gradient vs NeMo's reported norm
    chain: float | None  # max |weights_before(step) - weights_after(step - 1)|, None for the first logged step

    def failures(self, tolerances: dict[str, float]) -> list[str]:
        out = [f"{key} {getattr(self, key):.2e} > {limit:.0e}" for key, limit in tolerances.items()
               if getattr(self, key) is not None and getattr(self, key) > limit]
        return out


def reconstruct_step(model, params, batch: dict, worker: dict, *, previous_after: dict | None = None) -> StepResult:
    names = list(worker["weights_before"])
    before, after = worker["weights_before"], worker["weights_after"]
    set_lora(params, before)
    gradient = loss_gradient(model, params, batch, worker)
    max_norm = worker["max_grad_norm"]
    from_logged, logged_norm = optimizer_step(before, worker["optimizer_state_before"], worker["gradient"],
                                              worker["optimizer"], max_norm)
    from_recomputed, _ = optimizer_step(before, worker["optimizer_state_before"], gradient, worker["optimizer"], max_norm)
    delta = _flat(after, names) - _flat(before, names)
    chain = None
    if previous_after is not None:
        chain = max(float((before[n] - previous_after[n]).abs().max()) for n in names)
    return StepResult(
        step=batch["step"],
        gradient=relative_error(_flat(gradient, names), _flat(worker["gradient"], names)),
        gradient_cosine=cosine(_flat(gradient, names), _flat(worker["gradient"], names)),
        optimizer_step=relative_error(_flat(from_logged, names) - _flat(before, names), delta),
        whole_update=relative_error(_flat(from_recomputed, names) - _flat(before, names), delta),
        whole_update_cosine=cosine(_flat(from_recomputed, names) - _flat(before, names), delta),
        grad_norm=abs(logged_norm - worker["grad_norm"]) / max(worker["grad_norm"], 1e-30),
        chain=chain,
    )


def reconstruct(log_dir: Path, *, step_numbers: list[int] | None = None, device: str = "cpu",
                dtype: torch.dtype | None = None) -> list[StepResult]:
    step_numbers = step_numbers or steps(log_dir)
    model = params = None
    results, previous = [], None
    for step in step_numbers:
        batch, worker = load_step(log_dir, step)
        if model is None:
            model = load_model(batch["policy"], device=device, dtype=dtype)
            params = attach_lora(model, worker["weights_before"], batch["policy"]["lora_cfg"])
        results.append(reconstruct_step(model, params, batch, worker, previous_after=previous))
        previous = worker["weights_after"] if step + 1 in step_numbers else None
    return results


def format_table(results: list[StepResult]) -> str:
    lines = ["step  gradient (rel err, cos)   AdamW from logged grad   whole update (rel err, cos)   grad norm   chain"]
    for r in results:
        chain = "-" if r.chain is None else f"{r.chain:.1e}"
        lines.append(f"{r.step:>4}  {r.gradient:9.2e} {r.gradient_cosine:.8f}   {r.optimizer_step:12.2e}"
                     f"            {r.whole_update:9.2e} {r.whole_update_cosine:.8f}      {r.grad_norm:8.1e}   {chain}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("log_dir", type=Path)
    parser.add_argument("--steps", type=int, nargs="*")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--check", action="store_true", help="exit 1 if any error exceeds the float32 tolerances")
    args = parser.parse_args(argv)
    results = reconstruct(args.log_dir, step_numbers=args.steps, device=args.device)
    print(format_table(results))
    if args.check:
        failures = [f"step {r.step}: {f}" for r in results for f in r.failures(DEFAULT_TOLERANCES)]
        print("\n".join(failures) if failures else "all updates reconstructed within tolerance")
        return 1 if failures else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
