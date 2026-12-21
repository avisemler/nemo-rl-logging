"""CPU check of the log format and the reconstruction, without GPUs or Ray (seconds).

A tiny random Qwen3 model with LoRA takes two GRPO updates in a stand-in for NeMo's policy worker: NeMo's own loss
function and normalizers, gradient clipping, AdamW. The stand-in writes its log with the patched NeMo-RL's
`nemo_rl.utils.update_log` (the same code the real worker calls), and `reconstruct` must reproduce every update.
The stand-in is written independently of `reconstruct` (LoRA by forward hooks, log-probabilities by hand) so the two
do not share mistakes. That this stand-in matches NeMo's real worker is what tests/test_gpu_run.py checks.
"""

import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from nemo_update_log import reconstruct

NEMO = Path(__file__).resolve().parents[1] / "third_party" / "nemo-rl"
STOCK = NEMO / "examples" / "configs" / "grpo_math_1B.yaml"
RANK, ALPHA = 4, 16
ROWS, WIDTH, MICRO = 6, 12, 4  # two microbatches, the second one short


def tiny_model(directory: Path) -> str:
    from transformers import AutoModelForCausalLM, Qwen3Config

    torch.manual_seed(0)
    config = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=64,
                         tie_word_embeddings=False)
    AutoModelForCausalLM.from_config(config, torch_dtype=torch.float32).save_pretrained(directory)
    return str(directory)


def add_lora(model: torch.nn.Module) -> None:
    """Automodel-style parameter names (`<linear>.lora_A.weight`), applied through a forward hook."""
    targets = [(name, m) for name, m in model.named_modules()
               if isinstance(m, torch.nn.Linear) and name.endswith("_proj")]
    for _, linear in targets:
        linear.lora_A = torch.nn.Linear(linear.in_features, RANK, bias=False)
        linear.lora_B = torch.nn.Linear(RANK, linear.out_features, bias=False)
        torch.nn.init.normal_(linear.lora_B.weight, std=0.05)  # nonzero, so lora_A gets a gradient too
        linear.register_forward_hook(lambda m, args, out: out + (ALPHA / RANK) * m.lora_B(m.lora_A(args[0])))
    model.requires_grad_(False)
    for _, linear in targets:
        linear.lora_A.weight.requires_grad_(True)
        linear.lora_B.weight.requires_grad_(True)


def token_logprobs(model, input_ids) -> torch.Tensor:
    logits = model(input_ids=input_ids).logits
    picked = logits.log_softmax(-1)[:, :-1].gather(-1, input_ids[:, 1:, None])[..., 0]
    return torch.cat([torch.zeros(input_ids.shape[0], 1), picked], dim=1)  # NeMo's layout: 0 at position 0


def make_batch(model, generator) -> dict:
    input_ids = torch.randint(0, 64, (ROWS, WIDTH), generator=generator)
    lengths = torch.tensor([12, 10, 9, 12, 7, 11])
    prompt = torch.tensor([3, 4, 3, 5, 2, 4])
    positions = torch.arange(WIDTH)
    token_mask = ((positions >= prompt[:, None]) & (positions < lengths[:, None])).float()
    advantages = torch.tensor([1.2, -0.8, 0.0, 0.5, -1.1, 0.3])[:, None].expand(ROWS, WIDTH).clone()
    with torch.no_grad():
        current = token_logprobs(model, input_ids)
    noise = lambda scale: scale * torch.randn(current.shape, generator=generator)  # noqa: E731
    return {
        "input_ids": input_ids, "input_lengths": lengths, "token_mask": token_mask,
        "sample_mask": torch.tensor([1.0, 1, 1, 1, 0, 1]),  # one masked sample
        "advantages": advantages,
        "prev_logprobs": current,  # NeMo recomputes these at the current weights
        "generation_logprobs": current + noise(0.05),
        "reference_policy_logprobs": current + noise(0.3),
    }


def stand_in_update(model, optimizer, train_data: dict, loss_fn, master_config, log_dir: Path, step: int) -> None:
    from nemo_rl.distributed.batched_data_dict import BatchedDataDict
    from nemo_rl.utils import update_log

    directory = update_log.step_dir(log_dir, step)
    update_log.save_batch(directory, BatchedDataDict(train_data), step=step, rewards=torch.rand(ROWS),
                          group_ids=torch.tensor([0, 0, 0, 1, 1, 1]), master_config=master_config)
    recorder = update_log.WorkerRecorder(str(directory), model=model, optimizer=optimizer, num_global_batches=1,
                                         max_grad_norm=master_config.policy["max_grad_norm"],
                                         sampling_params=SimpleNamespace(temperature=1.0, top_p=1.0, top_k=None))
    seqs = train_data["sample_mask"].sum()
    toks = (train_data["token_mask"][:, 1:] * train_data["sample_mask"][:, None]).sum()
    optimizer.zero_grad()
    for start in range(0, ROWS, MICRO):
        micro = BatchedDataDict({k: v[start:start + MICRO] for k, v in train_data.items()})
        loss, _ = loss_fn(next_token_logprobs=token_logprobs(model, micro["input_ids"])[:, 1:], data=micro,
                          global_valid_seqs=seqs, global_valid_toks=toks)
        loss.backward()
    recorder.before_clipping()
    trainable = [p for p in model.parameters() if p.requires_grad]
    grad_norm = torch.nn.utils.clip_grad_norm_(trainable, master_config.policy["max_grad_norm"])
    optimizer.step()
    recorder.after_step(grad_norm)


@pytest.fixture(scope="module")
def logged_run(tmp_path_factory) -> Path:
    from nemo_rl.algorithms.loss.loss_functions import ClippedPGLossConfig, ClippedPGLossFn
    from transformers import AutoModelForCausalLM

    root = tmp_path_factory.mktemp("run")
    model_dir = tiny_model(root / "model")
    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float32, attn_implementation="sdpa")
    add_lora(model)
    loss_config = yaml.safe_load(STOCK.read_text())["loss_fn"]
    assert loss_config["reference_policy_kl_penalty"] > 0
    loss_fn = ClippedPGLossFn(ClippedPGLossConfig(**loss_config))
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2,
                                  weight_decay=0.01, betas=(0.9, 0.999), eps=1e-8)
    master_config = SimpleNamespace(
        loss_fn=loss_config,
        policy={"model_name": model_dir, "precision": "float32", "train_global_batch_size": ROWS,
                "train_micro_batch_size": MICRO, "max_grad_norm": 0.05,  # small: clipping is active
                "optimizer": {"name": "torch.optim.AdamW"}, "generation": {"temperature": 1.0},
                "dtensor_cfg": {"lora_cfg": {"dim": RANK, "alpha": ALPHA, "dropout": 0.0}}},
    )
    generator = torch.Generator().manual_seed(1)
    log_dir = root / "update_log"
    for step in (1, 2, 3):  # step 1 starts from an empty optimizer state, 2 and 3 from a running one
        stand_in_update(model, optimizer, make_batch(model, generator), loss_fn, master_config, log_dir, step)
    return log_dir


def test_log_has_every_update(logged_run):
    assert reconstruct.steps(logged_run) == [1, 2, 3]
    batch, worker = reconstruct.load_step(logged_run, 2)
    assert set(batch["data"]) >= {"input_ids", "token_mask", "sample_mask", "advantages", "prev_logprobs",
                                  "generation_logprobs", "reference_policy_logprobs"}
    assert batch["rewards"].shape == batch["group_ids"].shape == (ROWS,)
    assert worker["optimizer_state_before"] and all(worker["optimizer_state_before"].values())
    assert set(worker["weights_before"]) == set(worker["gradient"]) == set(worker["weights_after"])
    assert all(name.endswith((".lora_A.weight", ".lora_B.weight")) for name in worker["weights_before"])
    first = reconstruct.load_step(logged_run, 1)[1]
    assert not any(first["optimizer_state_before"].values())  # fresh optimizer before the first update


def test_reconstructs_every_update(logged_run):
    results = reconstruct.reconstruct(logged_run)
    print(reconstruct.format_table(results))
    tolerances = {"gradient": 1e-5, "optimizer_step": 1e-5, "whole_update": 1e-4, "chain": 0.0, "grad_norm": 1e-5}
    for result in results:
        assert result.failures(tolerances) == [], result
        assert result.grad_norm is not None and not math.isnan(result.whole_update)
    assert [r.chain for r in results] == [None, 0.0, 0.0]


def test_rollout_gradients_add_up(logged_run):
    batch, worker = reconstruct.load_step(logged_run, 2)
    model = reconstruct.load_model(batch["policy"], device="cpu")
    params = reconstruct.attach_lora(model, worker["weights_before"], batch["policy"]["lora_cfg"])
    full = reconstruct.loss_gradient(model, params, batch, worker)
    rollouts = [reconstruct.loss_gradient(model, params, batch, worker, rows=[i]) for i in range(ROWS)]
    names = list(full)
    summed = {name: sum(g[name] for g in rollouts) for name in names}
    assert reconstruct.relative_error(reconstruct._flat(summed, names), reconstruct._flat(full, names)) < 1e-6


def test_detects_a_wrong_batch(logged_run, tmp_path):
    """The comparison has teeth: flipping the advantages of one update must break its reconstruction."""
    import shutil

    copy = tmp_path / "update_log"
    shutil.copytree(logged_run, copy)
    path = copy / "step_000002" / "batch.pt"
    batch = torch.load(path, weights_only=False)
    batch["data"]["advantages"] = -batch["data"]["advantages"]
    torch.save(batch, path)
    result = reconstruct.reconstruct(copy, step_numbers=[2])[0]
    assert result.gradient > 0.5 and result.optimizer_step < 1e-5
