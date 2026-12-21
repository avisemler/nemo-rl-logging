"""Builds docs/walkthrough.html: the repository explained block by block, with every code block read from the files
themselves (and the patch hunks from the patch file), so the page cannot drift from the code.

    python3 docs/build_walkthrough.py
"""

import ast
import html
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATCH = ROOT / "patches" / "nemo-rl-v0.7.0-update-log.patch"
UPDATE_LOG = ROOT / "third_party" / "nemo-rl" / "nemo_rl" / "utils" / "update_log.py"
RECONSTRUCT = ROOT / "nemo_update_log" / "reconstruct.py"
CPU_TEST = ROOT / "tests" / "test_reconstruct_cpu.py"
GPU_TEST = ROOT / "tests" / "test_gpu_run.py"


# Sources ----------------------------------------------------------------------------------------------------------
def hunks() -> list[tuple[str, str]]:
    """[(file, hunk text)] in patch order."""
    out, current = [], None
    for line in PATCH.read_text().splitlines():
        if line.startswith("diff --git"):
            current = line.split(" b/")[-1]
        elif line.startswith("@@"):
            out.append([current, [line]])
        elif out and not line.startswith(("---", "+++", "index ", "new file")):
            out[-1][1].append(line)
    return [(f, "\n".join(lines)) for f, lines in out]


HUNKS = hunks()


def py(path: Path, name: str) -> str:
    """The source of a top-level function, class or assignment in `path`, with the comment lines just above it."""
    text = path.read_text()
    lines = text.splitlines()
    for node in ast.parse(text).body:
        targets = getattr(node, "targets", [])
        names = [node.name] if hasattr(node, "name") else \
            [n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name)]
        if name in names:
            start = node.lineno - 1 - len(getattr(node, "decorator_list", []))
            while start > 0 and lines[start - 1].lstrip().startswith("#"):
                start -= 1
            return "\n".join(lines[start:node.end_lineno])
    raise KeyError(f"{name} not in {path}")


def lines_between(path: Path, first: str, last: str) -> str:
    """The lines from the one starting with `first` to the one starting with `last`, inclusive."""
    lines = path.read_text().splitlines()
    i = next(n for n, l in enumerate(lines) if l.startswith(first))
    j = next(n for n, l in enumerate(lines) if n >= i and l.startswith(last))
    return "\n".join(lines[i:j + 1])


def whole(path: str) -> str:
    return (ROOT / path).read_text().rstrip("\n")


# Rendering --------------------------------------------------------------------------------------------------------
def code(text: str, label: str, *, diff: bool = False) -> str:
    rows = []
    for line in text.splitlines():
        cls = ""
        if diff:
            cls = {"+": "add", "-": "del", "@": "at"}.get(line[:1], "")
        rows.append(f'<span class="{cls}">{html.escape(line) or " "}</span>' if cls else html.escape(line))
    return (f'<figure class="code"><figcaption><span>{html.escape(label)}</span>'
            f'<button type="button" class="copy">Copy</button></figcaption>'
            f'<pre><code>{chr(10).join(rows)}</code></pre></figure>')


def hunk(i: int, label: str | None = None) -> str:
    file, text = HUNKS[i]
    header = text.splitlines()[0]
    where = re.search(r"@@ [^@]+ @@ ?(.*)", header)
    return code(text, label or f"{file} — patch hunk {i + 1} of {len(HUNKS)}" +
                (f" (in {where.group(1).strip()})" if where and where.group(1).strip() else ""), diff=True)


def section(id_: str, title: str, body: str) -> str:
    return f'<section id="{id_}"><h2>{title}</h2>{body}</section>'


SECTIONS = []


def add(id_, nav, title, *parts):
    SECTIONS.append((id_, nav, section(id_, title, "".join(parts))))


# Content ----------------------------------------------------------------------------------------------------------
add("idea", "The idea", "What the repository does, in one paragraph",
    """<p>NeMo-RL's GRPO trainer takes one optimizer step per update: it samples rollouts, scores them, computes
    advantages, then calls <code>policy.train(train_data, loss_fn)</code>, which runs forward and backward passes on
    its GPU workers, clips the gradient and steps AdamW. Afterwards nothing of that step is kept except a jsonl of
    the batch and occasional checkpoints. This repository adds a switch, <code>grpo.update_log_dir</code>, that
    makes every update leave behind exactly what went into it and what came out, and a script that redoes each update
    from that record alone and compares. If the reconstruction matches, any later analysis (per-rollout gradients,
    projections onto behaviour directions, attributing the AdamW step) can be done offline from the log, with no
    need to touch NeMo again.</p>
    <p>There are three parts, read in this order below: <b>where the patch lives and how it gets applied</b>; <b>the
    patch</b> itself (three files of NeMo-RL: two small hooks and one new module); and <b>the reconstruction</b> and
    the <b>tests</b> that check it.</p>""")

add("apply", "Applying the patch", "Where the patch lives and how it gets applied",
    """<p>NeMo-RL is not copied into this repository. <code>third_party/nemo-rl</code> is a <b>git submodule</b>: the
    outer repository records only a pointer to one NeMo-RL commit, <code>81aa43dd</code>, which is the
    <code>v0.7.0</code> tag. Cloning with <code>--recurse-submodules</code> (or the first line of
    <code>setup.sh</code>) checks that commit out into <code>third_party/nemo-rl</code>.</p>
    <p>The patch is a plain <code>git diff</code> stored in <code>patches/nemo-rl-v0.7.0-update-log.patch</code>.
    <code>setup.sh</code> applies it with <code>git -C third_party/nemo-rl apply</code>, which changes the
    <b>working tree</b> of the submodule only: nothing is committed inside NeMo-RL, the outer repository still points
    at the untouched v0.7.0 commit, and <code>git status</code> in the outer repository shows the submodule as
    modified. Before applying, it asks git whether the patch is already applied (<code>apply --reverse
    --check</code> succeeds only then), so re-running setup is safe.</p>""",
    code(whole("setup.sh"), "setup.sh"),
    """<p>Why patching the working tree is enough: <code>uv sync</code> installs NeMo-RL into its environment
    <code>third_party/nemo-rl/.venv</code> as an <b>editable</b> package, so <code>import nemo_rl</code> reads the
    files in <code>third_party/nemo-rl/nemo_rl/</code> directly. NeMo's Ray workers run in further environments that
    NeMo builds on first use (<code>third_party/nemo-rl/venvs/</code>, by <code>uv sync --directory</code> on the
    same checkout, in <code>nemo_rl/utils/venvs.py</code>), so the GPU workers import the same patched files. There is
    no build step and no copy that could fall out of date.</p>
    <p>uv is pinned to 0.11 in a private <code>.tools/</code> directory because NeMo-RL v0.7.0's Ray integration
    does not work with the environment layout of newer uv. <code>scripts/env.sh</code> puts that uv and NeMo's
    Python first on the path and this repository on <code>PYTHONPATH</code>, so the tests and
    <code>reconstruct.py</code> run in NeMo's environment and can import both <code>nemo_rl</code> and
    <code>nemo_update_log</code>.</p>""",
    code(whole("scripts/env.sh"), "scripts/env.sh"),
    """<p>To change the patch, edit the files in <code>third_party/nemo-rl</code> and regenerate the patch file with
    <code>git diff</code> (the README gives the exact command; <code>git add -N</code> makes the new file
    <code>update_log.py</code> show up in the diff).</p>""")

add("driver", "Patch: grpo.py", "The patch, part 1: the training loop in grpo.py",
    """<p><code>nemo_rl/algorithms/grpo.py</code> holds <code>grpo_train</code>, NeMo's synchronous GRPO loop, which
    runs in the main (driver) process. The patch touches it in seven small places. First the import of the new
    module, and the config key, declared next to GRPO's other optional settings. When it is unset (the default),
    every hook below is skipped.</p>""",
    hunk(0), hunk(1),
    """<p>At the start of <code>grpo_train</code>, two setups are refused up front rather than producing a wrong log:
    a backend other than the DTensor V2 worker (the only worker that has the recording hooks), and dynamic
    sampling (which can drop and refill parts of a batch, so the bookkeeping of which rollouts were trained on gets
    harder).</p>""",
    hunk(2),
    """<p>The GRPO groups. NeMo computes advantages within groups of rollouts that share a prompt, identifying the
    prompt by its padded token ids (<code>prompt_ids_for_adv</code>) and grouping identical rows with
    <code>torch.unique(prompts, dim=0)</code> inside the advantage estimator. Right after the advantages are
    computed, and before NeMo deletes that tensor, the patch asks the same <code>torch.unique</code> for the inverse
    index: one integer per rollout, equal for rollouts of the same group. This runs whether or not logging is on;
    it is one cheap call.</p>""",
    hunk(3),
    """<p>The main hook, around the call that does the update. Just before <code>policy.train</code>:</p>
    <ol><li><code>step_dir</code> names the update's directory. <code>total_steps</code> counts finished updates, so
    the update in progress is number <code>total_steps + 1</code>, the same number NeMo gives the checkpoint it
    produces (<code>step_N</code>) and the batch file it logs (<code>train_data_step{N}.jsonl</code>).</li>
    <li><code>save_batch</code> writes the batch exactly as it is about to be trained on, plus rewards and group
    ids.</li>
    <li><code>policy.run_all_workers_single_data("set_update_log_dir", directory=...)</code> calls a method by name
    on every GPU worker (a Ray actor); it is the same mechanism NeMo provides for worker extensions. It tells the
    workers where the next <code>train()</code> should write.</li></ol>
    <p>Right after <code>policy.train</code> returns, the workers are told to stop recording, so nothing else that
    calls <code>train()</code> (e.g. an evaluation pass) writes a log.</p>""",
    hunk(4), hunk(5),
    """<p>Finally, the asynchronous GRPO loop (a separate function that trains on rollouts sampled with older
    weights) refuses the key outright: its batches mix policies, and the hooks above are not in it.</p>""",
    hunk(6))

add("worker", "Patch: the worker", "The patch, part 2: the GPU worker's train()",
    """<p><code>nemo_rl/models/policy/workers/dtensor_policy_worker_v2.py</code> is the policy worker: one Ray actor
    per GPU, holding a shard of the model under PyTorch FSDP2 (parameters are <code>DTensor</code>s, each rank
    holding a slice). Its <code>train()</code> does one update as follows: move the batch to the GPU; for each
    "global batch" (one optimizer step), zero the gradients, run forward and backward over the microbatches with
    NeMo's loss, clip the gradient norm, step the optimizer; finally step the learning-rate scheduler. The patch
    adds three hooks around that, plus a setter.</p>""",
    hunk(7),
    """<p>After the batch is on the GPU and before the loop starts, a <code>WorkerRecorder</code> is created if the
    driver set a directory and this is a real training call (<code>eval_mode</code> computes losses without
    updating). Creating it records the weights and optimizer state <b>before</b> the update. It also checks that the
    update is a single optimizer step (<code>num_global_batches == 1</code>): if NeMo split the batch into several
    steps, one logged gradient would not describe the update.</p>""",
    hunk(8),
    """<p>After the backward passes and before <code>scale_grads_and_clip_grad_norm</code> rescales them, the raw
    gradient is recorded. After <code>optimizer.step()</code>, the new weights, and the gradient norm NeMo
    computed, are recorded and written.</p>""",
    hunk(9), hunk(10),
    """<p>The setter the driver calls. It only stores the directory; <code>train()</code> reads it with
    <code>getattr(..., None)</code>, so a worker that was never told stays silent.</p>""",
    hunk(11))

add("module", "Patch: update_log.py", "The patch, part 3: nemo_rl/utils/update_log.py, what gets written",
    """<p>The one new file of the patch. Everything about the log's contents and format is here, so the hooks above
    stay a few lines each. Its docstring is the specification of the log:</p>""",
    code(lines_between(UPDATE_LOG, '"""Logs, for every', '"""'), "update_log.py — module docstring"),
    """<p>Constants and naming. <code>FORMAT_VERSION</code> goes into every record so a reader can tell formats
    apart if the log ever changes. Directories are <code>step_000001/</code>, zero-padded so they sort.</p>""",
    code("\n".join([py(UPDATE_LOG, "BATCH_FILE"), py(UPDATE_LOG, "WORKER_FILE"), py(UPDATE_LOG, "FORMAT_VERSION"),
                    "", py(UPDATE_LOG, "step_dir"), "", py(UPDATE_LOG, "_plain")]), "update_log.py — naming"),
    """<p><code>_plain</code> turns a config section into plain JSON-able values (anything else becomes its string),
    so the record can be loaded without NeMo's config classes.</p>
    <h3>The driver's half: <code>save_batch</code></h3>
    <p>Called in the main process. It copies every tensor field of <code>train_data</code> to CPU
    (<code>input_ids</code>, <code>input_lengths</code>, <code>token_mask</code>, <code>sample_mask</code>,
    <code>advantages</code>, <code>prev_logprobs</code>, <code>generation_logprobs</code>,
    <code>reference_policy_logprobs</code>, and whatever else NeMo put there), notes the names of non-tensor fields,
    and stores the rewards, group ids, the full loss config, and the policy settings the update depends on: model
    name and precision (to rebuild the model), micro-batch size, clipping threshold, optimizer config, sampling
    parameters and the LoRA config (rank, alpha, dropout).</p>""",
    code(py(UPDATE_LOG, "save_batch"), "update_log.py — save_batch"),
    """<h3>The worker's half: gathering sharded tensors</h3>
    <p>On a worker, each parameter, gradient and optimizer moment is a <code>DTensor</code>: a slice per GPU.
    <code>full_tensor()</code> reassembles the whole tensor, and it is a <b>collective</b> operation: every rank must
    call it at the same point, or the job hangs. That is why the recorder gathers on every rank and only rank 0
    writes the file. Everything is converted to float32 on CPU.</p>""",
    code(py(UPDATE_LOG, "_full"), "update_log.py — _full"),
    """<p>Only parameters with <code>requires_grad</code> are logged: with LoRA, that is the adapter matrices, named
    like <code>model.layers.0.self_attn.q_proj.lora_A.weight</code>. The base model is frozen and never changes, so
    it is not logged (the reconstruction reloads it from Hugging Face). Gradients must exist for every trainable
    parameter at the moment they are read. The optimizer state is read from <code>optimizer.state</code>, keyed by
    parameter; it is empty before the first step, which is how the reconstruction knows to start AdamW fresh.</p>""",
    code("\n\n\n".join(py(UPDATE_LOG, n) for n in ("trainable", "gather_weights", "gather_gradients",
                                                   "gather_optimizer_state")), "update_log.py — gathering"),
    """<p>The optimizer's hyperparameters (learning rate as currently set by the scheduler, betas, eps, weight decay,
    and flags) come from its parameter group, together with its class name. Several groups with different settings
    are refused, since the reconstruction applies one set.</p>""",
    code(py(UPDATE_LOG, "optimizer_hyperparameters"), "update_log.py — optimizer_hyperparameters"),
    """<h3>WorkerRecorder: one update's record</h3>
    <p>The three moments of one update, matching the three hooks in <code>train()</code>: construction (weights and
    optimizer state before, hyperparameters, clipping threshold, sampling parameters), <code>before_clipping</code>
    (the raw gradient) and <code>after_step</code> (NeMo's gradient norm, the weights after, then rank 0 writes
    <code>worker.pt</code>).</p>""",
    code(py(UPDATE_LOG, "WorkerRecorder"), "update_log.py — WorkerRecorder"))

add("reconstruct", "Reconstruction", "Redoing an update from the log: nemo_update_log/reconstruct.py",
    """<p>This file is not part of the patch; it lives in this repository and runs in NeMo's Python environment. It
    uses NeMo for one thing only, the loss function, because the loss is the definition of what is being optimized.
    Everything else (the model forward, the token log-probabilities, LoRA, the backward pass, clipping, AdamW) is recomputed with plain PyTorch and Hugging Face, independently of NeMo's
    training code. The docstring says what is compared:</p>""",
    code(lines_between(RECONSTRUCT, '"""Recomputes', '"""'), "reconstruct.py — module docstring"),
    """<p>Constants. The tolerances are relative errors above which <code>--check</code> fails; they assume a
    float32 run. "chain" is an exact match.</p>""",
    code("\n".join([py(RECONSTRUCT, "BATCH_FILE"), py(RECONSTRUCT, "_STEP"), py(RECONSTRUCT, "_LORA"), "",
                    py(RECONSTRUCT, "DEFAULT_TOLERANCES")]), "reconstruct.py — constants"),
    """<h3>Reading the log</h3>""",
    code(py(RECONSTRUCT, "steps") + "\n\n\n" + py(RECONSTRUCT, "load_step"), "reconstruct.py — reading"),
    """<h3>Rebuilding the model</h3>
    <p>NeMo's LoRA (from its Automodel library) computes <code>y = base(x) + (alpha / rank) · B(A(x))</code> with no
    dropout. <code>LoRALinear</code> is that, written out: it wraps the original frozen <code>nn.Linear</code> and
    holds A and B as parameters.</p>""",
    code(py(RECONSTRUCT, "LoRALinear"), "reconstruct.py — LoRALinear"),
    """<p><code>load_model</code> loads the base model from Hugging Face in the precision of the run, with any config
    overrides NeMo applied, and freezes it. <code>attach_lora</code> reads the logged parameter names, finds the
    linear layer each pair belongs to (<code>...q_proj.lora_A.weight</code> belongs to <code>...q_proj</code>) and
    swaps that layer for a <code>LoRALinear</code>. This only works when NeMo used the Hugging Face implementation of
    the architecture, so the module names agree; if a name points at something that is not a linear layer, it stops
    and says so. <code>set_lora</code> loads a given update's starting weights into the adapters.</p>""",
    code("\n\n\n".join(py(RECONSTRUCT, n) for n in ("load_model", "attach_lora", "set_lora")),
         "reconstruct.py — model"),
    """<h3>1. The gradient</h3>
    <p>This mirrors one global batch of NeMo's <code>train()</code>. The normalizers are computed exactly as NeMo's
    <code>process_global_batch</code> does, over the whole batch: the number of valid samples and of valid loss
    tokens. Then, microbatch by microbatch: a forward pass with the inputs NeMo uses for unpacked batches (an all-ones
    attention mask, positions 0..T-1), temperature scaling of the logits if sampling used a temperature,
    the log-probability of each sampled token (log-softmax, then pick the token; position k predicts token k+1), NeMo's
    <code>ClippedPGLossFn</code>, backward. Because the loss is normalized by whole-batch counts, gradients of
    microbatches simply add up.</p>
    <p>The same fact gives per-rollout gradients: the loss is a sum of one term per rollout, so with
    <code>rows=[i]</code> the function keeps the whole-batch normalizers but evaluates only rollout i, and the
    per-rollout gradients add up to the full one.</p>""",
    code(py(RECONSTRUCT, "loss_gradient"), "reconstruct.py — loss_gradient"),
    """<h3>2. The optimizer step</h3>
    <p>Given a gradient, redo what <code>train()</code> does after the backward pass: clip to the logged threshold
    (with <code>torch.nn.utils.clip_grad_norm_</code>, which also returns the norm before clipping), then one
    <code>torch.optim.AdamW</code> step from the logged state with the logged hyperparameters. It works in float32,
    like NeMo: one update changes each weight by only about 1e-5, so NeMo's rounding of the new weights to float32
    is itself about 1e-4 of the update where weights are large, and a float64 replay would miss it.</p>""",
    code(py(RECONSTRUCT, "_ADAMW_ARGS") + "\n\n\n" + py(RECONSTRUCT, "optimizer_step"),
         "reconstruct.py — optimizer_step"),
    """<h3>Comparing</h3>
    <p>All comparisons are on the whole trainable vector, flattened. Relative error is
    ‖got − want‖ / ‖want‖. For the step, the comparison is on the <b>change</b> in weights (after − before), not on
    the weights themselves: weights are large and their change tiny, so comparing weights would hide errors in the
    step.</p>""",
    code("\n\n\n".join(py(RECONSTRUCT, n) for n in ("_flat", "relative_error", "cosine")),
         "reconstruct.py — comparisons"),
    """<p><code>StepResult</code> holds one update's numbers; <code>failures</code> lists those above their
    tolerance. <code>reconstruct_step</code> runs everything for one update: the recomputed gradient against NeMo's;
    AdamW from NeMo's own gradient against NeMo's step (does the optimizer part match on its own?); AdamW from the
    recomputed gradient against NeMo's step (the whole update from data alone); the gradient norm; and the "chain":
    this update must start exactly where the previous one ended.</p>""",
    code(py(RECONSTRUCT, "StepResult") + "\n\n\n" + py(RECONSTRUCT, "reconstruct_step"),
         "reconstruct.py — one update"),
    """<p>The loop over updates loads the model once, and the command-line entry point prints a table and, with
    <code>--check</code>, exits non-zero if anything is out of tolerance.</p>""",
    code("\n\n\n".join(py(RECONSTRUCT, n) for n in ("reconstruct", "format_table", "main")),
         "reconstruct.py — running"))

add("cpu-test", "CPU test", "Test 1: the CPU test, tests/test_reconstruct_cpu.py",
    """<p>Seconds, no GPU, no Ray. It checks that the log format and the reconstruction fit together, on a tiny
    random Qwen3 model. A stand-in for NeMo's worker takes three updates and writes its log with the patched
    <code>update_log</code> module, the same functions the real worker calls. The stand-in is deliberately written
    differently from <code>reconstruct.py</code> so they do not share a mistake: LoRA comes from forward hooks,
    log-probabilities are computed by hand, and AdamW runs in float32. What it cannot show is that the stand-in
    behaves like NeMo's real worker; that is the GPU test's job.</p>""",
    code(lines_between(CPU_TEST, '"""CPU check', '"""'), "test_reconstruct_cpu.py — docstring"),
    """<p>The tiny model and its LoRA. <code>add_lora</code> attaches <code>lora_A</code> and <code>lora_B</code> as
    child modules of each projection, so their parameter names are exactly Automodel's
    (<code>...q_proj.lora_A.weight</code>), and adds their contribution through a forward hook. B starts non-zero so
    that A gets a gradient too.</p>""",
    code("\n\n\n".join(py(CPU_TEST, n) for n in ("tiny_model", "add_lora", "token_logprobs")),
         "test_reconstruct_cpu.py — model"),
    """<p>A batch shaped like NeMo's: prompts of different lengths, responses of different lengths with padding, one
    masked-out sample, one zero advantage, previous log-probs equal to the current ones (as NeMo recomputes them),
    and reference log-probs perturbed enough that the KL term and the clipping are active.</p>""",
    code(py(CPU_TEST, "make_batch"), "test_reconstruct_cpu.py — make_batch"),
    """<p>One update in the stand-in, with the recorder's three calls in the same places as in the patched worker:
    construct, backward over two microbatches, <code>before_clipping</code>, clip, step,
    <code>after_step</code>.</p>""",
    code(py(CPU_TEST, "stand_in_update"), "test_reconstruct_cpu.py — stand_in_update"),
    """<p>The fixture runs three updates (the first from an empty optimizer state) with a small clipping threshold so
    clipping is active, and the stock loss config from NeMo's GRPO recipe, which has a KL penalty.</p>""",
    code(py(CPU_TEST, "logged_run"), "test_reconstruct_cpu.py — the logged run"),
    """<p>The tests: the log has every field; every update reconstructs to about float64 precision; per-rollout
    gradients add up to the full gradient; and the comparison has teeth: flipping the advantages of one update
    breaks its gradient check, while the optimizer-only check, which uses NeMo's logged gradient, still passes.</p>""",
    code("\n\n\n".join(py(CPU_TEST, n) for n in ("test_log_has_every_update", "test_reconstructs_every_update",
                                                 "test_rollout_gradients_add_up", "test_detects_a_wrong_batch")),
         "test_reconstruct_cpu.py — tests"))

add("gpu-test", "GPU test", "Test 2: the GPU test, a real NeMo run",
    """<p>The real check. It runs NeMo-RL's own GRPO entry point (<code>examples/run_grpo.py</code>) with the patched
    NeMo, on one GPU, for three updates, then reconstructs every update and holds it to the float32 tolerances. The
    run's config starts from NeMo's smoke-test recipe and says what it changes and why.</p>""",
    code(whole("configs/tiny_grpo_lora.yaml"), "configs/tiny_grpo_lora.yaml"),
    code(whole("tests/test_gpu_run.py"), "tests/test_gpu_run.py"),
    """<p>Two ways to run it: on your own GPU, or on a rented H100 in NVIDIA's NeMo-RL container, for machines
    whose driver is too old for NeMo's CUDA 13 build.</p>""",
    code(whole("scripts/test_gpu.sh"), "scripts/test_gpu.sh"),
    code(whole("scripts/modal_gpu_test.py"), "scripts/modal_gpu_test.py"),
    code(whole("scripts/test_cpu.sh"), "scripts/test_cpu.sh"))

add("limits", "Limits", "What it does not do, and what is not yet verified",
    """<ul>
    <li><b>Tested on one setup.</b> Both tests pass on NeMo-RL v0.7.0 (NVIDIA's container plus the patch), one
    H100, Qwen3-0.6B with LoRA, float32, three updates: the gradient reconstructs to about 1.5e-6 relative error and
    the whole update to about 1e-5. bfloat16 runs, several GPUs and other models are untested.</li>
    <li><b>LoRA only, in practice.</b> Only trainable parameters are logged. Full fine-tuning would log the whole
    model several times per update.</li>
    <li><b>One optimizer step per update</b>, synchronous GRPO, no dynamic sampling, the DTensor V2 worker: anything
    else is refused with a message.</li>
    <li><b>Hugging Face model implementations.</b> NeMo's Automodel has its own implementations of some
    architectures (Llama, Qwen2, ...), with different module names; the reconstruction then stops. Qwen3 dense and
    OLMo-2 use Hugging Face's.</li>
    <li><b>Needs a recent GPU driver.</b> NeMo-RL v0.7.0 is built for CUDA 13 (driver 580 or newer); the GPU test
    runs on Modal in NVIDIA's container for that reason.</li>
    <li><b>NeMo v0.7.0 only.</b> v0.8.0 renames the worker and the config section and moves configs to pydantic; the
    port is mechanical.</li>
    </ul>""")


# Page -------------------------------------------------------------------------------------------------------------
FLOW = """<svg viewBox="0 0 960 300" role="img" aria-label="One GRPO update: the driver saves batch.pt, the GPU workers save worker.pt, and reconstruct.py recomputes the update from both and compares">
<defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="currentColor"/></marker></defs>
<g class="box"><rect x="10" y="20" width="270" height="110" rx="10"/><text x="28" y="50" class="t">grpo_train (driver)</text>
<text x="28" y="76">sample, score, advantages</text><text x="28" y="98">save_batch → batch.pt</text><text x="28" y="120">policy.train(...)</text></g>
<g class="box"><rect x="10" y="170" width="270" height="115" rx="10"/><text x="28" y="200" class="t">worker train() (each GPU)</text>
<text x="28" y="226">record weights, Adam state</text><text x="28" y="248">backward → record gradient</text><text x="28" y="270">clip, step → record weights</text></g>
<g class="log"><rect x="360" y="70" width="230" height="160" rx="10"/><text x="378" y="102" class="t">update_log/step_N/</text>
<text x="378" y="134">batch.pt</text><text x="378" y="160">worker.pt</text><text x="378" y="200" class="s">one folder per update</text></g>
<g class="box"><rect x="670" y="40" width="280" height="220" rx="10"/><text x="688" y="70" class="t">reconstruct.py</text>
<text x="688" y="104">1  gradient ≟ logged gradient</text><text x="688" y="138">2  AdamW(logged grad) ≟ step</text><text x="688" y="172">3  AdamW(our grad) ≟ step</text><text x="688" y="206">chain, gradient norm</text><text x="688" y="240" class="s">plain PyTorch + NeMo's loss</text></g>
<path d="M145 130V170" marker-end="url(#ar)"/><path d="M280 85H355" marker-end="url(#ar)"/><path d="M280 228C320 228 320 190 355 190" marker-end="url(#ar)"/><path d="M590 150H665" marker-end="url(#ar)"/>
</svg>"""

CSS = """:root{color-scheme:light dark;--bg:light-dark(#fff,#0d0e18);--ink:light-dark(#14110f,#e8e8f0);--soft:light-dark(#5b5f6b,#a4a8b8);--acc:light-dark(#1d2bd8,#8f99ff);--code:light-dark(#f3f4f8,#161828);--rule:light-dark(#dcdde3,#2a2d40);--add:light-dark(#e3f6e8,#12301c);--del:light-dark(#fbe6e6,#3a1618)}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:16.5px/1.6 Inter,system-ui,sans-serif;overflow-x:clip}
main,header,nav{max-width:1000px;margin:0 auto;padding:0 max(16px,4vw)}
header{padding-top:40px}
h1,h2,h3{font-family:Spectral,Georgia,serif;font-weight:500;line-height:1.1}
h1{font-size:clamp(34px,5vw,50px);margin:0 0 12px}
h2{font-size:clamp(26px,3.4vw,34px);margin:56px 0 14px;padding-top:24px;border-top:1px solid var(--rule)}
h3{font-size:22px;margin:30px 0 8px}
p,li{max-width:70ch}
.lede{font-size:18px;color:var(--soft);max-width:62ch}
a{color:var(--acc)}
code{font:0.9em/1.5 "JetBrains Mono",ui-monospace,monospace;overflow-wrap:anywhere}
p code,li code{background:var(--code);padding:1px 5px;border-radius:4px}
figure.code{margin:16px 0 22px;border:1px solid var(--rule);border-radius:8px;background:var(--code)}
figcaption{display:flex;justify-content:space-between;align-items:center;gap:12px;padding:6px 10px 6px 14px;border-bottom:1px solid var(--rule);font-size:13.5px;color:var(--soft)}
.copy{font:inherit;font-size:13.5px;color:var(--acc);background:none;border:1px solid var(--rule);border-radius:6px;min-height:34px;padding:0 12px;cursor:pointer}
.copy:focus-visible{outline:2px solid var(--acc)}
pre{margin:0;padding:12px 14px;overflow-x:auto;font-size:13.5px}
pre code{overflow-wrap:normal;white-space:pre}
pre .add{background:var(--add);display:inline-block;min-width:100%}
pre .del{background:var(--del);display:inline-block;min-width:100%}
pre .at{color:var(--acc)}
nav{position:sticky;top:0;background:var(--bg);border-bottom:1px solid var(--rule);z-index:2}
.scroll{display:flex;gap:18px;overflow-x:auto;padding:12px 0;font-size:14.5px;white-space:nowrap}
.scroll a{flex:none;text-decoration:none}
@media(max-width:900px){nav{position:static}}
.flow{margin:28px 0 8px;color:var(--ink)}
.flow svg{width:100%;height:auto;display:block}
.flow rect{fill:var(--code);stroke:var(--rule);stroke-width:1.5}
.flow .log rect{fill:var(--acc);stroke:none}
.flow .log text{fill:var(--bg)}
.flow text{fill:var(--ink);font:15px Inter,system-ui,sans-serif}
.flow .t{font:600 16px Inter,system-ui,sans-serif}
.flow .s{fill:var(--soft);font-size:13.5px}
.flow .log .s{fill:var(--bg);opacity:.85}
.flow path{stroke:var(--acc);stroke-width:2;fill:none;color:var(--acc)}
footer{max-width:1000px;margin:64px auto 40px;padding:0 max(16px,4vw);color:var(--soft);font-size:14px}
html{scroll-padding-top:72px}"""

SCRIPT = """{
for (const b of document.querySelectorAll('.copy')) b.addEventListener('click', async () => {
  const text = b.closest('figure').querySelector('code').innerText;
  try { await navigator.clipboard.writeText(text); b.textContent = 'Copied'; }
  catch { b.textContent = 'Select and copy'; }
  setTimeout(() => (b.textContent = 'Copy'), 1500);
});
}"""


def page() -> str:
    nav = "".join(f'<a href="#{i}">{n}</a>' for i, n, _ in SECTIONS)
    body = "".join(s for _, _, s in SECTIONS)
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>NeMo-RL update log walkthrough</title>
<meta name="claude:search" content="A block-by-block walkthrough of a small repository that patches NeMo-RL so every GRPO update logs what is needed to recompute it, and a script that reconstructs those updates. Each section shows the real code, patch hunks as coloured diffs, with an explanation in reading order. Like an annotated code review or literate-programming tour.">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600&family=JetBrains+Mono&family=Spectral:wght@500&display=swap" rel="stylesheet">
<style>{CSS}</style></head><body>
<header><h1>NeMo-RL update log, block by block</h1>
<p class="lede">How a small patch (about 60 lines in two NeMo files, plus one new 165-line module) makes NeMo-RL's GRPO trainer record every update, how that patch gets into
NeMo, and how the record is used to redo each update offline. Every code block below is read from the repository
files, and the patch hunks from the patch file itself.</p>
<div class="flow">{FLOW}</div></header>
<nav><div class="scroll">{nav}</div></nav>
<main>{body}</main>
<footer>Generated by docs/build_walkthrough.py from the working tree of the repository.</footer>
<script>{SCRIPT}</script></body></html>
"""


if __name__ == "__main__":
    out = ROOT / "docs" / "walkthrough.html"
    out.write_text(page(), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size // 1024} KB), {len(HUNKS)} patch hunks, {len(SECTIONS)} sections")
