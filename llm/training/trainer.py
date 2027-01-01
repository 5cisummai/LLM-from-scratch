"""Single-device pretraining with restartable optimizer steps."""
import json
import math
import random
import subprocess
import time
from dataclasses import asdict, replace

import torch
from torch.utils.tensorboard import SummaryWriter

from llm.data.shards import TokenShards
from llm.model import LanguageModel, ModelConfig
from llm.model.model import prediction_loss
from llm.tokenizer import VOCAB_SIZE, get_tokenizer


def learning_rate(step, steps, warmup, peak):
    """One-based update index. Linear warmup, cosine decay to 10%."""
    if step <= warmup:
        return peak * step / warmup
    start = max(1, warmup)
    progress = (step - start) / max(1, steps - start)
    return peak * (0.55 + 0.45 * math.cos(math.pi * progress))


def resolve(args, config):
    if args.warmup_steps is None:
        args.warmup_steps = args.steps // 20
    for name in ("steps", "batch_size", "grad_accum", "eval_batches", "log_every",
                 "save_every", "eval_every", "lr", "clip"):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be positive and finite")
    if args.eval_batch_size is not None and args.eval_batch_size < 1:
        raise ValueError("eval-batch-size must be positive")
    if not 0 <= args.warmup_steps < args.steps:
        raise ValueError("warmup-steps must be between 0 and steps - 1")
    if not 0 <= args.weight_decay < math.inf or args.sample_tokens < 0:
        raise ValueError("Invalid weight decay or sample length")
    if args.stop_after is not None and not 1 <= args.stop_after <= args.steps:
        raise ValueError("stop-after must be within the schedule")
    if not 2 <= args.seq_len <= config.max_seq_len or config.vocab_size != VOCAB_SIZE:
        raise ValueError("Check sequence length and model vocabulary")
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable. Select a GPU runtime or use --device cpu")
    if args.precision == "auto":
        args.precision = "fp32" if args.device == "cpu" else (
            "bf16" if torch.cuda.is_bf16_supported() else "fp16")
    if args.precision == "fp16" and args.device != "cuda":
        raise ValueError("FP16 training requires CUDA")
    if args.precision == "bf16" and args.device == "cuda" and not torch.cuda.is_bf16_supported():
        raise ValueError("Use --precision fp16 on this GPU")
    if config.backend == "fla" and (args.device != "cuda" or args.precision == "fp32"):
        raise ValueError("FLA requires CUDA mixed precision")


def autocast(args):
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    return torch.autocast(args.device, dtype=dtype[args.precision], enabled=args.precision != "fp32")


SAMPLE_PROMPTS = (
    "The history of mathematics",
    "After the rain stopped, Maya opened the window and",
    "A box has 12 red marbles and twice as many blue marbles. How many marbles are in the box?\nSolution:",
    "Nora is older than Sam, and Sam is older than Lee. Who is youngest?\nAnswer:",
)


@torch.inference_mode()
def generate(model, args, prompt):
    tokenizer = get_tokenizer()
    limit = model.config.max_seq_len
    ids = tokenizer.encode(prompt, bos=True, eos=False)[:limit]
    x = torch.tensor([ids], device=args.device)
    cache = None
    with autocast(args):
        for _ in range(min(args.sample_tokens, limit - len(ids))):
            result = model(x, cache=cache, use_cache=True)
            cache = result.cache
            x = result.logits[:, -1].argmax(-1, keepdim=True)
            token = x.item()
            if token == tokenizer.eos_id:
                break
            ids.append(token)
    return tokenizer.decode(ids[1:])


def validation_loss(model, x):
    # Perplexity measures next-token prediction alone, excluding MTP.
    return prediction_loss(model(x).logits, x, 1)


@torch.inference_mode()
def evaluate(model, data, args, writer, step, loss_fn=validation_loss):
    model.eval()
    generator = torch.Generator().manual_seed(args.seed)
    r = model.config.recurrence
    totals = {i: 0.0 for i in range(1, r.max_iterations + 1)} if r else {}
    total = 0.0
    examples = 0
    for _ in range(args.eval_batches):
        remaining = args.batch_size
        while remaining:
            size = min(remaining, args.eval_batch_size or args.batch_size)
            x = data.batch(size, generator, args.device, validation=True)
            with autocast(args):
                batch_loss = loss_fn(model, x).item()
                for i in totals:
                    value = batch_loss if i == r.num_iterations else prediction_loss(
                        model(x, num_iterations=i).logits, x, 1).item()
                    if not math.isfinite(value):
                        raise FloatingPointError(f"Nonfinite validation loss at depth {i}")
                    totals[i] += value * size
            total += batch_loss * size
            examples += size
            remaining -= size
    loss = total / examples
    if not math.isfinite(loss):
        raise FloatingPointError("Nonfinite validation loss")
    ppl = math.exp(loss) if loss < 710 else math.inf
    for i, subtotal in totals.items():
        writer.add_scalar(f"val/loss_iterations_{i}", subtotal / examples, step)
    writer.add_scalar("val/loss", loss, step)
    writer.add_scalar("val/perplexity", ppl, step)
    print(f"validation {step}: loss {loss:.4f}, perplexity {ppl:.2f}", flush=True)
    if args.sample_tokens:
        index = max(0, step // args.eval_every - 1) % len(SAMPLE_PROMPTS)
        prompt = args.prompt if args.prompt is not None else SAMPLE_PROMPTS[index]
        sample = generate(model, args, prompt)
        print(f"sample: {sample!r}", flush=True)
        writer.add_text("generation", sample, step)
    model.train()


def update(model, optimizer, scaler, data, args, step):
    schedule = getattr(args, "schedule", None)
    if schedule:
        progress = (step - schedule["start_step"]) / (schedule["end_step"] - schedule["start_step"])
        lr = schedule["end_lr"] + (schedule["start_lr"] - schedule["end_lr"]) * (1 + math.cos(math.pi * progress)) / 2
    else:
        lr = learning_rate(step, args.steps, args.warmup_steps, args.lr)
    for group in optimizer.param_groups:
        group["lr"] = lr
    # Key sampling to the optimizer update, independent of logging and validation.
    seed = args.seed if args.overfit else args.seed + step
    options = {}
    r = model.config.recurrence
    if r:
        # Independent of data order, gradient accumulation and overflow retries.
        depth = random.Random(args.seed + step).choices(
            range(1, r.max_iterations + 1), weights=(1, 2, 4, 2, 1)[:r.max_iterations])[0]
        options = dict(num_iterations=depth, checkpoint_core=getattr(args, "checkpoint_core", False))
    for _ in range(16):
        generator = torch.Generator().manual_seed(seed)
        optimizer.zero_grad(set_to_none=True)
        total = torch.zeros((), device=args.device)
        for _ in range(args.grad_accum):
            x = data.batch(args.batch_size, generator, args.device)
            with autocast(args):
                loss = model(x, labels=x, **options).loss / args.grad_accum
            total += loss.detach()
            scaler.scale(loss).backward()
        if not torch.isfinite(total):
            raise FloatingPointError(f"Nonfinite loss at step {step}")
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), args.clip, error_if_nonfinite=not scaler.is_enabled())
        scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= scale:
            return total.item(), norm.item(), lr
        # FP16 overflow skipped the optimizer step. Retry the same batch.
    raise FloatingPointError("Repeated FP16 overflow. Try --precision fp32")


def save_checkpoint(path, step, settings, model, optimizer, scaler, schedule=None, tokens_seen=None):
    state = {
        "step": step, "settings": settings, "model": model.state_dict(),
        "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
        "rng": torch.get_rng_state(), "schedule": schedule, "tokens_seen": tokens_seen,
    }
    if settings["device"] == "cuda":
        state["cuda_rng"] = torch.cuda.get_rng_state()
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def restore(path, settings, model, optimizer, scaler, allow_backend_change=False, extend=False, return_state=False, allow_batch_change=False, allow_seq_len_change=False):
    state = torch.load(path, map_location="cpu", weights_only=True)
    previous = state["settings"]
    if "recurrence" in settings["model"]:
        previous = dict(previous, model={"recurrence": None, **previous["model"]})
    if allow_backend_change:
        previous = dict(previous, model=dict(previous["model"], backend=settings["model"]["backend"]))
    if extend:
        if settings["steps"] <= previous["steps"] or settings["steps"] <= state["step"]:
            raise ValueError("Extension requires a total step target greater than the previous target and checkpoint step")
        previous = dict(previous, steps=settings["steps"], warmup_steps=settings["warmup_steps"])
    if allow_batch_change:
        previous = dict(previous, batch_size=settings["batch_size"])
    if allow_seq_len_change:
        previous = dict(previous, seq_len=settings["seq_len"])
    if previous != settings:
        raise ValueError("Resume requires the same model, data manifest and training settings")
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scaler.load_state_dict(state["scaler"])
    torch.set_rng_state(state["rng"])
    if "cuda_rng" in state:
        torch.cuda.set_rng_state(state["cuda_rng"])
    return state if return_state else state["step"]


def initialize_weights(path, settings, model, allow_backend_change=False):
    """Load exactly the model parameters; never restore optimizer, scaler or RNG."""
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    previous = state["settings"]["model"]
    if "recurrence" in settings["model"]:
        previous = {"recurrence": None, **previous}
    if allow_backend_change:
        previous = dict(previous, backend=settings["model"]["backend"])
    if previous != settings["model"]:
        raise ValueError("Weights-only initialization requires the same model configuration")
    model.load_state_dict(state["model"], strict=True)
    return {"checkpoint": str(path), "step": state["step"], "manifest": state["settings"].get("manifest")}


def train(args):
    config = ModelConfig.from_yaml(args.model)
    if args.backend:
        config = replace(config, backend=args.backend)
    resolve(args, config)
    run = args.run_dir
    path = run / "latest.pt"
    saved_split = None
    if args.resume:
        metadata = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        saved_split = metadata["settings"]["split"]
        del metadata
    data = TokenShards(args.data, args.seq_len, split=saved_split)
    if not args.resume and run.exists() and any(run.iterdir()):
        raise FileExistsError(f"{run} is not empty. Use --resume or a new --run-dir")
    run.mkdir(parents=True, exist_ok=True)
    settings = {k: getattr(args, k) for k in (
        "device", "precision", "lr", "steps", "warmup_steps", "weight_decay",
        "clip", "seed", "batch_size", "seq_len", "grad_accum", "overfit")}
    settings.update(model=asdict(config), manifest=data.fingerprint, split=data.split)
    torch.manual_seed(args.seed)
    model = LanguageModel(config).to(args.device)
    init_path = getattr(args, "init_from", None)
    if init_path and args.resume:
        raise ValueError("--init-from and --resume are mutually exclusive")
    initialized = initialize_weights(init_path, settings, model, args.allow_backend_change) if init_path else None
    if initialized:
        print(f"Initialized weights from step {initialized['step']}; fresh optimizer and schedule", flush=True)
    optimizer = torch.optim.AdamW([
        {"params": [p for p in model.parameters() if p.ndim >= 2], "weight_decay": args.weight_decay},
        {"params": [p for p in model.parameters() if p.ndim < 2], "weight_decay": 0.0},
    ], lr=args.lr, betas=(0.9, 0.95), fused=args.device == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=args.precision == "fp16")
    if (args.extend or args.allow_batch_change or args.allow_seq_len_change) and not args.resume:
        raise ValueError("--extend and --allow-batch-change require --resume")
    state = restore(path, settings, model, optimizer, scaler, args.allow_backend_change,
                    args.extend, return_state=True, allow_batch_change=args.allow_batch_change,
                    allow_seq_len_change=args.allow_seq_len_change) if args.resume else None
    start = state["step"] if state else 0
    args.schedule = state.get("schedule") if state else None
    if state:
        old = state["settings"]
        tokens_seen = state.get("tokens_seen")
        if tokens_seen is None:
            tokens_seen = start * old["batch_size"] * old["seq_len"] * old["grad_accum"]
            print(f"Legacy checkpoint: assuming {tokens_seen:,} tokens from its saved batch settings; "
                  "earlier batch changes cannot be inferred.", flush=True)
        if old["seq_len"] != args.seq_len:
            print(f"Sequence length changed from {old['seq_len']} to {args.seq_len}; "
                  "training and validation boundaries are unchanged.", flush=True)
        if old["batch_size"] != args.batch_size:
            print(f"Batch size changed from {old['batch_size']} to {args.batch_size}; "
                  "learning-rate schedule remains step-based.", flush=True)
    else:
        tokens_seen = 0
    if args.extend:
        start_lr = optimizer.param_groups[0]["lr"]
        args.schedule = {"start_step": start, "end_step": args.steps, "start_lr": start_lr,
                         "end_lr": min(start_lr, args.lr * 0.1)}
        print(f"Extended schedule from step {start} at lr {start_lr:.6g} to step {args.steps} "
              f"at lr {args.schedule['end_lr']:.6g}", flush=True)
    train_model = torch.compile(model) if args.compile else model
    eval_loss = torch.compile(validation_loss) if args.compile and args.device == "cuda" else validation_loss
    if args.compile:
        print("torch.compile enabled. Initial steps may take longer while kernels compile.", flush=True)
    end = args.stop_after or args.steps
    if start >= end:
        raise ValueError(f"Already at step {start}. Check --stop-after and --steps")
    if not args.resume:
        try:
            revision = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            revision = None
        metadata = dict(vars(args), **settings, git_revision=revision, torch_version=torch.__version__)
        if initialized:
            metadata["initialized_from"] = initialized
        (run / "config.json").write_text(json.dumps(metadata, default=str, indent=2) + "\n")
        (run / "manifest.json").write_bytes((args.data / "manifest.json").read_bytes())

    tokens = args.batch_size * args.seq_len * args.grad_accum
    print(f"{model.parameter_count():,} parameters | {args.device} {args.precision} | "
          f"{tokens:,} tokens/update | {data.split:,} train, {data.size-data.split:,} validation",
          flush=True)
    if config.recurrence:
        depths = [config.effective_layers(i) for i in range(1, config.recurrence.max_iterations + 1)]
        print(f"Effective layers by effort: {depths}", flush=True)
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        properties = torch.cuda.get_device_properties(torch.cuda.current_device())
        print(f"GPU: {properties.name} | {properties.total_memory / 2**30:.2f} GiB total", flush=True)
    with SummaryWriter(str(run / "events"), purge_step=start + 1 if start else None) as writer:
        elapsed = loss_sum = count = 0
        for step in range(start + 1, end + 1):
            before = time.perf_counter()
            loss, norm, lr = update(train_model, optimizer, scaler, data, args, step)
            tokens_seen += tokens
            elapsed += time.perf_counter() - before
            loss_sum += loss
            count += 1
            if step % args.log_every == 0 or step in (1, end):
                speed = tokens * count / elapsed
                metrics = {"train/loss": loss_sum / count, "train/grad_norm": norm,
                           "train/lr": lr, "train/tokens": tokens_seen,
                           "system/tokens_per_second": speed}
                memory_log = ""
                if args.device == "cuda":
                    metrics["system/peak_allocated_GiB"] = torch.cuda.max_memory_allocated() / 2**30
                    metrics["system/reserved_GiB"] = torch.cuda.memory_reserved() / 2**30
                    memory_log = (f" | VRAM peak {metrics['system/peak_allocated_GiB']:.2f} GiB allocated, "
                                  f"{metrics['system/reserved_GiB']:.2f} GiB reserved")
                if scaler.is_enabled():
                    metrics["train/loss_scale"] = scaler.get_scale()
                for name, value in metrics.items():
                    writer.add_scalar(name, value, step)
                print(f"{step}/{args.steps} loss {loss_sum/count:.4f} lr {lr:.3g} "
                      f"grad {norm:.3f} {speed:,.0f} tok/s{memory_log}", flush=True)
                elapsed = loss_sum = count = 0
                writer.flush()
            if step % args.save_every == 0 or step == end:
                save_checkpoint(path, step, settings, model, optimizer, scaler, args.schedule, tokens_seen)
            if step % args.eval_every == 0 or step == end:
                evaluate(model, data, args, writer, step, eval_loss)
                writer.flush()
