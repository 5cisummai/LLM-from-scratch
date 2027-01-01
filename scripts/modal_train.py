"""Prepare data and train on Modal. See docs/modal.md before running."""
from pathlib import Path
import modal

ROOT = Path(__file__).resolve().parents[1]
app = modal.App("club-llm-training")
volume = modal.Volume.from_name("club-llm-data", create_if_missing=True, version=2)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.8.0", "numpy>=1.26", "tensorboard>=2.16",
                 "huggingface-hub>=0.34,<2", "tokenizers>=0.22.2", "pyarrow>=16",
                 "PyYAML>=6", "flash-linear-attention==0.4.2")
    .add_local_dir(ROOT / "llm", remote_path="/root/project/llm", copy=True)
    .add_local_dir(ROOT / "scripts", remote_path="/root/project/scripts", copy=True)
    .add_local_dir(ROOT / "configs", remote_path="/root/project/configs", copy=True)
)


@app.function(image=image, volumes={"/storage": volume}, timeout=86400, cpu=4, memory=8192)
def prepare_data(tokens: str, mix: str = "pretrain"):
    import os
    import tempfile
    from pathlib import Path
    import sys

    os.chdir("/root/project")
    sys.path.insert(0, "/root/project")
    from scripts.prepare_data import token_count
    from llm.data.prepare import budgets, build
    import yaml

    if mix not in {"pretrain", "stage1"}:
        raise ValueError("Unknown pretraining mix")
    config = yaml.safe_load(Path(f"configs/data/{mix}.yaml").read_text())
    count = token_count(tokens)
    budgets(config, count)
    parent = Path("/storage/data")
    parent.mkdir(parents=True, exist_ok=True)
    destination = parent / (str(count) if mix == "pretrain" else f"{mix}-{count}")
    if (destination / "manifest.json").is_file():
        print(f"Reusing {destination}", flush=True)
        return str(destination)
    if destination.exists():
        raise FileExistsError(f"Incomplete data directory: {destination}")
    with tempfile.TemporaryDirectory(dir=parent) as work:
        staged = Path(work) / "corpus"
        build(config, count, staged)
        staged.rename(destination)
        volume.commit()
    return str(destination)


@app.function(image=image, gpu="L4", volumes={"/storage": volume}, timeout=86400,
              cpu=4, memory=16384)
def train_model(data_path: str, run_name: str, steps: int, model: str,
                batch_size: int, seq_len: int, compile_model: bool, resume: bool, stop_after: int,
                save_every: int, extend: bool, init_from: str = "", lr: float = 0.001):
    import os
    import re
    import sys
    from pathlib import Path

    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", run_name):
        raise ValueError("run_name must contain only letters, numbers, hyphens or underscores")
    if model not in {"tiny", "10m", "200m", "300m", "300m-looped", "1b", "2b", "3b", "4b"}:
        raise ValueError("Unknown model preset")
    os.chdir("/root/project")
    sys.path.insert(0, "/root/project")
    from scripts.train import parser
    import llm.training.trainer as trainer

    args_list = ["--model", f"configs/model/{model}.yaml", "--data", data_path,
                 "--run-dir", f"/storage/runs/{run_name}", "--steps", str(steps),
                 "--batch-size", str(batch_size), "--seq-len", str(seq_len),
                 "--device", "cuda", "--backend", "fla", "--save-every", str(save_every),
                 "--eval-batch-size", "4", "--lr", str(lr)]
    if stop_after:
        args_list.extend(["--stop-after", str(stop_after)])
    if compile_model:
        args_list.append("--compile")
    if model == "300m-looped":
        args_list.append("--checkpoint-core")
    if resume:
        args_list.append("--resume")
    if init_from:
        args_list.extend(["--init-from", init_from])
    if extend:
        args_list.append("--extend")
    args = parser().parse_args(args_list)
    original_save = trainer.save_checkpoint

    def save_and_commit(*args, **kwargs):
        original_save(*args, **kwargs)
        volume.commit()
        print("Checkpoint committed to Modal Volume.", flush=True)

    trainer.save_checkpoint = save_and_commit
    try:
        trainer.train(args)
    finally:
        volume.commit()


@app.local_entrypoint()
def prepare_stage1(tokens: str = "100M"):
    print(prepare_data.remote(tokens, "stage1"))


@app.local_entrypoint()
def main(tokens: str = "1M", run_name: str = "first-run", steps: int = 100,
         model: str = "tiny", batch_size: int = 2, seq_len: int = 64,
         gpu: str = "L40S", compile_model: bool = True, resume: bool = False,
         hf_secret: str = "", stop_after: int = 0, save_every: int = 2000, extend: bool = False,
         mix: str = "pretrain"):
    if gpu not in {"L4", "L40S", "A100-40GB", "A100-80GB", "H100", "RTX-PRO-6000"}:
        raise ValueError("Unsupported GPU. Select L4, L40S, A100-40GB, A100-80GB, H100 or RTX-PRO-6000")
    secrets = [modal.Secret.from_name(hf_secret, required_keys=["HF_TOKEN"])] if hf_secret else []
    data = prepare_data.with_options(secrets=secrets).remote(tokens, mix)
    # With `modal run --detach`, the final triggered function survives a local
    # disconnect. Invoke training directly so no remote parent can cancel it.
    train_model.with_options(gpu=gpu, secrets=secrets).remote(
        data, run_name, steps, model, batch_size, seq_len, compile_model, resume, stop_after, save_every, extend)



@app.local_entrypoint()
def midtrain(data_path: str = "/storage/data/midtrain-100000000-seed2718",
             checkpoint: str = "",
             run_name: str = "midtrain-200m-b32-s1024", steps: int = 2991, model: str = "200m",
             batch_size: int = 32, seq_len: int = 1024, gpu: str = "L40S",
             compile_model: bool = True, resume: bool = False, lr: float = 0.0001,
             stop_after: int = 0, save_every: int = 250):
    """Explicitly launch a new weights-only run on an already prepared corpus."""
    if gpu not in {"L4", "L40S", "A100-40GB", "A100-80GB", "H100", "RTX-PRO-6000"}:
        raise ValueError("Unsupported GPU")
    if not data_path.startswith("/storage/data/midtrain-"):
        raise ValueError("Select a prepared midtraining data directory")
    if not resume and not checkpoint:
        raise ValueError("Provide --checkpoint from a run of the selected model")
    if Path(checkpoint).parent.name == run_name:
        raise ValueError("Choose a distinct new run name, not the base run")
    train_model.with_options(gpu=gpu).remote(
        data_path, run_name, steps, model, batch_size, seq_len, compile_model,
        resume, stop_after, save_every, False, "" if resume else checkpoint, lr)


@app.function(image=image, gpu="L4", volumes={"/storage": volume}, timeout=86400,
              cpu=4, memory=16384)
def train_sft(run_name: str, stop_after: int, resume: bool, batch_size: int, grad_accum: int, second_lr: float):
    import re
    import sys

    sys.path.insert(0, "/root/project")
    from scripts.train_sft import BASE, DATA, parser, train

    if not re.fullmatch(r"sft-[a-zA-Z0-9_-]{1,60}", run_name):
        raise ValueError("Use a dedicated sft- run name")
    flags = ["--checkpoint", f"/storage/{BASE}", "--data", f"/storage/{DATA}",
             "--run-dir", f"/storage/runs/{run_name}", "--batch-size", str(batch_size),
             "--grad-accum", str(grad_accum)]
    if stop_after:
        flags.extend(["--stop-after", str(stop_after)])
    if resume:
        flags.append("--resume")
    if second_lr:
        flags.extend(["--second-lr", str(second_lr)])
    train(parser().parse_args(flags), commit=volume.commit)


@app.local_entrypoint()
def sft(run_name: str = "sft-v1", stop_after: int = 50, resume: bool = False,
        batch_size: int = 4, grad_accum: int = 8, gpu: str = "L4", second_lr: float = 0.0):
    """Pause at update 50 by default. Set --stop-after 0 to run through the epoch."""
    train_sft.with_options(gpu=gpu).remote(run_name, stop_after, resume, batch_size, grad_accum, second_lr)


@app.function(image=image, gpu="A10", volumes={"/storage": volume}, timeout=86400,
              cpu=4, memory=16384)
def distill_model(resume: bool):
    import sys
    sys.path.insert(0, "/root/project")
    from scripts.train_sft import parser, train

    flags = ["--checkpoint", "/storage/runs/sft-v1/epoch-2.pt",
             "--data", "/storage/data/distill-v2",
             "--replay", "/storage/data/sft-screened-30k",
             "--run-dir", "/storage/runs/distill-v1", "--lr", "3e-6",
             "--batch-size", "4", "--grad-accum", "8"]
    if resume:
        flags.append("--resume")
    train(parser().parse_args(flags), commit=volume.commit)


@app.local_entrypoint()
def distill(resume: bool = False):
    distill_model.remote(resume)


@app.function(image=image, gpu="L4", volumes={"/storage": volume}, timeout=7200,
              cpu=4, memory=16384)
def train_dpo():
    import sys

    sys.path.insert(0, "/root/project")
    from scripts.train_dpo import BASE, DATA, parser, train

    flags = ["--checkpoint", f"/storage/{BASE}", "--data", f"/storage/{DATA}",
             "--run-dir", "/storage/runs/dpo-pilot"]
    train(parser().parse_args(flags), commit=volume.commit)


@app.local_entrypoint()
def dpo():
    train_dpo.remote()
