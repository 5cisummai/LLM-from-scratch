"""Bounded, checkpoint-free First Light A/B test. See docs/first-light-benchmark.md."""
import modal

from scripts.modal_train import image, volume

app = modal.App("first-light-benchmark")


@app.function(image=image, volumes={"/storage": volume}, gpu="L40S", cpu=4,
              memory=16384, timeout=650, retries=0, max_containers=1)
def benchmark():
    import gc
    import os
    import sys
    import time
    from dataclasses import replace
    from unittest.mock import Mock

    import torch

    os.chdir("/root/project")
    sys.path.insert(0, "/root/project")
    from llm.data.shards import TokenShards
    from llm.model import LanguageModel, ModelConfig
    from llm.model.convolution import CausalConv
    import llm.training.trainer as trainer
    from scripts.train import parser

    args = parser().parse_args(
        "--device cuda --steps 70000 --batch-size 48 --seq-len 512 --eval-batch-size 4 --compile".split()
    )
    config = replace(ModelConfig.from_yaml("configs/model/200m.yaml"),
                     name="hybrid-100m", n_layers=8, backend="fla")
    trainer.resolve(args, config)
    data = TokenShards("/storage/data/1000000000", args.seq_len, split=979999014)
    assert data.fingerprint == "9bedc893de259966000a30e2943268c79b4ee4f3af9811607c1bfe23a9577c56"
    print(torch.cuda.get_device_name(), config, flush=True)

    # Replay the tokenizer's fixed prompt IDs offline. Generation remains timed.
    tokenizer = Mock(eos_id=1)
    tokenizer.encode.side_effect = lambda *a, **kw: [0, 671, 3980, 294, 15263]
    tokenizer.decode.side_effect = str
    trainer.get_tokenizer = lambda: tokenizer

    def run(optimized, reference=None):
        torch.manual_seed(args.seed)
        model = LanguageModel(config).cuda()
        assert model.parameter_count() == 174393232
        if not optimized:
            for layer in model.modules():
                if isinstance(layer, CausalConv):
                    layer.use_fla = False
        optimizer = torch.optim.AdamW([
            {"params": [p for p in model.parameters() if p.ndim >= 2], "weight_decay": args.weight_decay},
            {"params": [p for p in model.parameters() if p.ndim < 2], "weight_decay": 0.0},
        ], lr=args.lr, betas=(0.9, 0.95), fused=True)
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        compiled = torch.compile(model)
        evaluate_loss = torch.compile(trainer.validation_loss) if optimized else trainer.validation_loss
        writer = Mock()
        eval_seconds = 0
        torch.cuda.reset_peak_memory_stats()
        for step in range(1, 61):
            if step == 11:
                torch.cuda.synchronize()
                start = time.perf_counter()
            loss, norm, _ = trainer.update(compiled, optimizer, scaler, data, args, step)
            if step == 1:
                grads = [p.grad.cpu() for p in model.parameters()]
                if reference is None:
                    reference = loss, grads
                else:
                    original, ref = reference
                    error = sum((a-b).square().sum().item() for a, b in zip(grads, ref))
                    scale = sum(a.square().sum().item() for a in ref)
                    relative = (error / scale) ** 0.5
                    print(f"First-step relative gradient error {relative:.3%}", flush=True)
                    assert relative < 0.02 and abs(loss-original) < 0.001
                del grads
            if step in (10, 35, 60):
                torch.cuda.synchronize()
                before = time.perf_counter()
                versions = [p.grad._version for p in model.parameters()]
                trainer.evaluate(model, data, args, writer, step, evaluate_loss)
                torch.cuda.synchronize()
                assert versions == [p.grad._version for p in model.parameters()]
                if step > 10:
                    eval_seconds += time.perf_counter() - before
        elapsed = time.perf_counter() - start
        tokens = 50 * args.batch_size * args.seq_len
        print(f"{optimized=} {loss=:.6f} {norm=:.6f} training tokens/s {tokens/(elapsed-eval_seconds):.0f} "
              f"cycle tokens/s {tokens/elapsed:.0f} {eval_seconds=:.3f}", flush=True)
        return reference

    reference = run(False)
    gc.collect()
    torch.cuda.empty_cache()
    run(True, reference)


@app.local_entrypoint()
def main():
    benchmark.remote()
