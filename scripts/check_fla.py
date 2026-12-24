"""Check CUDA output and gradient parity and time the two DeltaNet backends."""
import argparse
import time
from dataclasses import replace

import torch

from llm.model import LanguageModel, ModelConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="configs/model/100m.yaml")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--precision", choices=["bf16", "fp16"], default="bf16")
    parser.add_argument("--iterations", type=int, default=5)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("This check requires a CUDA GPU")
    if args.iterations < 1 or args.seq_len < 2:
        raise SystemExit("Use at least one iteration and a sequence length of at least two")
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule  # noqa: F401

    cfg = ModelConfig.from_yaml(args.model)
    # Exercise the selected architecture while keeping validation memory manageable.
    cfg = replace(cfg, vocab_size=1024, max_seq_len=max(args.seq_len, cfg.max_seq_len))
    dtype = torch.bfloat16 if args.precision == "bf16" else torch.float16
    ids = torch.randint(cfg.vocab_size, (args.batch_size, args.seq_len), device="cuda")
    results = {}
    for backend in ("torch", "fla"):
        torch.manual_seed(42)
        model = LanguageModel(replace(cfg, backend=backend)).cuda()
        def run():
            model.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=dtype):
                result = model(ids, labels=ids)
            result.loss.backward()
            return result
        result = run()
        logits = result.logits.detach().float().cpu()
        grads = {name: p.grad.detach().float().cpu() for name, p in model.named_parameters()}
        for _ in range(2):
            run()
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(args.iterations):
            run()
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) / args.iterations
        results[backend] = (logits, grads, elapsed)
        print(f"{backend}: {elapsed:.3f}s per forward/backward", flush=True)
        del result, model
        torch.cuda.empty_cache()
    a, b = results["torch"], results["fla"]
    torch.testing.assert_close(b[0], a[0], atol=0.04, rtol=0.08)
    for name in a[1]:
        torch.testing.assert_close(b[1][name], a[1][name], atol=0.04, rtol=0.1,
                                   msg=lambda msg: f"{name}: {msg}")
    print(f"Output and gradient checks passed. Kernel-path speed ratio: {a[2] / b[2]:.2f}x")
    print("This small-vocabulary benchmark excludes optimizer, data loading and checkpointing.")


if __name__ == "__main__":
    main()
