"""Train a single-device language model on prepared token shards."""
import argparse
from pathlib import Path

from llm.training.trainer import train


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=Path("configs/model/tiny.yaml"))
    p.add_argument("--data", type=Path, default=Path("data/tokenized/1000000"))
    p.add_argument("--run-dir", type=Path, default=Path("runs/tiny"))
    p.add_argument("--compile", action="store_true", help="Compile the training forward pass with torch.compile")
    p.add_argument("--backend", choices=["torch", "fla"], help="Override the model backend")
    p.add_argument("--allow-backend-change", action="store_true", help="Allow backend switch on resume after parity checks")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--precision", choices=["auto", "fp32", "bf16", "fp16"], default="auto")
    p.add_argument("--steps", type=int, default=100, help="Total scheduled optimizer updates")
    p.add_argument("--stop-after", type=int, help="Pause at this step without changing the schedule")
    p.add_argument("--batch-size", type=int, default=2, help="Sequences per microbatch")
    p.add_argument("--seq-len", type=int, default=64)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--warmup-steps", type=int, help="Default: 5%% of steps")
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--eval-batch-size", type=int, help="Maximum validation microbatch size")
    p.add_argument("--eval-batches", type=int, default=4)
    p.add_argument("--save-every", type=int, default=25)
    p.add_argument("--prompt", help="Use a single prompt for validation samples instead of rotating defaults")
    p.add_argument("--sample-tokens", type=int, default=24, help="Zero disables generation")
    p.add_argument("--checkpoint-core", action="store_true", help="Recompute core blocks during backward")
    p.add_argument("--overfit", action="store_true", help="Reuse the first effective batch")
    p.add_argument("--allow-seq-len-change", action="store_true", help="Permit a different sequence length when resuming")
    p.add_argument("--allow-batch-change", action="store_true", help="Permit a different batch size when resuming")
    p.add_argument("--extend", action="store_true", help="Extend a resumed run to a higher total step target")
    init = p.add_mutually_exclusive_group()
    init.add_argument("--resume", action="store_true", help="Continue run-dir/latest.pt")
    init.add_argument("--init-from", type=Path, help="Initialize model weights only from a checkpoint, using a new run and fresh optimizer/schedule")
    return p


if __name__ == "__main__":
    args = parser().parse_args()
    try:
        train(args)
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        raise SystemExit(str(error)) from error
