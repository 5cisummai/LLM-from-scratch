"""Score an exported MLX model on zero-shot base-model benchmarks."""
import argparse
import json
from pathlib import Path

from llm.evaluation import TASKS, evaluate
from llm.inference import load_mlx
from llm.tokenizer import get_tokenizer


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path, nargs="?", default=Path("runs/midtrain-balanced-58k-b32-s1024/hf"))
    p.add_argument("--tasks", nargs="+", default=["hellaswag", "piqa", "arc_easy", "lambada"],
                   choices=sorted(TASKS))
    p.add_argument("--limit", type=int, help="Score only the first N examples of each task")
    p.add_argument("--out", type=Path, help="Write the JSON summary to this path")
    return p


def main():
    args = parser().parse_args()
    try:
        model, _, metadata = load_mlx(args.model)
        results = evaluate(model, get_tokenizer(), args.tasks, args.limit)
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(str(error)) from error
    summary = {
        "model": str(args.model),
        "display_name": metadata.get("display_name"),
        "step": metadata.get("step"),
        "limit": args.limit,
        "results": results,
    }
    text = json.dumps(summary, indent=2)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
