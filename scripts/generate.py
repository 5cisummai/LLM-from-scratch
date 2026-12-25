"""Generate text with MLX from an exported model directory."""
import argparse
from pathlib import Path

from llm.inference import generate, load_mlx
from llm.tokenizer import get_tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, nargs="?", default=Path("runs/100m-1b-42k/hf-58000"))
    parser.add_argument("--prompt", default="The history of mathematics")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=0.95)
    args = parser.parse_args()
    try:
        model, _, metadata = load_mlx(args.model)
        text, count = generate(
            model, get_tokenizer(), args.prompt, max_tokens=args.max_tokens,
            temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
        )
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(str(error)) from error
    step = metadata.get("step")
    if step is not None:
        print(f"step {step:,}")
    print(text)
    print(f"generated {count} tokens")


if __name__ == "__main__":
    main()
