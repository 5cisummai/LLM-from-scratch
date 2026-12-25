"""Export a training checkpoint. Run from the repository root with python -m scripts.export."""
import argparse
from pathlib import Path

from llm.export.gguf import export_gguf
from llm.export.huggingface import export_huggingface


def default_output(checkpoint, fmt):
    folder = "hf" if fmt == "hf" else "gguf"
    return Path(checkpoint).parent / folder


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--out", type=Path, help="Output directory. Default: <checkpoint-dir>/hf")
    p.add_argument("--format", choices=["hf", "gguf"], default="hf")
    p.add_argument("--force", action="store_true", help="Replace an existing output directory")
    return p


def main():
    args = parser().parse_args()
    output = args.out or default_output(args.checkpoint, args.format)
    try:
        if args.format == "gguf":
            export_gguf(args.checkpoint, output)
        else:
            export_huggingface(args.checkpoint, output, force=args.force)
    except (FileNotFoundError, FileExistsError, ValueError, NotImplementedError) as error:
        raise SystemExit(str(error)) from error
    print(f"Wrote {args.format} export to {output}")


if __name__ == "__main__":
    main()
