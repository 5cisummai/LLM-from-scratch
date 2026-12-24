"""Build a corpus from the repository root with python -m scripts.prepare_data."""
import argparse
import re
from decimal import Decimal
from pathlib import Path

import yaml

from llm.data.prepare import budgets, build


def token_count(value):
    match = re.fullmatch(r"(\d+(?:\.\d+)?)([MB]?)", value.upper())
    if not match:
        raise argparse.ArgumentTypeError("Use an integer or a size like 1M or 1.5B")
    number, suffix = match.groups()
    return int(Decimal(number) * {"": 1, "M": 10**6, "B": 10**9}[suffix])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=token_count, default="1M", help="1M through 10B")
    parser.add_argument("--config", type=Path, default=Path("configs/data/pretrain.yaml"))
    parser.add_argument("--output", type=Path, help="New directory for the corpus")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true", help="Print quotas without downloading")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    try:
        quotas = budgets(config, args.tokens)
    except ValueError as error:
        parser.error(str(error))
    for key, count in quotas.items():
        print(f"{key:16} {count:>14,}")
    if args.dry_run:
        return
    output = args.output or Path(f"data/tokenized/{args.tokens}")
    if output.exists():
        parser.error(f"{output} already exists. Choose a new --output directory.")
    manifest = build(config, args.tokens, output, args.seed)
    print(f"Prepared {manifest['tokens']:,} tokens in {output}")


if __name__ == "__main__":
    main()
