"""Prepare a separate continued-pretraining corpus from the repository root."""
import argparse
import tempfile
from pathlib import Path

import torch
import yaml

from llm.data.midtrain import build_midtrain, plan
from scripts.prepare_data import token_count


def prepare(config, target, output, original, checkpoint, seed=2718):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f'{output} already exists')
    state = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    settings = state['settings']
    split, manifest = settings['split'], settings['manifest']
    seq_len = settings['seq_len']
    del state
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp)/'corpus'
        result = build_midtrain(config, target, staged, original, split, manifest, seed, seq_len=seq_len)
        if output.exists():
            raise FileExistsError(output)
        staged.rename(output)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tokens', type=token_count, default='100M')
    parser.add_argument('--config', type=Path, default=Path('configs/data/midtrain.yaml'))
    parser.add_argument('--original-data', type=Path)
    parser.add_argument('--base-checkpoint', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--seed', type=int, default=2718)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    for phase, q in zip(('train', 'validation'), plan(config, args.tokens)):
        print(phase)
        for k, n in q.items():
            print(f'  {k:16} {n:14,}')
    if args.dry_run:
        return
    if not (args.original_data and args.base_checkpoint):
        parser.error('--original-data and --base-checkpoint are required')
    output = args.output or Path(f'data/tokenized/midtrain-{args.tokens}')
    result = prepare(config, args.tokens, output, args.original_data, args.base_checkpoint, args.seed)
    print(f'Prepared {result["tokens"]:,} tokens in {output}')


if __name__ == '__main__':
    main()
