"""Run one epoch of DPO from an existing chat checkpoint."""
import argparse
import hashlib
import json
import math
import random
from dataclasses import asdict, replace
from pathlib import Path

import torch
import torch.nn.functional as F

from llm.export.checkpoint import load_training_checkpoint
from llm.model import LanguageModel
from llm.tokenizer import REVISION, get_tokenizer
from scripts.train_sft import collate, encode

BASE = 'runs/distill-v1/epoch-1.pt'
DATA = 'data/dpo-pilot'


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, default=Path(BASE))
    p.add_argument('--data', type=Path, default=Path(DATA))
    p.add_argument('--run-dir', type=Path, default=Path('runs/dpo-pilot'))
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--batch-size', type=int, default=2)
    p.add_argument('--grad-accum', type=int, default=8)
    p.add_argument('--beta', type=float, default=0.1)
    p.add_argument('--lr', type=float, default=1e-6)
    p.add_argument('--seed', type=int, default=42)
    return p


def read_pairs(path, context, seen):
    pairs = []
    raw = path.read_bytes()
    tokenizer = get_tokenizer()
    for line, text in enumerate(raw.splitlines(), 1):
        row = json.loads(text)
        prompt = row['prompt']
        key = ' '.join(prompt.casefold().split())
        if key in seen:
            raise ValueError(f'{path}:{line} repeats a prompt')
        seen.add(key)
        pair = [
            encode([{'role': 'user', 'content': prompt},
                    {'role': 'assistant', 'content': row[side]}], tokenizer)
            for side in ('chosen', 'rejected')
        ]
        if any(len(ids) > context for ids, _ in pair) or torch.equal(pair[0][0], pair[1][0]):
            raise ValueError(f'{path}:{line} exceeds context or has identical replies')
        pairs.append(pair)
    if not pairs:
        raise ValueError(f'Empty split: {path}')
    return pairs, hashlib.sha256(raw).hexdigest()


def scores(model, pairs, device):
    ids, labels = collate([reply for pair in pairs for reply in pair], device)
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device == 'cuda'):
        logits = model(ids).logits
    targets = labels[:, 1:]
    mask = targets != -100
    token_nll = F.cross_entropy(logits[:, :-1][mask].float(), targets[mask], reduction='none')
    rows = mask.nonzero()[:, 0]
    return -token_nll.new_zeros(len(ids)).index_add(0, rows, token_nll).reshape(-1, 2)


def margin(policy, reference):
    change = policy - reference
    return change[:, 0] - change[:, 1]


def train(args, commit=lambda: None):
    if min(args.batch_size, args.grad_accum) < 1 or not all(
        0 < value < math.inf for value in (args.beta, args.lr)
    ):
        raise ValueError('Batch size, accumulation, beta and LR must be positive')
    if args.run_dir.exists():
        raise FileExistsError(args.run_dir)
    base = load_training_checkpoint(args.checkpoint)
    config = replace(base.config, backend='fla' if args.device == 'cuda' else 'torch')
    if (config.mtp.enabled or config.vocab_size != get_tokenizer().n_words
            or base.settings.get('tokenizer') != REVISION
            or base.settings.get('template') != 'roles-v1'):
        raise ValueError('Expected shared tokenizer, roles-v1 template and disabled MTP')
    seen = set()
    rows, train_hash = read_pairs(args.data / 'train.jsonl', config.max_seq_len, seen)
    valid, valid_hash = read_pairs(args.data / 'validation.jsonl', config.max_seq_len, seen)
    random.Random(args.seed).shuffle(rows)
    torch.manual_seed(args.seed)
    model = LanguageModel(config)
    model.load_state_dict(base.weights)
    base_step = base.step
    del base
    model.to(args.device)

    def batches(pairs):
        return [pairs[i:i + args.batch_size] for i in range(0, len(pairs), args.batch_size)]

    def cache_reference(pairs):
        with torch.no_grad():
            return [(batch, scores(model, batch, args.device).cpu()) for batch in batches(pairs)]

    def evaluate():
        model.eval()
        with torch.no_grad():
            improvements = torch.cat([
                margin(scores(model, batch, args.device), ref.to(args.device))
                for batch, ref in validation
            ])
        return dict(validation_loss=F.softplus(-args.beta * improvements).mean().item(),
                    validation_margin=improvements.mean().item(),
                    validation_win_rate=(improvements > 0).float().mean().item())

    model.eval()
    print(f'Scoring frozen reference for {len(rows)} train and {len(valid)} validation pairs', flush=True)
    training = cache_reference(rows)
    validation = cache_reference(valid)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, foreach=False)
    with args.checkpoint.open('rb') as source:
        digest = hashlib.file_digest(source, 'sha256').hexdigest()
    settings = dict(stage='dpo', model=asdict(config), tokenizer=REVISION, template='roles-v1',
                    splits=dict(train=train_hash, validation=valid_hash), seed=args.seed,
                    batch_size=args.batch_size, grad_accum=args.grad_accum, lr=args.lr, beta=args.beta,
                    initialized_from=dict(checkpoint=str(args.checkpoint), step=base_step, sha256=digest))
    args.run_dir.mkdir(parents=True, exist_ok=False)
    (args.run_dir / 'config.json').write_text(json.dumps(settings, indent=2) + '\n')

    def log(**metrics):
        line = json.dumps(metrics, allow_nan=False)
        print(line, flush=True)
        with (args.run_dir / 'metrics.jsonl').open('a') as output:
            print(line, file=output)

    log(step=0, validation_loss=math.log(2), validation_margin=0.0, validation_win_rate=0.0)
    model.train()
    for step, start in enumerate(range(0, len(training), args.grad_accum), 1):
        group = training[start:start + args.grad_accum]
        count = sum(len(batch) for batch, _ in group)
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        for batch, ref in group:
            improvement = margin(scores(model, batch, args.device), ref.to(args.device))
            loss = F.softplus(-args.beta * improvement).sum() / count
            loss.backward()
            total_loss += loss.item()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        log(step=step, loss=total_loss, grad_norm=norm.item())

    log(step=step, **evaluate())
    temporary = args.run_dir / 'epoch-1.tmp'
    torch.save(dict(settings=settings, step=step, model=model.state_dict()), temporary)
    temporary.replace(args.run_dir / 'epoch-1.pt')
    commit()


if __name__ == '__main__':
    train(parser().parse_args())
