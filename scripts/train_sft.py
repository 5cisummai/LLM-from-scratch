"""Full-parameter single-device SFT over the screened, single-response chat mix."""
import argparse
import hashlib
import json
import math
import random
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from llm.export.checkpoint import load_training_checkpoint
from llm.model import LanguageModel
from llm.tokenizer import REVISION, get_tokenizer

BASE = 'runs/midtrain-balanced-58k-b32-s1024/latest.pt'
DATA = 'data/sft-screened-30k'


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, default=Path(BASE))
    p.add_argument('--replay', type=Path, help='Screened SFT dataset for response distillation')
    p.add_argument('--data', type=Path, default=Path(DATA))
    p.add_argument('--run-dir', type=Path, default=Path('runs/sft-v1'))
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--grad-accum', type=int, default=8)
    p.add_argument('--lr', type=float, default=1e-5)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--save-every', type=int, default=100)
    p.add_argument('--stop-after', type=int, help='Absolute update to pause at, preserving the full schedule')
    p.add_argument('--second-lr', type=float, help='Append a reshuffled second epoch at this peak LR')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--check-data', action='store_true')
    return p


def encode(messages, tokenizer):
    roles = [m['role'] for m in messages]
    if roles not in (['user', 'assistant'], ['system', 'user', 'assistant']):
        raise ValueError('Expected optional system, user, assistant')
    if any(not isinstance(m['content'], str) or not m['content'].strip() for m in messages):
        raise ValueError('Empty message')
    prefix = ''.join(m['role'].title() + ': ' + m['content'] + '\n' for m in messages[:-1])
    prompt = tokenizer.encode(prefix + 'Assistant:\n', bos=True, eos=False)
    answer = tokenizer.encode(messages[-1]['content'], bos=False, eos=True)
    return torch.tensor(prompt + answer), len(answer)


def read_split(directory, name, meta, context):
    raw = (directory / f'{name}.jsonl').read_bytes()
    if hashlib.sha256(raw).hexdigest() != meta['sha256']:
        raise ValueError(f'{name} checksum mismatch')
    tokenizer = get_tokenizer()
    rows = []
    for line, record in enumerate(raw.splitlines(), 1):
        ids, count = encode(json.loads(record)['messages'], tokenizer)
        if len(ids) > context:
            raise ValueError(f'{name}:{line} exceeds context length')
        rows.append((ids, count))
    stats = dict(rows=len(rows), tokens=sum(len(x) for x, _ in rows),
                 assistant_tokens=sum(n for _, n in rows))
    if not rows or any(meta[k] != v for k, v in stats.items()):
        raise ValueError(f'{name} manifest mismatch: {stats}')
    print(name, stats, flush=True)
    return rows


def collate(rows, device):
    ids = pad_sequence([x for x, _ in rows], batch_first=True, padding_value=get_tokenizer().pad_id)
    labels = torch.full_like(ids, -100)
    for i, (x, n) in enumerate(rows):
        labels[i, len(x)-n:len(x)] = x[-n:]
    return ids.to(device), labels.to(device)


def updates(rows, size, seed):
    # Shuffle within length neighborhoods to reduce padding, then randomize update order.
    rng = random.Random(seed)
    ordered = sorted(rows, key=lambda row: len(row[0]))
    groups = []
    for start in range(0, len(rows), size * 8):
        block = ordered[start:start + size * 8]
        rng.shuffle(block)
        groups.extend(block[i:i+size] for i in range(0, len(block), size))
    rng.shuffle(groups)
    return groups


def train(args, commit=lambda: None):
    if min(args.batch_size, args.grad_accum, args.save_every) < 1 or not 0 < args.lr < math.inf:
        raise ValueError('Batch size, accumulation, save interval and LR must be positive')
    latest = args.run_dir / 'latest.pt'
    if not args.resume and args.run_dir.exists() and not args.check_data:
        raise FileExistsError('Choose a new run directory or pass --resume')
    cuda = args.device == 'cuda'
    base = load_training_checkpoint(args.checkpoint)
    config = replace(base.config, backend='fla' if cuda else 'torch')
    if config.mtp.enabled or config.vocab_size != get_tokenizer().n_words:
        raise ValueError('Expected the shared tokenizer and disabled MTP')
    manifest = json.loads((args.data / 'manifest.json').read_text())
    splits = ('train', 'validation')
    rows, valid = [read_split(args.data, s, manifest[s], config.max_seq_len) for s in splits]
    groups = updates(rows, args.batch_size * args.grad_accum, args.seed)
    per_epoch = len(groups)
    if args.second_lr is not None:
        if not 0 < args.second_lr < math.inf:
            raise ValueError('Invalid second epoch learning rate')
        groups.extend(updates(rows, args.batch_size * args.grad_accum, args.seed + 1))
    total = len(groups)
    print(f'{total} optimizer updates, {per_epoch} per epoch', flush=True)
    if args.replay:
        replay_meta = json.loads((args.replay / 'manifest.json').read_text())['train']
        replay = read_split(args.replay, 'train', replay_meta, config.max_seq_len)
        random.Random(args.seed + 2).shuffle(replay)
    if args.check_data:
        return
    stop = args.stop_after if args.stop_after is not None else total
    if not 1 <= stop <= total:
        raise ValueError('Invalid stopping step')
    if cuda and not torch.cuda.is_bf16_supported():
        raise RuntimeError('CUDA SFT requires BF16 support')
    with args.checkpoint.open('rb') as source:
        digest = hashlib.file_digest(source, 'sha256').hexdigest()
    settings = dict(stage='sft', model=asdict(config), tokenizer=REVISION, template='roles-v1',
                    splits={s: manifest[s]['sha256'] for s in splits}, steps=total,
                    batch_size=args.batch_size, grad_accum=args.grad_accum, seed=args.seed,
                    lr=args.lr, initialized_from=dict(checkpoint=str(args.checkpoint), step=base.step,
                        sha256=digest))
    if args.replay:
        settings.update(stage='distill', replay_sha256=replay_meta['sha256'], replay_weight=.15)
    first_settings = dict(settings, steps=per_epoch)
    if args.second_lr is not None:
        settings['second_lr'] = args.second_lr
    torch.manual_seed(args.seed)
    model = LanguageModel(config)
    model.load_state_dict(base.weights)
    del base
    model.to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, foreach=False)
    start, best = 0, math.inf
    if args.resume:
        state = torch.load(latest, weights_only=True, map_location='cpu', mmap=True)
        extending = (args.second_lr is not None and state['settings'] == first_settings
                     and state['step'] <= per_epoch)
        if not extending and state['settings'] != settings:
            raise ValueError('Run settings or input files changed')
        start, best = state['step'], state['best_loss']
        if start >= stop:
            raise ValueError('Run already at or past requested step')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['rng'])
        if cuda:
            torch.cuda.set_rng_state(state['cuda_rng'])
        if extending:
            if start == per_epoch:
                torch.save(dict(settings=first_settings, step=start, model=state['model']),
                           args.run_dir / 'epoch-1.pt')
            (args.run_dir / 'config.json').write_text(json.dumps(settings, indent=2))
        del state
    else:
        args.run_dir.mkdir(parents=True, exist_ok=False)
        (args.run_dir / 'config.json').write_text(json.dumps(settings, indent=2))

    def loss(batch):
        ids, labels = collate(batch, args.device)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=cuda):
            return model(ids, labels=labels).loss

    @torch.no_grad()
    def evaluate():
        model.eval()
        size = args.batch_size if args.replay else 1
        batches = [valid[i:i+size] for i in range(0, len(valid), size)]
        value = sum(loss(b).item() * sum(n for _, n in b) for b in batches) / sum(n for _, n in valid)
        model.train()
        if not math.isfinite(value):
            raise FloatingPointError('Nonfinite validation loss')
        return value

    @torch.no_grad()
    def probes():
        if not args.replay:
            return {}
        tok = get_tokenizer()
        model.eval()
        replies = []
        loops = 0
        for question in ('What is 17 plus 25? Answer with just the number.',
                         'What is the capital of Japan? Answer with one word.',
                         'Explain why ice floats in one sentence.'):
            ids = tok.encode(f'User: {question}\nAssistant:\n', bos=True, eos=False)
            generated = []
            for _ in range(32):
                x = torch.tensor([ids + generated], device=args.device)
                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=cuda):
                    token = model(x).logits[0, -1].argmax().item()
                if token == tok.eos_id:
                    break
                generated.append(token)
            grams = list(zip(generated, generated[1:], generated[2:], generated[3:]))
            loops += len(grams) > len(set(grams))
            replies.append(tok.decode(generated).strip())
        model.train()
        return dict(probe_answers=replies, repeated_4gram_responses=loops,
                    exact_answers=int(replies[0]=='42') + int(replies[1].lower()=='tokyo'))

    def log(**metrics):
        line = json.dumps(metrics, allow_nan=False)
        print(line, flush=True)
        with (args.run_dir / 'metrics.jsonl').open('a') as f:
            print(line, file=f)

    def save(path, payload):
        tmp = path.with_suffix('.tmp')
        torch.save(payload, tmp)
        tmp.replace(path)

    if not start:
        log(step=0, validation_loss=evaluate(), **probes())
    warmup = max(1, round(per_epoch * .05))
    for step in range(start + 1, stop + 1):
        begin = time.monotonic()
        group = groups[step - 1]
        targets = sum(n for _, n in group)
        epoch, offset = divmod(step - 1, per_epoch)
        local_step = offset + 1
        progress = (local_step - warmup) / max(1, per_epoch - warmup)
        scale = local_step / warmup if local_step <= warmup else .55 + .45 * math.cos(math.pi * progress)
        lr = (args.lr if epoch == 0 else args.second_lr) * scale
        optimizer.param_groups[0]['lr'] = lr
        optimizer.zero_grad(set_to_none=True)
        train_loss = torch.zeros((), device=args.device)
        for i in range(0, len(group), args.batch_size):
            batch = group[i:i+args.batch_size]
            weighted = loss(batch) * (sum(n for _, n in batch) / targets)
            if args.replay:
                weighted = weighted * (1 - settings['replay_weight'])
            weighted.backward()
            train_loss += weighted.detach()
        if args.replay:
            example = replay[(step - 1) % len(replay)]
            extra = settings['replay_weight'] * loss([example])
            extra.backward()
            train_loss += extra.detach()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        metrics = dict(step=step, loss=train_loss.item(), lr=lr, grad_norm=norm.item(),
                       assistant_tokens=targets, tokens=sum(len(x) for x, _ in group),
                       seconds=time.monotonic() - begin,
                       peak_bytes=torch.cuda.max_memory_allocated() if cuda else 0)
        if args.replay:
            metrics['replay_tokens'] = len(example[0])
        checkpoint = step % args.save_every == 0 or step == stop or local_step == per_epoch
        if checkpoint:
            val = metrics['validation_loss'] = evaluate()
            metrics.update(probes())
            payload = dict(settings=settings, step=step, model=model.state_dict())
            if local_step == per_epoch:
                save(args.run_dir / f'epoch-{epoch + 1}.pt', payload)
            if val < best:
                best = val
                save(args.run_dir / 'best.pt', payload)
            save(latest, dict(payload, optimizer=optimizer.state_dict(), best_loss=best,
                              rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state() if cuda else None))
        log(**metrics)
        if checkpoint:
            commit()


if __name__ == '__main__':
    train(parser().parse_args())
