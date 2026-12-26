"""Build a deterministic continued-pretraining pilot, with train-only replay."""
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np

from llm.data.prepare import clean, documents
from llm.data.shards import TokenShards
from llm.tokenizer import REPO, REVISION, VOCAB_SIZE, get_tokenizer


def quotas(config, total):
    weights = {k: v['weight'] for k, v in config.items()}
    if not weights or any(type(w) is not int or w <= 0 for w in weights.values()):
        raise ValueError('Weights must be positive integers')
    denom = sum(weights.values())
    counts = {k: total * w // denom for k, w in weights.items()}
    order = sorted(weights, key=lambda k: total * weights[k] % denom, reverse=True)
    for k in order[:total - sum(counts.values())]:
        counts[k] += 1
    if min(counts.values()) < 3:
        raise ValueError('Each source needs at least 3 tokens')
    return counts


def plan(config, target):
    if not 1_000_000 <= target <= 10_000_000_000:
        raise ValueError('Target must be between 1M and 10B tokens')
    if [k for k, v in config.items() if v.get('kind') == 'original_train'] != ['replay']:
        raise ValueError('Exactly one replay source named replay is required')
    train = target * 98 // 100
    return quotas(config, train), quotas({k: v for k, v in config.items() if k != 'replay'}, target-train)


def fingerprint(ids):
    """Leading 128 IDs also catches most initially clipped original documents."""
    return hashlib.blake2b(np.asarray(ids[:128], dtype='<u4').tobytes(), digest_size=16).digest()


def index_original(original):
    train_docs, original_keys, validation_keys = [], set(), set()
    start = 0
    for offset in range(0, original.size, 1_000_000):
        end = min(original.size, offset + 1_000_000)
        for eos in np.flatnonzero(original.read(offset, end) == 1):
            stop = offset + int(eos) + 1
            if stop-start < 3 or original.read(start, start+1)[0] != 0:
                raise ValueError('Original corpus is not BOS/EOS document delimited')
            ident = fingerprint(original.read(start, min(start+128, stop)))
            original_keys.add(ident)
            if stop <= original.split:
                train_docs.append((start, stop, ident))
            elif start >= original.split:
                validation_keys.add(ident)
            else:
                raise ValueError('Original validation split crossed a document')
            start = stop
    if start != original.size:
        raise ValueError('Original corpus ended without EOS')
    return train_docs, original_keys, validation_keys


class Writer:
    def __init__(self, out, shard_size):
        self.out, self.shard_size = out, shard_size
        self.buffer, self.shards, self.size = [], [], 0
        self.pending = 0

    def add(self, ids):
        ids = np.asarray(ids, dtype='<u4')
        while len(ids):
            n = min(len(ids), self.shard_size-self.pending)
            self.buffer.append(ids[:n].copy())
            self.pending += n
            self.size += n
            ids = ids[n:]
            if self.pending == self.shard_size:
                self.flush()

    def flush(self):
        if not self.pending:
            return
        name = f'tokens-{len(self.shards):05d}.bin'
        with (self.out/name).open('wb') as f:
            for piece in self.buffer:
                f.write(piece.tobytes())
        self.shards.append({'file': name, 'tokens': self.pending})
        self.buffer, self.pending = [], 0


def fit(ids, remaining):
    # A whole document or a BOS/body/EOS prefix. Never strand 1-2 tokens.
    n = min(len(ids), remaining)
    if remaining-n in (1, 2):
        n = remaining-3
    if n < 3:
        return None
    return ids if n == len(ids) else np.concatenate((ids[:n-1], [1]))


def build_midtrain(config, target, output, original_dir, original_split, original_manifest,
                   seed=2718, shard_size=10_000_000, seq_len=512):
    train_quota, val_quota = plan(config, target)
    original = TokenShards(original_dir, seq_len, split=original_split)
    if original.fingerprint != original_manifest:
        raise ValueError('Original corpus does not match checkpoint manifest')
    docs, original_keys, validation_keys = index_original(original)
    random.Random(seed).shuffle(docs)
    replay = iter(docs)
    tokenizer = get_tokenizer()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    writer = Writer(output, shard_size)
    streams = {k: documents(v, seed+index) for index, (k, v) in enumerate(config.items()) if k != 'replay'}
    accepted = set()
    excerpt_rng = random.Random(seed + 100_003)
    all_stats = {}
    with (output/'code.jsonl').open('w') as log, (output/'replay.jsonl').open('w') as replay_log:
        for phase, budget in [('train', train_quota), ('validation', val_quota)]:
            stats = {k: Counter(tokens=0, documents=0) for k in budget}
            while pending := [k for k, n in budget.items() if stats[k]['tokens'] < n]:
                k = min(pending, key=lambda k: stats[k]['tokens']/budget[k])
                counts = stats[k]
                try:
                    if k == 'replay':
                        start, stop, ident = next(replay)
                        if ident in validation_keys or ident in accepted:
                            counts['duplicates'] += 1
                            continue
                        ids = original.read(start, stop)
                        metadata = {'start': start, 'stop': stop}
                    else:
                        raw, metadata = next(streams[k])
                        if 'licenses' in config[k] and metadata['license'] not in config[k]['licenses']:
                            counts['license_skipped'] += 1
                            continue
                        text = clean(raw)
                        if not text:
                            counts['filtered'] += 1
                            continue
                        ids = np.asarray(tokenizer.encode(text[:500_000], bos=True, eos=True), dtype='<u4')
                        ident = fingerprint(ids)
                        if ident in original_keys or ident in accepted:
                            counts['duplicates'] += 1
                            continue
                except StopIteration:
                    raise RuntimeError(f'{phase}/{k} exhausted at {counts["tokens"]}/{budget[k]} tokens') from None
                if len(ids) < 3 or ids[0] != 0 or ids[-1] != 1 or np.max(ids) >= VOCAB_SIZE:
                    counts['filtered'] += 1
                    continue
                # Bound individual books so a handful cannot dominate narrative prose.
                # Fingerprint the source before excerpting, and check the serialized prefix too.
                cap = config[k].get('max_document_tokens')
                if cap is not None and len(ids) > cap:
                    if cap < 3:
                        raise ValueError('max_document_tokens must be at least 3')
                    if config[k].get('interior_excerpt'):
                        start = excerpt_rng.randint(1, len(ids)-cap+1)
                        ids = np.concatenate(([0], ids[start:start+cap-2], [1])).astype('<u4')
                    else:
                        ids = np.concatenate((ids[:cap-1], [1])).astype('<u4')
                    counts['document_capped'] += 1
                candidate = fit(ids, budget[k]-counts['tokens'])
                if candidate is None:
                    counts['filtered'] += 1
                    continue
                output_ident = fingerprint(candidate)
                if k != 'replay' and (output_ident in original_keys or output_ident in accepted):
                    counts['duplicates'] += 1
                    continue
                accepted.add(ident)
                accepted.add(output_ident)
                if len(candidate) != len(ids):
                    counts['token_clipped'] += 1
                if k == 'replay':
                    replay_log.write(json.dumps(dict(metadata, offset=writer.size, tokens=len(candidate)))+'\n')
                elif metadata:
                    log.write(json.dumps(dict(metadata, source=k, split=phase, offset=writer.size, tokens=len(candidate)))+'\n')
                writer.add(candidate)
                counts['tokens'] += len(candidate)
                counts['documents'] += 1
            all_stats[phase] = stats
            print(f'{phase}: {writer.size:,} cumulative tokens', flush=True)
    writer.flush()
    for s in streams.values():
        s.close()
    manifest = {'target': target, 'tokens': writer.size, 'dtype': '<u4', 'seed': seed,
                'tokenizer': {'repo': REPO, 'revision': REVISION}, 'sources': config,
                'quotas': {'train': train_quota, 'validation': val_quota}, 'stats': all_stats,
                'split': sum(train_quota.values()), 'original_manifest': original.fingerprint,
                'original_train_split': original.split, 'shards': writer.shards}
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    return manifest
