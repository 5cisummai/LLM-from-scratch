"""Read-only structural and basic quality QA of an existing midtraining corpus."""
import argparse
import hashlib
import json
import random
import re
from pathlib import Path

import numpy as np
import torch

from llm.data.midtrain import fingerprint, index_original
from llm.data.shards import TokenShards
from llm.tokenizer import VOCAB_SIZE, get_tokenizer


def verify(data_dir, original_dir, checkpoint, samples=100):
    data_dir, original_dir = Path(data_dir), Path(original_dir)
    manifest = json.loads((data_dir/'manifest.json').read_text())
    state = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    original_split, original_hash, base_step = state['settings']['split'], state['settings']['manifest'], state['step']
    del state
    original = TokenShards(original_dir, 1024, split=original_split)
    corpus = TokenShards(data_dir, 1024)
    assert original.fingerprint == original_hash == manifest['original_manifest']
    assert original.split == manifest['original_train_split']
    assert corpus.split == manifest['split'] == corpus.size*98//100
    assert corpus.size == manifest['tokens'] == manifest['target']
    assert sum(manifest['quotas']['train'].values()) == corpus.split
    assert sum(manifest['quotas']['validation'].values()) == corpus.size-corpus.split
    assert 'replay' not in manifest['quotas']['validation']
    for split, q in manifest['quotas'].items():
        for k, expected in q.items():
            assert manifest['stats'][split][k]['tokens'] == expected
    replay_offsets = set()
    replay_tokens = 0
    for line in (data_dir/'replay.jsonl').read_text().splitlines():
        row = json.loads(line)
        a,b,o,n = [row[k] for k in ('start','stop','offset','tokens')]
        assert 0 <= a < b <= original_split and 0 <= o < o+n <= corpus.split and n<=b-a
        expected = original.read(a,a+n).copy(); expected[-1] = 1
        assert np.array_equal(corpus.read(o,o+n), expected)
        assert o not in replay_offsets
        replay_tokens += n; replay_offsets.add(o)
    assert replay_tokens == manifest['quotas']['train']['replay']
    code_count = 0
    for line in (data_dir/'code.jsonl').read_text().splitlines():
        row = json.loads(line); assert row['license'] in manifest['sources']['code']['licenses']
        code_count += 1
    # Independent scan of serialized document boundaries and token ID range.
    _, orig_keys, _ = index_original(original)
    keys = set(); doc_starts = []; start = 0; replay_count = 0; original_prefix_matches = 0
    for offset in range(0,corpus.size,1_000_000):
        end = min(corpus.size,offset+1_000_000); block = corpus.read(offset,end)
        assert int(block.max()) < VOCAB_SIZE
        for pos in np.flatnonzero(block==1):
            stop=offset+int(pos)+1
            assert stop-start>=3 and corpus.read(start,start+1)[0]==0
            assert not start<corpus.split<stop
            key=fingerprint(corpus.read(start,min(start+128,stop)))
            if start in replay_offsets:
                replay_count+=1
            elif key in orig_keys:
                original_prefix_matches+=1
            if key in keys:
                # In the improbable case that clipped short docs collide, report rather than hide it.
                raise ValueError('Serialized documents share a duplicate leading fingerprint')
            keys.add(key); doc_starts.append((start,stop)); start=stop
    assert start==corpus.size and replay_count==len(replay_offsets)
    # Corpus build filters pre-clipped source fingerprints; this checks actual output again.
    assert original_prefix_matches==0, f'{original_prefix_matches} fresh documents match original prefixes'
    tokenizer=get_tokenizer(); rng=random.Random(7712)
    def proxies(shards, windows):
        chars=words=0; alpha=0; suspicious=0; urls=0; replacement=0; code_like=0
        for a,b in windows:
            ids=shards.read(a,min(b,a+512)).tolist()
            text=tokenizer.decode([i for i in ids if i not in (0,1)])
            chars+=len(text); words+=len(text.split()); alpha+=sum(c.isalpha() for c in text)
            suspicious+=bool(re.search(r'(?i)(?:sk-[a-z0-9_-]{20,}|api[_-]?key\s*[:=]|password\s*[:=])',text))
            urls+=bool(re.search(r'https?://',text)); replacement+='\ufffd' in text
            code_like+=bool(re.search(r'\b(?:import|def|class|function|return|const)\b|[{};]',text))
        return dict(samples=len(windows),chars=chars,words=words,alpha_fraction=round(alpha/max(chars,1),3),
                    urls=urls,replacement_char_windows=replacement,suspicious_pattern_windows=suspicious,code_like_windows=code_like)
    fresh=[(a,b) for a,b in doc_starts if a not in replay_offsets and a<corpus.split]
    mids=rng.sample(fresh,min(samples,len(fresh)))
    # Random original training windows are an approximate contrast, not a labeled quality benchmark.
    originals=[(a,a+512) for a in [rng.randrange(0,original_split-512) for _ in range(samples)]]
    return dict(base_step=base_step,original_manifest=original_hash,corpus_manifest=corpus.fingerprint,
                tokens=corpus.size,split=corpus.split,shards=len(corpus.parts),replay_tokens=replay_tokens,
                replay_documents=replay_count,code_documents=code_count,documents=len(doc_starts),
                fresh_original_prefix_matches=original_prefix_matches,proxies=dict(mid_fresh=proxies(corpus,mids),original=proxies(original,originals)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True); p.add_argument('--original-data',required=True);p.add_argument('--checkpoint',required=True)
    a=p.parse_args(); print(json.dumps(verify(a.data,a.original_data,a.checkpoint),indent=2))
