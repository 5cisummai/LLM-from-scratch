"""Random-access batches from prepare_data's ordered uint32 shards."""
import hashlib
import json
from bisect import bisect_right
from pathlib import Path

import numpy as np
import torch

from llm.tokenizer import REPO, REVISION, VOCAB_SIZE, DeepSeekTokenizer


class TokenShards:
    def __init__(self, directory, length, *, split=None):
        root = Path(directory)
        raw = (root / "manifest.json").read_bytes()
        self.fingerprint = hashlib.sha256(raw).hexdigest()
        manifest = json.loads(raw)
        if manifest["dtype"] != "<u4" or manifest["tokenizer"] != {
            "repo": REPO, "revision": REVISION
        }:
            raise ValueError("Unexpected token format or tokenizer revision")
        self.length = length
        self.starts, self.parts = [], []
        self.size = 0
        for shard in manifest["shards"]:
            path = root / shard["file"]
            if shard["tokens"] <= 0 or path.stat().st_size != 4 * shard["tokens"]:
                raise ValueError(f"Invalid shard size: {path}")
            self.starts.append(self.size)
            self.parts.append(np.memmap(path, mode="r", dtype="<u4"))
            self.size += shard["tokens"]
        if self.size != manifest["tokens"] or self.size < 2 * length:
            raise ValueError("Inconsistent or insufficient token count")

        if split is not None:
            if type(split) is not int or not length <= split <= self.size - length:
                raise ValueError("Saved train/validation split is too small for this sequence length")
            if int(self.read(split - 1, split)[0]) != DeepSeekTokenizer.eos_id:
                raise ValueError("Saved train/validation split is not a document boundary")
            self.split = split
            return

        # Reserve approximately the last 2%, moving left to a document boundary.
        end = min(self.size - length, self.size * 98 // 100)
        while end >= length:
            start = max(length - 1, end - 65536)
            boundaries = np.flatnonzero(self.read(start, end) == DeepSeekTokenizer.eos_id)
            if boundaries.size:
                self.split = start + int(boundaries[-1]) + 1
                break
            end = start
        else:
            raise ValueError("Need separate complete training and validation documents")

    def read(self, start, end):
        pieces = []
        while start < end:
            i = bisect_right(self.starts, start) - 1
            offset = start - self.starts[i]
            piece = self.parts[i][offset:offset + end - start]
            pieces.append(piece)
            start += len(piece)
        return pieces[0] if len(pieces) == 1 else np.concatenate(pieces)

    def batch(self, batch_size, generator, device, *, validation=False):
        lo, hi = (self.split, self.size) if validation else (0, self.split)
        starts = torch.randint(lo, hi - self.length + 1, (batch_size,), generator=generator)
        rows = np.stack([self.read(i, i + self.length) for i in starts.tolist()])
        if rows.max() >= VOCAB_SIZE:
            raise ValueError("Token outside DeepSeek vocabulary")
        return torch.from_numpy(rows.astype(np.int64)).to(device)
