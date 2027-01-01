"""Stream Parquet documents into an interleaved, token-budgeted corpus."""
import hashlib
import json
import random
import sqlite3
import sys
import unicodedata
from array import array
from collections import Counter
from contextlib import closing
from fnmatch import fnmatchcase

from llm.tokenizer import REPO, REVISION, get_tokenizer


def budgets(config, target):
    if not 1_000_000 <= target <= 10_000_000_000:
        raise ValueError("Target must be between 1M and 10B tokens")
    weights = {k: v["weight"] for k, v in config.items()}
    if not weights or any(type(w) is not int or w <= 0 for w in weights.values()):
        raise ValueError("Supply positive integer weights")
    total = sum(weights.values())
    counts = {k: target * w // total for k, w in weights.items()}
    order = sorted(weights, key=lambda k: target * weights[k] % total, reverse=True)
    for k in order[:target - sum(counts.values())]:
        counts[k] += 1
    if min(counts.values()) < 3:
        raise ValueError("Each source needs at least three tokens")
    return counts


def documents(source, seed):
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, HfFileSystem

    repo, revision = source["repo"], source["revision"]
    paths = HfApi().list_repo_files(repo, repo_type="dataset", revision=revision)
    paths = sorted(p for p in paths if fnmatchcase(p, source["files"]))
    random.Random(seed).shuffle(paths)
    fs = HfFileSystem()
    column = source.get("column", "text")
    columns = [column]
    stackexchange = source.get("format") == "stackexchange"
    if stackexchange:
        columns = ["Title", "Body", "Answers"]
    if "licenses" in source:
        columns.extend(["license", "repo_name", "path"])
    for path in paths:
        print(f"Streaming {repo}/{path}", flush=True)
        with fs.open(f"datasets/{repo}@{revision}/{path}", "rb", block_size=4 << 20) as f:
            parquet = pq.ParquetFile(f)
            batches = parquet.iter_batches(source.get("batch_size", 128), columns=columns)
            for batch in batches:
                for row in batch.to_pylist():
                    if stackexchange:
                        answer = next((a for a in row["Answers"] or [] if a.get("IsAccepted") and a.get("Body")), None)
                        if answer and row["Body"]:
                            yield f"{row['Title'] or ''}\n\n{row['Body']}\n\n{answer['Body']}", {}
                        continue
                    yield row.pop(column), row


def clean(text):
    if not isinstance(text, str) or "\x00" in text or "\ufffd" in text:
        return None
    text = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    text = text.strip("\n")
    if len(text.strip()) < 100 or not any(c.isalpha() for c in text):
        return None
    return text


def build(config, target, output, seed=42, shard_size=10_000_000):
    quotas = budgets(config, target)
    tokenizer = get_tokenizer()
    output.mkdir(parents=True, exist_ok=False)
    stats = {k: Counter(tokens=0, documents=0) for k in config}
    streams = {k: documents(v, seed) for k, v in config.items()}
    shards = []
    buffer = array("I")
    if buffer.itemsize != 4:
        raise RuntimeError("Expected 32-bit unsigned integers")

    db = output / "seen.sqlite"
    with closing(sqlite3.connect(db)) as seen, (output / "code.jsonl").open("w") as log:
        seen.execute("CREATE TABLE seen (digest BLOB PRIMARY KEY) WITHOUT ROWID")
        written = 0
        while streams:
            # Pick the least complete source so the mix tracks quotas throughout.
            key = min(streams, key=lambda k: stats[k]["tokens"] / quotas[k])
            counts = stats[key]
            try:
                raw, metadata = next(streams[key])
            except StopIteration:
                raise RuntimeError(f"{key} exhausted after {counts['tokens']} of {quotas[key]} tokens") from None
            if "licenses" in config[key] and metadata["license"] not in config[key]["licenses"]:
                counts["license_skipped"] += 1
                continue
            text = clean(raw)
            if not text:
                counts["filtered"] += 1
                continue
            digest = hashlib.blake2b(text.encode(), digest_size=16).digest()
            if not seen.execute("INSERT OR IGNORE INTO seen VALUES (?)", (digest,)).rowcount:
                counts["duplicates"] += 1
                continue

            remaining = quotas[key] - counts["tokens"]
            # Bound tokenizer memory on books and unusually large web pages.
            if len(text) > 500_000:
                text = text[:500_000]
                counts["long_clipped"] += 1
            ids = tokenizer.encode(text, bos=True, eos=True)
            fraction = config[key].get("max_document_fraction", 1)
            limit = min(remaining, max(3, int(quotas[key] * fraction)))
            if len(ids) > limit:
                ids = ids[:limit - 1] + [tokenizer.eos_id]
                counts["token_clipped"] += 1
            if metadata:
                log.write(json.dumps(dict(metadata, offset=written, tokens=len(ids))) + "\n")
            counts["documents"] += 1
            counts["tokens"] += len(ids)
            written += len(ids)
            if quotas[key] - counts["tokens"] < 3:
                streams.pop(key).close()

            buffer.extend(ids)
            while len(buffer) >= shard_size or (buffer and not streams):
                size = min(len(buffer), shard_size)
                name = f"tokens-{len(shards):05d}.bin"
                with (output / name).open("wb") as f:
                    if sys.byteorder == "little":
                        f.write(memoryview(buffer)[:size])
                    else:
                        chunk = buffer[:size]
                        chunk.byteswap()
                        chunk.tofile(f)
                del buffer[:size]
                shards.append({"file": name, "tokens": size})
                seen.commit()
                print(f"Saved {name} ({written - len(buffer):,}/{target:,} tokens)", flush=True)
    db.unlink()
    manifest = {
        "target": target, "tokens": written, "dtype": "<u4", "seed": seed,
        "tokenizer": {"repo": REPO, "revision": REVISION},
        "sources": config, "quotas": quotas, "stats": stats, "shards": shards,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
