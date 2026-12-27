"""Count private candidate examples locally without printing conversation text."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from llm.tokenizer import get_tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("data/sft/privacy-screened-v1/sources"))
    args = parser.parse_args()
    tokenizer = get_tokenizer()
    groups = defaultdict(list)
    for path in sorted(args.root.rglob("*.jsonl")):
        if path.stem not in {"train", "validation", "test", "teacher-prompts-only"}:
            continue
        counts = Counter()
        for i, line in enumerate(path.read_text().splitlines(), 1):
            messages = json.loads(line)["messages"]
            prompt_only = path.stem == "teacher-prompts-only"
            roles = ["user"] if prompt_only else ["user", "assistant"]
            if [m["role"] for m in messages] != roles or any(not m["content"].strip() for m in messages):
                raise ValueError(f"Unexpected conversation at {path}:{i}")
            prompt = " ".join(messages[0]["content"].casefold().split())
            if prompt_only:
                counts["prompts"] += 1
                groups[prompt].append((path.stem, None, 0))
                continue
            prefix = "User: " + messages[0]["content"] + "\nAssistant:\n"
            answer = messages[1]["content"]
            n = len(tokenizer.encode(prefix, bos=True, eos=False))
            length = n + len(tokenizer.encode(answer, bos=False, eos=True))
            counts["pairs"] += 1
            counts["over_1024"] += length > 1024
            counts["over_2048"] += length > 2048
            groups[prompt].append((path.stem, answer, length))
        print(path.relative_to(args.root), dict(counts))

    totals = Counter()
    for rows in groups.values():
        pairs = [(split, answer, size) for split, answer, size in rows if answer is not None]
        if not pairs:
            totals["unique_prompt_only"] += 1
            continue
        totals["unique_paired_prompts"] += 1
        totals["duplicate_pair_rows"] += len(pairs) - 1
        totals["also_prompt_only"] += len(rows) > len(pairs)
        splits = {split for split, _, _ in pairs}
        totals["cross_split"] += len(splits) > 1
        if splits == {"train"} and len({a for _, a, _ in pairs}) == 1:
            totals["train_only_unambiguous_under_or_at_2048"] += pairs[0][2] <= 2048
    print(dict(totals))


if __name__ == "__main__":
    main()
