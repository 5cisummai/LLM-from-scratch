# Pretraining data

Run from the repository root after [setup](../README.md#quick-start).
The default mix is [pretrain](../configs/data/pretrain.yaml). For the looped
experiment, preview [Stage 1](../configs/data/stage1.yaml) with this command.

```bash
python -m scripts.prepare_data --config configs/data/stage1.yaml --tokens 1M \
  --output data/tokenized/stage1-1000000 --dry-run
```

Remove `--dry-run` to build it. Pass the same directory to training with `--data`.

| Source | Default | Stage 1 |
| --- | ---: | ---: |
| FineWeb-Edu | 45% | 32% |
| FineWeb | 20% | 0% |
| GitHub Code Clean | 15% | 28% |
| FineMath | 10% | 18% |
| English Wikipedia | 5% | 0% |
| English Project Gutenberg | 5% | 12% |
| Stack Overflow | 0% | 10% |

Stage 1 pairs each Stack Overflow title and question with its accepted answer.
Questions without an accepted answer are skipped. Code filtering uses repository
license labels. Check attribution, file licenses and book copyright before reuse.

## Storage and reproducibility

- Request 1M to 10B tokens. Both mixes default to `data/tokenized/<count>`, so
  choose a fresh output path for each mix. Interrupted builds cannot resume.
- The pipeline shuffles files with seed 42, normalizes text and removes exact
  duplicates across sources. It does not remove personal data or near duplicates.
- The [DeepSeek V4 tokenizer](../llm/tokenizer/) downloads on first use.
  Its 129,280 IDs require more than 16 bits. Budget 4 GB per billion tokens
  plus temporary SQLite storage and metadata.
- Read `manifest.json` for revisions, counts and shard order. Each shard stores
  little-endian uint32 IDs. Documents can cross shards. `code.jsonl` records
  repository, path, license and token offsets.

## Colab

In a CPU runtime, save large builds to persistent storage.

```python
!git clone https://github.com/5cisummai/LLM-from-scratch.git
%cd /content/LLM-from-scratch
%pip install -q -r requirements-data.txt
!python -m scripts.prepare_data --tokens 1M --output /content/corpus
```
