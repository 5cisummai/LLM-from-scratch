# Continued-pretraining mix (pilot)

This is a testable starting recipe, not a proven optimum. Keep all private local SFT pairs, instruction examples, and held-out evaluation prompts out of this corpus. The default 100M corpus contains 98M train tokens and 2M fresh validation tokens; quotas count BOS/EOS just as the pretraining mixer does.

| Training source | Weight | 100M corpus training tokens |
|---|---:|---:|
| FineWeb-Edu 100BT sample (new documents) | 20% | 19.6M |
| Cosmopedia v2 textbook-style synthetic explanations | 10% | 9.8M |
| GitHub Code Clean (permissive per-file allowlist only) | 25% | 24.5M |
| FineMath 4+ | 20% | 19.6M |
| English Wikipedia | 10% | 9.8M |
| Original pretraining TRAIN partition replay | 15% | 14.7M |

The educational/technical bias is intentional for a 174M base model. Reserve actual instruction SFT, FIM completion and preference training for after midtraining. Measure short factual tasks, math and simple code on a fixed held-out benchmark, before and after a 100M-token pilot; widen to 200M only if the comparison supports it. Data/corpus size is distinct from tokens processed during optimization. Reassess weights rather than presuming the chosen mix is "perfect".

## Build commands

At the repository root, with the existing training/data dependencies installed:

```bash
python -m scripts.prepare_midtrain --tokens 100M --dry-run
python -m scripts.prepare_midtrain --tokens 100M \
  --original-data data/tokenized/1000000000 \
  --base-checkpoint runs/100m-1b-42k/latest.pt \
  --output data/tokenized/midtrain-100m
```

The full original corpus is on Modal, so locally you need the matching corpus as well as weights. A separate CPU-only Modal prep entrypoint uses the existing volume, without launching training:

```bash
 .venv/bin/modal run -m scripts.modal_midtrain_data::main --tokens 100M \
  --original-data /storage/data/1000000000 \
  --checkpoint /storage/runs/100m-1b-42k/latest.pt
```

Use the completed base checkpoint (or a separately saved checkpoint from the same original training run). This command is a billable CPU preparation operation. Use the repo virtual environment’s current Modal client (the system client may not support the image builder). It writes `/storage/data/midtrain-100000000-seed2718` and refuses to replace existing outputs. Use `--hf-secret` if required. The builder requires the checkpoint's original manifest SHA256 and saved split to match the supplied corpus; it will fail rather than silently invent a split. It stages locally before publishing. The output is compatible with `TokenShards` and the existing uint32 little-endian format and pinned tokenizer. Train/validation cut is at exactly 98%, after EOS; validation comprises only fresh sources with the fresh-source weights renormalized.

The existing `--resume` intentionally rejects a changed manifest. The new `--init-from` flag explicitly loads model weights only into a new run, with fresh optimizer, scaler, RNG and LR schedule; it checks model configuration and records checkpoint provenance. Resume of the new run remains strict. Example launch (only when explicitly ready to train, not run by preparation):

```bash
.venv/bin/modal run --detach -m scripts.modal_train::midtrain \
  --data-path /storage/data/midtrain-100000000-seed2718 \
  --checkpoint /storage/runs/100m-1b-42k/checkpoint-58000.pt \
  --run-name midtrain-100m-58k-b32-s1024 --steps 2991 --batch-size 32 --seq-len 1024 --lr 0.0001 --save-every 250
```

32 × 1024 = 32,768 tokens/update (4/3 of the previous 48 × 512). 2,991 updates correspond to 98,009,088 sampled training tokens (sampling uses replacement, not an exhaustive epoch). If the requested size cannot fit the GPU, the conservative fallback is 24 × 1024 for 3,988 updates, with the same total token budget. The LR is a conservative pilot recommendation; full GPU fit/throughput at sequence length 1024 is unverified. No full GPU training was started by this change.

## Source quality, licensing and contamination

- [FineWeb-Edu card](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu): educationally classified filtered web, ODC-By; Common Crawl terms also apply. The 100BT sample differs from the original 10BT selection but can overlap.
- [SmolLM corpus](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus): Cosmopedia v2 only, ODC-By; synthetic textbook-style content can be incorrect. No claim that examples are SFT- or benchmark-free.
- [GitHub Code Clean](https://huggingface.co/datasets/codeparrot/github-code-clean): use the existing per-file license allowlist and `code.jsonl` provenance. Review original license/attribution and dataset obligations before redistribution.
- [FineMath](https://huggingface.co/datasets/HuggingFaceTB/finemath): filtered high-quality math (ODC-By). Not guaranteed ground truth or benchmark decontaminated.
- [Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia): preserve source attribution and review CC BY-SA/GFDL obligations.

Pinned original source revisions are retained except Cosmopedia v2's explicit pinned revision. A different deterministic file shuffle seed and first-128-token fingerprint filtering against **all** original documents (train and validation) reduce duplicate documents and catch many clipped-prefix repeats. The same fingerprint set prevents fresh train/validation duplicate prefixes; replay randomly samples existing complete original training documents only, skips shared original validation prefixes, and logs original offsets in `replay.jsonl`. This is not near-duplicate, semantic-contamination, or PII/secret detection: changed prefixes, overlapping subsequences, paraphrases, and benchmark examples may remain. Review data source rights and sample quality prior to model release. Keep the original validation as a fixed regression benchmark in addition to the fresh-only midtraining validation; never include either holdout in training.

Local checks: `python -m unittest discover -s tests -p 'test_midtrain_data.py' -v` and `python -m scripts.prepare_midtrain --tokens 100M --dry-run`. The synthetic test exercises actual staging/entrypoint implementation, source quotas, reproducibility, exact boundaries, original manifest mismatch, replay-only training and fresh-only validation, license filtering and duplicate filtering. Real streaming and full-corpus build are verified separately. `python -m unittest discover -s tests -p test_midtrain_init.py -v` exercises weights-only load, fresh update/token accounting, strict new-run resume and architecture mismatch.

Read-only CUDA-free post-build verification: `.venv/bin/modal run -m scripts.modal_midtrain_data::verify`. This checks actual replay slices against original records, counts and boundaries, code-license metadata, stored token IDs and prefix overlap, and reports coarse text-pattern proxies (not a rigorous quality score).

## Verified 100M pilot (2026-12-25)

Prepared on Modal CPU and committed to `/storage/data/midtrain-100000000-seed2718`. Independent read-only CPU verification passed (Modal app `ap-a3HMzBFPmudgAKWjTfsw5K`): the base checkpoint is step 60,000; the original manifest fingerprint is `9bedc893de259966000a30e2943268c79b4ee4f3af9811607c1bfe23a9577c56`; prepared corpus fingerprint is `21378667eb036e97fb2531fc32c76dc8beb9b4656f59c16a34b4b58e043ac281`. All 100,000,000 IDs and 10 shards were checked; 94,178 train and 2,048 validation docs; replay consists of 14,700,000 verified tokens from 14,702 original training documents, with no replay in validation. Zero fresh prefix matches to the original and no duplicate serialized prefix fingerprints were found. 14,194 accepted code documents passed the allowlist check. The builder rejected 2,304 duplicate candidates, 12,093 code records by license and 607 low/basic-filter records.

A coarse comparison of 100 sampled fresh document starts versus 100 random original training windows showed URL markers in 4 vs 11 windows, suspicious credential patterns in 0 vs 1, replacement characters in 0 vs 0. These are different sampling schemes and small descriptive checks, not a statistically rigorous measure of document quality; the actual evidence for higher suitability is the intentional increase in clean code, math and targeted educational text. A controlled model evaluation is still necessary. No GPU training was launched.

The selected initialization checkpoint is step **58,000**, not the later 60,000-step `latest.pt`. The two checkpoints use the identical verified original corpus manifest and saved split, so rebuilding the midtraining corpus is unnecessary. The 58K copy is uploaded separately; the original pretraining checkpoint is not changed.

Verified remote 58K checkpoint SHA256: `d273230c311ac8eb6dfa2a1e3dd20e20481adf69df1925eede4e7ea83663c0b2` (2,092,831,843 bytes). Both saved checkpoints remain on Modal. User-authorized training app `ap-ViUljIIqOsAke5Xnenojij` launched with 32 × 1024, CUDA FLA, compile, automatic BF16, fresh optimizer, 2,991 updates and 250-update checkpoint interval; see runtime logs for smoke/validation outcome.
