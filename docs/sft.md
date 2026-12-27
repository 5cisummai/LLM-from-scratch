# Full-parameter SFT on one L4

Run from the repository root. Check the base checkpoint, tokenizer, split hashes, context and token totals locally without training:

```bash
.venv/bin/python -m scripts.train_sft --check-data
.venv/bin/python -m unittest discover -s tests -p test_sft.py
```

The trainer reads only train and validation. Each example uses optional `System: …\n`, then `User: …\nAssistant:\n`, encoded together with BOS. Encode the reply separately with EOS. Only the reply and EOS contribute to loss. Use the same prefix at inference. Each batch is right-padded. The model is causal and shifts labels internally. Examples exceeding the checkpoint context are rejected.

One shuffled, length-bucketed pass uses all 30,000 examples, including the partial group. Defaults are 4 examples per microbatch and 8 microbatches per update. Gradients are normalized by the total number of supervised tokens in each update. All model parameters use fresh AdamW, peak LR 1e-5, 5% linear warmup, cosine decay to 10%, gradient clipping at 1. CUDA uses BF16 autocast and FLA. CPU uses FP32 and the slow reference recurrence for small smoke runs.

## Modal after review

The commands below transfer private examples and incur Modal charges. Check volume access before using them. Only stage these three files. The existing balanced checkpoint must be present at /storage/runs/midtrain-balanced-58k-b32-s1024/latest.pt on the same volume.

```bash
for file in train.jsonl validation.jsonl manifest.json; do
  .venv/bin/modal volume put club-llm-data "data/sft-screened-30k/$file" "/data/sft-screened-30k/$file" || break
done
.venv/bin/modal run -m scripts.modal_train::sft --run-name sft-v1 --stop-after 50
```

The first 50 updates are real training. Check metrics.jsonl for training loss, validation loss, elapsed compute seconds and peak allocated GPU bytes. The 20 private validation pairs are a noisy signal. Check long examples for memory headroom. If needed, start a fresh run with --batch-size 2 --grad-accum 16. Resume the original schedule after review:

```bash
.venv/bin/modal run --detach -m scripts.modal_train::sft --run-name sft-v1 --resume --stop-after 0
```

Use one writer per run directory. Every 100 updates and at pause/end, the trainer evaluates and commits /storage/runs/sft-v1. latest.pt includes optimizer and RNG for resume. best.pt contains the lowest validation-loss post-update weights. Compare with the step-zero baseline. Resume checks the original checkpoint digest, data, architecture and schedule. After an interruption, use latest.pt's step as authoritative since logs can contain retried steps. Keep the volume, logs and weights private.
