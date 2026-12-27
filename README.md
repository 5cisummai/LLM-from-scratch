# LLM from scratch

Our ML club is building a language model from random weights. We're aiming for a useful 2–4B parameter model trained on 100B tokens, with a 1B milestone along the way.

## Where work belongs

| Path | Contents |
| --- | --- |
| `llm/model/` | Transformer layers and model definition |
| `llm/tokenizer/` | DeepSeek V4 encoding and decoding |
| `llm/data/` | Filtering, deduplication, packing and data loaders |
| `llm/training/` | Training loops, optimization, checkpointing and resume |
| `llm/evaluation/` | Held-out loss and task evaluations |
| `llm/inference/` | MLX model, export loading and text generation |
| `llm/export/` | Checkpoint conversion to Hugging Face model directories |
| `configs/model/` | Architecture settings for each model size |
| `configs/data/` | Dataset versions, mixture weights and tokenizer references |
| `configs/runs/` | Model and data config references, token budgets, seeds and training settings |
| `scripts/` | Short command-line entry points that call the package |
| `tests/` | Small deterministic tests with synthetic inputs |
| `docs/` | Design decisions, data sources, licenses and experiment reports |

Keep the same model and training code across sizes. Change the configuration as we scale.

## Local storage

Git ignores the top-level `data/` and `runs/` directories. Create them after cloning with
`mkdir -p data/{raw,processed,tokenized} runs` in Bash or Zsh.

Keep source downloads in `data/raw/`, cleaned documents in `data/processed/` and token shards in `data/tokenized/`. Save checkpoints, metrics and the resolved configuration under `runs/<run-name>/`. Record the Git revision and dataset and tokenizer versions with each run. Back up important outputs to shared storage.

## Prepare pretraining data in Colab

Use a CPU runtime. Run this cell once after the pipeline is on GitHub. If you
already have the project open, start with the install line in the project root.

```python
!git clone https://github.com/5cisummai/LLM-from-scratch.git
%cd /content/LLM-from-scratch
%pip install -q -r requirements-data.txt
!python -m scripts.prepare_data --tokens 1M --output /content/corpus
```

To download a small completed corpus from Colab, run a second cell.

```python
from google.colab import files
import shutil
files.download(shutil.make_archive("/content/corpus", "zip", "/content/corpus"))
```

The default and minimum are 1M tokens. Use `--tokens 50M`, `--tokens 1.5B`
or a plain count up to 10B. Preview with `--dry-run`. Choose a fresh output
directory each time. The default is `data/tokenized/<count>`. For larger runs,
write directly to persistent storage. Token files alone take 4 GB per billion
tokens, plus temporary SQLite, metadata and read buffers. The target controls
retained tokens. Network traffic depends on Parquet reads and discarded rows.
Interrupted runs cannot resume. A 10B run may exceed Colab session limits.

Change relative integer weights or add a Parquet source in
[`configs/data/pretrain.yaml`](configs/data/pretrain.yaml), or pass another
file with `--config`. Each entry specifies a Hugging Face dataset, commit,
file glob and optional text column (default `text`). The default mix uses
45% FineWeb-Edu, 20% FineWeb, 15% GitHub Code Clean, 10% FineMath,
5% English Wikipedia and 5% English Project Gutenberg. The code source
includes documentation files and uses repository license labels. It avoids
the separate access and blob retrieval required by
[The Stack v2](https://huggingface.co/datasets/bigcode/the-stack-v2).
Review source terms, book copyright status and attribution obligations before
use or redistribution. The filters do not verify individual file rights.

The script shuffles file order with `--seed` (default 42), streams rows,
normalizes Unicode and line endings, rejects short or malformed text and
deduplicates normalized documents across sources using a disk-backed hash
index. It clips documents at 500,000 characters and limits each book to 10%
of the prose budget. It interleaves documents by quota progress, counts BOS
and EOS, and clips the final document to fit. Up to two tokens per source
may remain unused. Exhausting a source raises an error. There is no fuzzy
deduplication, personal data removal or validation split yet.

A completed run has a `manifest.json` with source revisions, tokenizer,
counts, filtering statistics and ordered shards. Each `.bin` holds up to 10M
little-endian uint32 IDs without a header. Documents may cross shard boundaries.
`code.jsonl` records repository, path, license label and global token offsets.
Read the first shard without loading the entire file into RAM.

```python
import numpy as np
ids = np.memmap("/content/corpus/tokens-00000.bin", dtype="<u4", mode="r")
print(ids[:16])
```

## First Light 174M v0.1

The first pretrained model is **First Light 174M v0.1 Pretrained**, formal id `first-light-174m-v0.1-pretrained`.
It is the original pretrained checkpoint, with 174,393,232 parameters. It is not
instruction-tuned.

The first midtraining experiment is **First Light 174M v0.1 Base-0**, formal id `first-light-174m-v0.1-base-0`.
The frozen base for v0.1 post-training is **First Light 174M v0.1 Base**, formal id
`first-light-174m-v0.1-base`. It branches directly from the step 58,000 pretrained
checkpoint and uses the balanced 98M-token training mix. Both are preserved.
v0.1 Base is the default for local generation and evaluation.

The v0.1 family includes the following experimental post-training variants:

- **First Light 174M v0.1 SFT · Epoch 1** — `first-light-174m-v0.1-sft-epoch-1`.
- **First Light 174M v0.1 SFT · Epoch 2** — `first-light-174m-v0.1-sft-epoch-2`.
- **First Light 174M v0.1 Distill** — `first-light-174m-v0.1-distill`.
- **First Light 174M v0.1 DPO Pilot** — `first-light-174m-v0.1-dpo-pilot`.

Internal stage keys and checkpoint/run paths retain their original names for
reproducibility; only public model identities and metadata change.

## Looped decoders

Pass `--model configs/model/300m-looped.yaml` or `--model configs/model/2b-looped.yaml`
to `scripts.train`. Both presets reuse one core with a learned projection of the
current state and the prelude output. The initial state is the prelude output.
The 300M preset keeps separate KV caches per iteration. The 2B preset reuses
each core attention layer's first-pass keys and values. Both keep independent
DeltaNet memory and convolution history at every depth.

| Effort | Iterations | 300M effective layers | 2B effective layers |
| --- | ---: | ---: | ---: |
| Instant or Minimal | 1 | 8 | 16 |
| Low | 2 | 12 | 24 |
| Medium (default) | 3 | 16 | 32 |
| High | 4 | 20 | 40 |
| Max | 5 | 24 | 48 |

Pretraining samples one depth per optimizer update with probabilities of
10%, 20%, 40%, 20% and 10%. Use `--checkpoint-core` to trade recomputation for
lower activation memory. Validation evaluates all five depths on the same
batches and logs `val/loss_iterations_1` through `val/loss_iterations_5`.
The main loss and perplexity use the configured default depth.

After exporting a looped checkpoint, choose an effort by name or number.

```bash
python -m scripts.generate runs/300m-looped/hf --effort high --prompt "Explain gravity"
python -m scripts.generate runs/300m-looped/hf --iterations 4 --prompt "Explain gravity"
```

In PyTorch or MLX use `model(input_ids, num_iterations=4)`. Cached calls inherit
the initial depth. Start a fresh cache to change effort.

## Export a checkpoint

Training checkpoints keep optimizer state for resume. To write a serving copy with
weights, architecture settings and the pinned tokenizer:

```bash
python -m scripts.export runs/midtrain-balanced-58k-b32-s1024/latest.pt
```

This writes `runs/midtrain-balanced-58k-b32-s1024/hf/` with `config.json`, `model.safetensors` and the
tokenizer files. Reload it with `llm.export.load_huggingface`. Pass
`backend="torch"` when loading on a machine without the CUDA FLA kernels. GGUF
and vLLM need architecture support for the attention and DeltaNet hybrid, so
start from this Hugging Face directory once that support exists.

On Apple Silicon, run the exported model with MLX:

```bash
python -m scripts.generate runs/midtrain-balanced-58k-b32-s1024/hf --prompt "The history of mathematics" --temperature 0
```

## Evaluate the base model

Stock Hugging Face, vLLM and `lm-eval` loaders cannot run this architecture yet.
Use the local zero-shot harness instead. Install the eval extra once:

```bash
uv sync --extra mlx --extra eval
```

Then score First Light 174M v0.1 Base on the usual small-model suite:

```bash
python -m scripts.eval runs/midtrain-balanced-58k-b32-s1024/hf
```

The default tasks are HellaSwag (`acc_norm`), PIQA (`acc`), ARC-Easy (`acc`) and
LAMBADA (`acc`). Add `--limit 32` for a short check. These are likelihood
comparisons, not chat or instruction tests. Chance is 25% on HellaSwag and
ARC-Easy, 50% on PIQA, and near 0% on LAMBADA. Math, code and MMLU-style
exams are not informative for this base checkpoint.

## Run a fresh training job on Modal

See [Modal setup and training](docs/modal.md) for workspace selection, a small
initial run, persistent checkpoints, resume and estimated charges.

## Train and monitor a first run

Upload [train_colab.ipynb](train_colab.ipynb) to Colab and select **Runtime → Run all**,
or run the following from the repository root with Python 3.11+.

```bash
python -m pip install -r requirements-train.txt
python -m scripts.prepare_data --tokens 1M
python -m scripts.train --model configs/model/tiny.yaml --data data/tokenized/1000000 \
    --run-dir runs/tiny-01 --steps 100 --batch-size 2 --seq-len 64 --grad-accum 2
```

Skip preparation if the corpus already exists. Use `--data /content/corpus`
if you followed the Colab preparation example above. In another terminal run
`tensorboard --logdir runs`. For a quick learning check, add `--overfit` and use a new
run directory. Loss on a repeated batch should fall. Validation uses different
documents. Run `python -m scripts.train --help` for all options.

- One step updates AdamW after accumulating the requested microbatches. The example
  processes 256 input tokens per step and predicts 252 next tokens. Random windows
  are sampled with replacement and can span documents or files. About 2% of the
  corpus is held out at the last document boundary before the cutoff. Validation
  uses fixed random windows from that split. Perplexity excludes auxiliary MTP loss.
- Automatic precision uses FP32 on CPU, BF16 on supported CUDA devices and scaled
  FP16 on other CUDA GPUs. Start with short sequences. The reference recurrence
  and full vocabulary logits are expensive. Reduce batch size or sequence length
  if memory is tight. Increase accumulation to maintain the effective batch size.
- Training logs include mean loss over the logging interval, the latest pre-clipping
  gradient norm, learning rate, tokens processed, training throughput and CUDA
  memory when available. Greedy samples use the inference cache at evaluation.
  Use `--sample-tokens 0` to skip tokenizer downloads for preprocessed data.
- The trainer writes settings, a copy of the corpus manifest, TensorBoard events
  and a rolling `latest.pt` checkpoint. The default save and evaluation interval
  is 25 updates. Keep the run on persistent storage in Colab. A fresh run will
  refuse to overwrite an existing one. Only load trusted checkpoints.
- To test recovery, append `--stop-after 50` to the training command. Then rerun
  the same command with `--resume` in place of `--stop-after 50`. Keep the original
  total steps, precision, model, corpus and optimizer settings so the warmup and
  cosine schedule continue correctly. The checkpoint restores model, optimizer,
  gradient scaler and RNG state. Sampling is keyed to the update number. CUDA
  kernels can still introduce numerical differences.

## Optimized CUDA training

The Colab notebook offers the FLA backend on CUDA, installs
`flash-linear-attention` and checks its outputs and gradients against the reference
before starting. The check times forward and backward with a small vocabulary.
Actual end-to-end throughput can differ. Initial kernel compilation may be slow.
Uncheck `optimized_backend` to use the reference backend.

For the command line, install `pip install 'flash-linear-attention>=0.4,<0.5'`,
then run `python -m scripts.check_fla --model configs/model/200m.yaml` on a
BF16 CUDA GPU. Select `--backend fla` when training. For an existing checkpoint,
add `--resume --allow-backend-change` and keep the original training settings.
Backend changes can cause numerical differences. Compare the measured training
tokens per second after warmup. The CUDA optimizer uses fused AdamW.

The notebook embeds its optimization files in the first cell so an uploaded copy
works before the changes are pushed. Upload a new notebook after changing those files.

## Run the model

Use Python 3.11+ with the dependencies in `pyproject.toml`. From the repository root, run
`uv sync` and activate the environment with `source .venv/bin/activate`.

```python
import torch
from llm.model import LanguageModel, ModelConfig
from llm.tokenizer import get_tokenizer

config = ModelConfig.from_yaml("configs/model/tiny.yaml")
model = LanguageModel(config)

tokenizer = get_tokenizer()
tokens = tokenizer.encode("Hello, world!", bos=True, eos=True)
ids = torch.tensor([tokens])
result = model(ids, labels=ids)
result.loss.backward()

model.eval()
with torch.inference_mode():
    prefix = model(ids, use_cache=True)
    token = prefix.logits[:, -1:].argmax(dim=-1)
    step = model(token, cache=prefix.cache)
```

Pass unshifted labels. The model shifts targets internally and ignores labels equal to
`-100`. Use contiguous, unpadded sequences. Ignoring labels does not mask attention
or reset recurrent state. Start each independent sequence with a fresh cache.

### Review and experiments

- Run `python -m scripts.count_parameters` to inspect every preset on the meta device without allocating the weights.
- Run `python -m unittest discover -s tests -v` for model checks.
- Start with `configs/model/tiny.yaml`. Presets are independent, and each layer in the repeated pattern has its own weights. SwiGLU and pre-RMSNorm are fixed. Set `layer_pattern: [attention]` for the Transformer baseline.
- Set `mtp.enabled: true` to add future prediction adapters. The loss adds the mean auxiliary cross-entropy times `loss_weight`. Head zero predicts t+2. Pass `return_mtp=True` for draft logits. Speculative verification is separate.
- All presets inherit the same 129,280-token DeepSeek V4 vocabulary from `llm/tokenizer`. The first call to `get_tokenizer()` downloads a pinned [DeepSeek V4 Flash tokenizer](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/tokenizer.json) into the Hugging Face cache. Subsequent runs can use it offline. Re-tokenize any data encoded with the previous vocabulary. No model weights or login are needed. Use `tokenizer.decode(tokens[1:-1])` to decode the example without its boundary tokens. Store token IDs as uint32, since uint16 cannot hold all IDs.
- Preset filenames describe the original size targets. In particular, the 10m preset now has about 38M parameters due to the larger embedding table. Run the parameter counter for exact sizes.

### Backends and limits

The default `torch` recurrence is a readable per-token reference for short tests.
It retains intermediate states in training and is impractical for 8K pretraining.
On a compatible CUDA machine install `uv sync --extra cuda`, select `backend: fla`
and use BF16 autocast for the chunked recurrence. Full attention uses PyTorch SDPA
with automatic kernel selection. Run the optional GPU parity test before scaling up.
The model returns full vocabulary logits and grows the KV cache by concatenation.
Profile memory and throughput before scheduling large runs. No weights are pretrained.

### Extending a run

Resume with the original settings and a higher total step target, for example
--resume --extend --steps 100000. The new cosine schedule starts at the last
saved learning rate and decays toward 10% of the original peak. If it already
reached that floor, the rate stays constant. If interrupted, resume with the
same total and omit --extend. Keep other settings unchanged. The notebook uses
resume_run and extend_run. The checkpoint must be in persistent storage.

To change batch size on resume, use --allow-batch-change and the new --batch-size.
The existing learning-rate schedule remains step-based. Checkpoints track cumulative
input tokens. For old checkpoints, the prior total assumes their saved batch size
was used for all earlier steps. This assumption fails for manually edited checkpoints.

Use --allow-seq-len-change with --resume to change sequence length. The saved
train/validation boundary is preserved and both splits must fit the new length.
The token count tracks both lengths and the learning-rate schedule remains step-based.
Validation windows differ after a length change, so compare metrics cautiously.
