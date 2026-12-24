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
| `llm/inference/` | Text generation and sampling |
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

## First milestone

Train a tiny model on one batch until loss drops, save a checkpoint, reload it and generate text. Verify that resumed training matches an uninterrupted run before increasing the token budget.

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
