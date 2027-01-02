# LLM from scratch

Our ML club is training language models from scratch. We started with First Light
174M and aim to train a 2B model by mid-2027. Our next experiment tests whether
repeating a shared set of layers is worth the extra compute.

| Model | Architecture | Status |
| --- | --- | --- |
| [First Light 174M](docs/models.md#first-light-174m-v01) | DeltaNet and attention | Pretrained, with base and post-training variants |
| [300M looped](configs/model/300m-looped.yaml) | 4-layer shared core | Next pretraining experiment |
| [2B looped](configs/model/2b-looped.yaml) | 8-layer shared core | Candidate for the 2B run |

[Model specifications](docs/models.md) · [Architecture guide](docs/architecture.md) · [Interactive diagram](architecture.html)

## Quick start

From the repository root, use Python 3.11+ and `uv`. This runs a forward and
backward pass on CPU with synthetic token IDs. It needs no dataset or checkpoint.

```bash
uv sync --extra train
source .venv/bin/activate
python - <<'PY'
import torch
from llm.model import LanguageModel, ModelConfig

model = LanguageModel(ModelConfig.from_yaml("configs/model/tiny.yaml"))
ids = torch.tensor([[1, 2, 3, 4]])
result = model(ids, labels=ids)
result.loss.backward()
print("Loss:", result.loss.item())
PY
```

A finite loss means the tiny model completed the pass. Its weights are random.

## Train locally

Prepare 1M tokens and train for 100 updates. The first run downloads the tokenizer
and reads public datasets. Skip preparation if the corpus already exists.

```bash
python -m scripts.prepare_data --tokens 1M
python -m scripts.train --model configs/model/tiny.yaml --data data/tokenized/1000000 \
  --run-dir runs/tiny-01 --steps 100 --batch-size 2 --seq-len 64 --grad-accum 2
```

Monitor with `tensorboard --logdir runs` in another terminal. The latest checkpoint
is `runs/tiny-01/latest.pt`. Use a fresh run directory for each experiment.
Git ignores `data/` and `runs/`, so back up checkpoints you want to keep.

- **Colab** – Upload [train_colab.ipynb](train_colab.ipynb) and select **Runtime → Run all**.
- **Modal** – Follow the [Modal guide](docs/modal.md) for a paid 300M looped test with the [Stage 1 mix](docs/data.md).
- **Local GPU** – See [training settings](docs/training.md) for CUDA, monitoring and resume.

Our preliminary Vast.ai estimate for 300M pretraining is $50. We haven't measured the cost yet.

## Export, generate and evaluate

Export a trusted checkpoint from the training environment. Replace the example
path with your trained model for meaningful text and benchmark scores.

```bash
python -m scripts.export runs/tiny-01/latest.pt
```

On Apple Silicon, use MLX to run the exported directory.

```bash
uv sync --extra train --extra mlx --extra eval
python -m scripts.generate runs/tiny-01/hf --prompt "The history of mathematics" --temperature 0
python -m scripts.eval runs/tiny-01/hf --limit 32
```

For looped exports, add `--effort high` or `--iterations 4` to generation.
Evaluation covers HellaSwag, PIQA, ARC-Easy and LAMBADA. Omit `--limit` for the full suite.

## Contributing

| Task | Where to start |
| --- | --- |
| Change model layers or sizes | [llm/model](llm/model/) and [configs/model](configs/model/) |
| Prepare data or change the mix | [llm/data](llm/data/), [llm/tokenizer](llm/tokenizer/) and [configs/data](configs/data/) |
| Change training or checkpointing | [llm/training](llm/training/) |
| Export, generate or score models | [llm/export](llm/export/), [llm/inference](llm/inference/) and [llm/evaluation](llm/evaluation/) |
| Add commands or checks | [scripts](scripts/) and [tests](tests/) |

Run `python -m unittest discover -s tests -v` for tests. For prior experiments,
see the [L40S benchmarks](docs/first-light-benchmark.md), [midtraining notes](docs/midtraining.md)
and [supervised fine-tuning notes](docs/sft.md).
