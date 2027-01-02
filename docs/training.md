# Training reference

Start with the [local example](../README.md#train-locally) or the [Modal guide](modal.md).
Run `python -m scripts.train --help` for all flags.

## Monitor a run

Use `tensorboard --logdir runs` to track loss, gradient norm, learning rate,
tokens per second and GPU memory. Each update processes
`batch_size × seq_len × grad_accum` input tokens.

Training samples windows with replacement. Validation uses fixed windows from
about 2% of the corpus, split at a document boundary. Samples rotate through
prompts. Use `--prompt "The history of mathematics"` for a fixed comparison
or `--sample-tokens 0` to skip generation. Try `--overfit` in a fresh run
to check that loss falls on a repeated batch.

## Resume or extend

Keep the run directory on persistent storage. Only load trusted checkpoints.
To test recovery, add `--stop-after 50` to the 100-step example, then replace
it with `--resume`. Keep the original total steps and settings.

| Change on resume | Additional flags |
| --- | --- |
| Raise the total step target | `--extend --steps 100000` |
| Change batch size | `--allow-batch-change --batch-size 4` |
| Change sequence length | `--allow-seq-len-change --seq-len 128` |
| Switch to FLA | `--allow-backend-change --backend fla` |

An extension decays from the saved learning rate to 10% of the original peak.
Omit `--extend` when resuming that extension. Batch and length changes keep
the step-based schedule. A length change preserves the split but changes
validation windows. Both splits must fit the new length.

## CUDA and looped models

The default PyTorch recurrence is slow for long sequences. On a BF16 CUDA
machine, check FLA outputs and gradients before scaling up.

```bash
uv sync --extra train --extra cuda
python -m scripts.check_fla --model configs/model/300m-looped.yaml
```

Train with `--backend fla`. For [looped presets](architecture.md), add
`--checkpoint-core` to reduce activation memory through recomputation.
Compare throughput after kernel compilation and warmup.
