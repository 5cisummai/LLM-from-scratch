# Decoder architecture

The hybrid decoder combines DeltaNet layers, which update recurrent memory,
with causal attention layers, which read earlier keys and values. Blocks use
pre-RMSNorm and SwiGLU. Standard presets give each layer its own weights.
Set `layer_pattern: [attention]` on a standard preset for an attention-only baseline.

Open the [interactive diagram](../architecture.html) locally to explore the model.

## Looped decoders

The prelude runs once. The core starts from the prelude output and combines it
with the current state through a learned projection on each pass. The coda
runs once after the final pass. Only the core reuses weights across passes.

| Preset | Prelude + core × passes + coda | Attention cache |
| --- | --- | --- |
| 300M | 2 + 4 × passes + 2 | Separate per pass |
| 2B | 4 + 8 × passes + 4 | Reuses first-pass core keys and values |

Both keep separate DeltaNet memory and convolution history per pass.

| Effort | Passes | Training probability |
| --- | ---: | ---: |
| Instant or minimal | 1 | 10% |
| Low | 2 | 20% |
| Medium (default) | 3 | 40% |
| High | 4 | 20% |
| Max | 5 | 10% |

Training samples one depth per optimizer update. Validation compares all depths
on the same batches and logs `val/loss_iterations_1` through `val/loss_iterations_5`.
Main loss and perplexity use the default depth.

In PyTorch or MLX, call `model(input_ids, num_iterations=4)` for high effort.
Start a fresh cache for a new sequence or depth. Use contiguous, unpadded
inputs. PyTorch shifts labels internally. A label of `-100` skips the loss
at that target but leaves attention and recurrent state intact.

## Multi-token prediction

Set `mtp.enabled: true` to add future prediction adapters. Head zero predicts
t+2. The loss adds mean auxiliary cross-entropy scaled by `loss_weight`.
Pass `return_mtp=True` for draft logits. Verification is separate.
