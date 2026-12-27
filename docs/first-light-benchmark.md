# First Light 174M training experiments

Reference throughput is 81,000 training tokens/s on one L40S. The 20% target is
97,200 tokens/s. Each comparison also uses a fresh baseline on the same device
to distinguish improvements from differences between hosts.

The step-58,000 checkpoint supplied the settings only. Each trial starts from
seed 42 with 174,393,232 parameters, tied embeddings, the full 129,280 classes,
eight layers, BF16 autocast, FLA, 48 × 512 tokens/update, one microbatch per update,
gradient clipping at 1.0 and AdamW with the original 70,000-step schedule.
All trials sample the same 1B-token corpus with split 979999014.
Training rates include random sampling, host-to-device transfer, forward,
backward, clipping and the optimizer. They exclude ten warmup updates,
one-time corpus staging, validation, generation and checkpoint writes.
Separate cycle timings include validation and generation. No checkpoint
was loaded into training or overwritten.

| Experiment | Tokens/s | vs 81k | vs paired control | Result |
| --- | ---: | ---: | ---: | --- |
| Historical baseline | 81,000 | 0% | | User measurement |
| [Compiled baseline](https://modal.com/apps/ajay-36373/main/ap-n7ZwtIv2T1qXpl5NTvTc9L) | 81,714 | +0.9% | | 70 timed updates |
| Triton full cross-entropy | 82,103 | +1.4% | +0.5% | Reverted, within run variation |
| [Fused convolution and SiLU](https://modal.com/apps/ajay-36373/main/ap-BlDwLmlNuQ92FVVhs6XQkr) | | | | Reverted, gradient error 9.10% |
| [Volume reads](https://modal.com/apps/ajay-36373/main/ap-AwGGhRmy69ttv2MSqFN3OB) | 81,776 | +1.0% | | First pass |
| Warmed Volume control | 81,935 | +1.2% | | Same host |
| Preload 4 GB in RAM | 82,309 | +1.6% | +0.5% vs warm | Reverted, negligible gain |
| [Existing fused AdamW](https://modal.com/apps/ajay-36373/main/ap-eEfU1q0UexOoUfplNzxN7a) | 83,607 | +3.2% | | Retained |
| Foreach AdamW | 79,903 | −1.4% | −4.4% | Reverted |
| CUDA graphs via reduce-overhead | 77,612 | −4.2% | −7.2% | Reverted |
| cuBLASLt after graphs | | | | Inconclusive, graph pools retained 26.41 GiB and GPU ran out of memory |
| [Convolution control](https://modal.com/apps/ajay-36373/main/ap-Lf3WREG6EgQPbfdUSzpqq7) | 82,673 | +2.1% | | RAM-backed shards for both paths |
| FLA convolution, separate SiLU | 86,316 | +6.6% | +4.4% | Kept in `c2eaa11` |

The custom loss passed loss and gradient comparisons against PyTorch for
129,280 classes, uneven tiles, ignored targets and all-masked inputs. At step
80, losses were 10.52730 and 10.52733. A separate [GPU profile](https://modal.com/apps/ajay-36373/main/ap-Z5AlXaCZzcrU0U6C60gawp)
using replayed batches showed the compiler had already fused much of the loss.
Replay rates are excluded from the table.

## Validation and generation

[Measured on one GPU](https://modal.com/apps/ajay-36373/main/ap-ZsOb1rPuiB4uGReRBocgyK)
over two cycles of 25 updates after 10 warmup steps and one warmup validation.
Each validation uses 4 batches of 48 sequences, microbatched by 4, then up to
24 greedy generation steps. Prompt IDs are fixed offline. Logging, text
decoding and checkpoint I/O are excluded.

| Validation path | Updates only | Including validation and generation | Mean seconds per evaluation |
| --- | ---: | ---: | ---: |
| Eager | 83,152 | 72,238 | 1.116 |
| Compiled | 82,890 | 76,075 | 0.664 |

Commit `af6d324` improved cycle throughput by 5.3%. Training loss at step 60
was 11.46890 vs 11.46895. Validation loss was 11.4175 vs 11.4179.
First-step relative gradient error was 0.92%. Gradient version counters
were unchanged across validation. The RAM trial measured 0.94% gradient
variation even with the same training kernels. These are short stability
checks. Long-run convergence remains unverified.

## Numerical checks and scope

After the loss trials, the acceptance check compared first-update loss
(absolute difference below 0.001) and all clipped gradients (relative L2
error below 2%). The trainer checks loss and gradient norm for finiteness
at every step. Foreach AdamW and CUDA graphs differed by 0.91% each on
first-step gradients. Their step-60 losses were 11.46896 and 11.46897 vs
11.46885 with fused AdamW. The cuBLASLt trial failed before validation.

The accepted convolution uses the existing four-tap weights, BF16 CUDA and
the FLA backend during training. Keeping the activation separate preserves
the intermediate rounding. The first loss changed from 11.92059 to
11.92057, relative gradient error was 1.91%, and the step-60 losses were
11.46892 and 11.46914. Peak allocated memory rose from 25.00 to 25.66 GB.
Evaluation and cached generation retain the original convolution. The two
accepted changes were timed independently. No combined rate was measured.

## Budget and reproduction

Eight GPU functions ran. Two earlier attempts stopped before GPU execution.
Automatic approval review blocked the next layout experiment as attempt 11.
Each app had one L40S, a 650-second timeout, no requested retries, four CPU
cores and 16 GiB host memory. At [Modal's listed rate](https://modal.com/pricing)
of $0.000553 per L40S-second, eight full timeouts would cost $2.88 GPU-only.
The eight local run logs span about 1,551 seconds summed across jobs, including
setup and teardown, or roughly $0.86 at the GPU rate. This is an estimate,
not an invoice. CPU, memory and image builds are separate.

For a future paid comparison of the combined changes, the following command
runs one bounded baseline and optimized pair in the same container using
the original Volume. This consolidated harness was checked locally. The
individual experiments above used earlier variants of the harness.

```bash
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run -m scripts.bench_174m
```
