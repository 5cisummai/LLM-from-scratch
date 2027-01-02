# Training on Modal

Modal charges for remote CPU, GPU, memory and storage usage. Check the selected
workspace, remaining credits, spend limits and current GPU price before running.
The initial setup defaults to a fresh tiny model, 1M tokens, 100 steps and one
L40S. The code uploads project source, but not your local data or checkpoints.

Install or update the Modal client with `python -m pip install --upgrade modal`.
On this computer, the current client is installed in `.venv`. Activate it with
`source .venv/bin/activate` before running the commands below.
Authenticate locally with `modal token new` and select the intended workspace.
Check it with `modal profile list` and `modal token info`. From the repository root:

```bash
modal run --detach scripts/modal_train.py::main
```

The first run builds an image and streams the 1M-token corpus on a CPU. Once
prepared it reuses the corpus stored in the `club-llm-data` Modal Volume. The
trainer then runs on the GPU, saving and committing checkpoints to that Volume
every 2,000 steps by default and at completion. A stopped run resumes from its most recent
committed checkpoint. A killed container can lose any uncommitted progress.
No two runs should write to the same run name concurrently.

## Try the 300M looped decoder

This paid smoke test prepares 1M Stage 1 tokens and runs 100 updates on one L40S.
Choose a unique run name for each new experiment.

```bash
modal run --detach scripts/modal_train.py::main --run-name experiment-01 \
  --model 300m-looped --mix stage1 --tokens 1M --steps 100 \
  --batch-size 2 --seq-len 64 --gpu L40S
```

The launcher enables `--checkpoint-core` automatically for `300m-looped`.
The data mix defaults to `pretrain` even for looped models. Modal stores
Stage 1 corpora separately so both mixes can use the same token count.

For an interrupted run, use the same settings plus `--resume`. The step target
and training settings must match. Model checkpoints, logs and the data manifest
are in `/runs/<run-name>` on the Volume. See available runs and download one:

```bash
modal volume ls club-llm-data /runs
modal volume get club-llm-data /runs/experiment-01/latest.pt ./latest.pt
```

Use `modal app list` and the Modal dashboard to monitor the run. `--detach`
allows the current function to continue after the client disconnects. Keep the
client connected until the training function has started: data preparation and
training run sequentially, and a disconnect during preparation cannot launch the
subsequent training function. Function execution is capped
at 24 hours. If you need longer, resume from a committed checkpoint. Image build,
compilation, preparation, validation and storage incur time or costs beyond the
reported training throughput. The L40S passed a two-step tiny-model smoke test with FLA and compilation.
A longer run and training throughput have not yet been benchmarked.

## Hugging Face token

In the Modal dashboard for the correct workspace, create a Secret named
`huggingface-secret` with the key `HF_TOKEN` and your Hugging Face read token. Never
put the token in a notebook or command history. Supply `--hf-secret huggingface-secret`
when launching. Both data preparation and the tokenizer receive the secret.
The default public sources do not require authentication. A token does not
change the processing target or guarantee faster streaming.

Example requested configuration:

```bash
modal run --detach scripts/modal_train.py::main --run-name 200m-1b-42k \
  --model 200m --tokens 1B --steps 42000 --batch-size 48 --seq-len 512 \
  --gpu L40S --hf-secret huggingface-secret --save-every 2000
```

This processes 1.032192B input token positions, sampling the training split with
replacement. The 1B dataset includes a validation split, and may be read multiple
times. Speed and stability for the 200m configuration still need measurement.
An individual function has a 24-hour timeout. If training is interrupted or hits
that limit, rerun the same command with `--resume` after the checkpoint is saved.
The corpus preparation itself cannot resume if interrupted. Check pricing and a
workspace spending limit before starting; 42,000 updates could exceed the
included monthly credits.

For a measured trial without changing the 42,000-step schedule, add
`--stop-after 1000`. To continue, use the same command with `--resume`
and omit `--stop-after`. The trial saves a checkpoint at its endpoint.

Validation uses microbatches of four examples to limit memory use while retaining
the requested training batch size.
