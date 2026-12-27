# First Light 174M v0.1 Base

Formal id: `first-light-174m-v0.1-base`

Stage: v1-base

Parameters: 174,393,232

Checkpoint step: 2,991
This is a continued-pretraining base model. It continues text and is not instruction-tuned.

Frozen for v0.1 post-training; keep the checkpoint unchanged and use a new run directory for each experiment.

- Source: pretrained step 58,000, not Base-0.
- Run: `runs/midtrain-balanced-58k-b32-s1024`.
- Training checkpoint: `latest.pt`.
- HF/MLX export: `hf/`.
- Full local benchmark: `eval-2991.json`.
- Training: 98,009,088 sampled tokens, sequence length 1024, batch size 32.
- Checkpoint SHA256: `f0355ee0bf5c5c2b1dac935001105ebfdba686866990f270b4fbf8e6a8491859`.
