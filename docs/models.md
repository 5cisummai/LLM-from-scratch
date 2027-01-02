# Model specifications

| Model | Parameters | Width | Context | Unique layers | Default effective layers |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Tiny](../configs/model/tiny.yaml) | 8,516,824 | 64 | 128 | 4 | 4 |
| [300M looped](../configs/model/300m-looped.yaml) | 299,129,896 | 896 | 2,048 | 8 | 16 |
| [2B looped](../configs/model/2b-looped.yaml) | 2,132,482,432 | 2,048 | 8,192 | 16 | 32 |

Run `python -m scripts.count_parameters` for every [preset](../configs/model/).
Names indicate size targets. The current `200m` preset has 211,945,944 parameters.

## First Light 174M v0.1

First Light has 174,393,232 parameters and eight layers. Use its saved checkpoint
configuration to reproduce it. The current `200m` preset has a different architecture.

- [Pretrained](first-light-174m-pretrained.md) is the original text completion model.
- [Base-0](first-light-174m-base-0.md) is the first midtraining experiment.
- [Base](first-light-174m-v1-base.md) branches from pretrained step 58,000 using
  the balanced 98M-token mix. Generation and evaluation default to its local export
  at `runs/midtrain-balanced-58k-b32-s1024/hf`.

Post-training experiments include [SFT](sft.md) epochs 1 and 2, Distill and DPO Pilot.
Their IDs use the prefix `first-light-174m-v0.1-` followed by `sft-epoch-1`,
`sft-epoch-2`, `distill` or `dpo-pilot`.
