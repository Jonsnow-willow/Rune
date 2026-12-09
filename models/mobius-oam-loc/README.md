# mobius-oam-loc

Möbius Local trained on OMat24 and fine-tuned on sAlex and MPTrj. The actual
float32 inference weight is [model.pt](model.pt).

## Archive status

The weight and recipes in this directory record the original training run.
The current `rune.potential` format requires a separate checkpoint migration.

## Architecture

Local combines many-body invariant descriptors with a shared element-conditioned residual network. It has no hidden-feature message passing.

| Setting | Value |
|---|---|
| Trainable parameters | 2,977,803 |
| Elements | 89; ordered list in the [catalog](../README.md#elements) |
| Descriptor dimensions | 103 |
| Radial / angular cutoff | 6 / 5 Å |
| Hidden / feed-forward width | 128 / 256 |
| Local residual blocks | 4 |
| Message blocks | 0 |
| Directional state | No hidden directional state |
| ZBL inner / outer cutoff | 1 / 2 Å |

Exact resolved model parameters are stored in `model.pt` as `model_params`.
The model predicts scalar energies and conservative forces/virials; it does not
expose independently controllable spin or charge degrees of freedom.

## Training

| Stage | Data and completed epochs | Optimizer and schedule | Effective batch |
|---|---|---|---:|
| Pretraining | OMat24; 6 epochs | AdamW, 1e-3; cosine over 6 epochs, minimum 1e-5 | 256 |
| Fine-tuning | sAlex ×1 + MPTrj ×8; one mixed epoch | New AdamW, constant 1e-4 | 256 |

Pretraining used 16 GPUs with 16 structures per rank; fine-tuning used 8 GPUs
with 32 structures per rank. Both stages used accumulation 1, seed 42, weight
decay 1e-4 and energy/force/virial loss weights 1/1/0.1. 

The historical [pretraining recipe](recipes/pretrain/rune.toml) and
[fine-tuning recipe](recipes/finetune/rune.toml) preserve numerical settings and
use relative data/cache/parent paths. 

The inference artifact contains the model parameters and learned weights.
Optimizer, scheduler, RNG and full run configuration were omitted.

## Matbench Discovery

| Metric | Value |
|---|---:|
| CPS ↑ | 0.680395 |
| F1, unique prototypes ↑ | 0.728017 |
| Geometry RMSD, unitless ↓ | 0.086342 |
| κ_SRME ↓ | 0.630262 |
| WBM structures / phonon materials | 256,963 / 103 |
| Unconverged relaxations | 296 |
| Geometry unmatched, penalized | 17,325 |
| Materials with imaginary modes, penalized | 3 |

[All models](../README.md)
