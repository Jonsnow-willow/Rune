# mobius-oam-mp

Möbius MP trained on OMat24 and fine-tuned on sAlex and MPTrj. The actual
float32 inference weight is [model.pt](model.pt).

## Archive status

The weight and recipes in this directory record the original training run.
The current `rune.potential` format requires a separate checkpoint migration.

## Architecture

MP adds grouped scalar messages between neighboring atoms. Directional aggregates are contracted to invariant scalars within a message block; the persistent hidden state is scalar.

| Setting | Value |
|---|---|
| Trainable parameters | 3,327,499 |
| Elements | 89; ordered list in the [catalog](../README.md#elements) |
| Descriptor dimensions | 103 |
| Radial / angular cutoff | 6 / 5 Å |
| Hidden / feed-forward width | 128 / 256 |
| Local residual blocks | 4 |
| Message blocks | 2 |
| Directional state | 8 transient channels; contracted within each block |
| ZBL inner / outer cutoff | 1 / 2 Å |

Exact resolved model parameters are stored in `model.pt` as `model_params`.
The model predicts scalar energies and conservative forces/virials; it does not
expose independently controllable spin or charge degrees of freedom.

## Training

| Stage | Data and completed epochs | Optimizer and schedule | Effective batch |
|---|---|---|---:|
| Pretraining | OMat24; 6 epochs | AdamW, 1e-3; cosine over 40 epochs, minimum 1e-5 | 256 |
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
| CPS ↑ | 0.772360 |
| F1, unique prototypes ↑ | 0.828043 |
| Geometry RMSD, unitless ↓ | 0.072268 |
| κ_SRME ↓ | 0.467413 |
| WBM structures / phonon materials | 256,963 / 103 |
| Unconverged relaxations | 319 |
| Geometry unmatched, penalized | 14,621 |
| Materials with imaginary modes, penalized | 0 |

[All models](../README.md)
