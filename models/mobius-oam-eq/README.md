# mobius-oam-eq

Möbius EQ trained on OMat24 and fine-tuned on sAlex and MPTrj. The actual
float32 inference weight is [model.pt](model.pt).

## Archive status

The weight and recipes in this directory record the original training run.
The EQ weights use the equivariant message kernel from that run. The current
angular-state message kernel uses a different edge encoder and requires its
own trained weights.

## Architecture

EQ carries scalar and angular directional states between message blocks. Scalar gates transport directional information, and squared directional norms feed back into the scalar network.

| Setting | Value |
|---|---|
| Trainable parameters | 5,001,403 |
| Elements | 89; ordered list in the [catalog](../README.md#elements) |
| Descriptor dimensions | 103 |
| Radial / angular cutoff | 6 / 5 Å |
| Hidden / feed-forward width | 256 / 512 |
| Local residual blocks | 4 |
| Message blocks | 2 |
| Directional state | Persistent orders 1-4, 32 channels per order |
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

## License

The `model.pt` inference checkpoint is released under
[CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/legalcode). 

## Matbench Discovery

| Metric | Value |
|---|---:|
| CPS ↑ | 0.840992 |
| F1, unique prototypes ↑ | 0.885614 |
| Geometry RMSD, unitless ↓ | 0.062821 |
| κ_SRME ↓ | 0.299675 |
| WBM structures / phonon materials | 256,963 / 103 |
| Unconverged relaxations | 250 |
| Geometry unmatched, penalized | 13,055 |
| Materials with imaginary modes, penalized | 1 |

[All models](../README.md)
