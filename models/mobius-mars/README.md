# Möbius Mars

[FP32 weights](model.pt) · [Pretraining](recipes/pretrain/rune.toml) · [Fine-tuning](recipes/finetune/rune.toml)

Mars augments the scalar network with 32 angular channels at each order
from 1 to 4. Its four residual blocks update local features without message
passing. The model has 256 scalar channels and 3,877,835 trainable parameters.
The radial and angular cutoffs are 6 and 5 Å, respectively. The inner and outer
ZBL radii are 1 and 2 Å.

Mars used the [OAM training schedule](../README.md#training-recipes) with
six epochs of OMat24 pretraining and one fine-tuning epoch on sAlex and MPTrj.

[GPUMD](../../docs/deployment.md) supports energies, forces and virials
with Mars. Heat current and HNEMD are unsupported.
