# Möbius Moon

[FP32 weights](model.pt) · [Pretraining](recipes/pretrain/rune.toml) · [Fine-tuning](recipes/finetune/rune.toml)

Moon uses two message layers and four residual blocks. Each message layer
divides 256 scalar channels into eight groups and uses 32 transient vector
channels. The edge network has a hidden width of 192. The model has
4,444,795 trainable parameters.
The radial and angular cutoffs are 6 and 5 Å, respectively. The inner and outer
ZBL radii are 1 and 2 Å.

Moon used the [OAM training schedule](../README.md#training-recipes) with
six epochs of OMat24 pretraining and one fine-tuning epoch on sAlex and MPTrj.

[GPUMD](../../docs/deployment.md) supports energies, forces and virials
with Moon. Heat current and HNEMD are unsupported.
