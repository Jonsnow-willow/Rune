# Möbius Titan

[FP32 weights](model.pt) · [Pretraining](recipes/pretrain/rune.toml) · [Fine-tuning](recipes/finetune/rune.toml)

Titan uses two message layers and four residual blocks. Each message layer
divides 256 scalar channels into eight groups and passes angular states
of orders 1 to 4, with 32 channels per order. The edge network has a hidden
width of 192. The model has 4,764,283 trainable parameters.
The radial and angular cutoffs are 6 and 5 Å, respectively. The inner and outer
ZBL radii are 1 and 2 Å.

Titan used the [OAM training schedule](../README.md#training-recipes) with
six epochs of OMat24 pretraining and one fine-tuning epoch on sAlex and MPTrj.

[GPUMD](../../docs/deployment.md) supports energies, forces and virials
with Titan. Heat current and HNEMD are unsupported.
