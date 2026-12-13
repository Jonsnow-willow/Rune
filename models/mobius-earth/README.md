# Möbius Earth

[FP32 weights](model.pt) · [Pretraining](recipes/pretrain/rune.toml) · [Fine-tuning](recipes/finetune/rune.toml)

Earth predicts atomic energies from local invariant descriptors. Its four
residual blocks use 256 scalar channels, with no message passing or persistent
angular states. The model has 3,802,507 trainable parameters.
The radial and angular cutoffs are 6 and 5 Å, respectively. The inner and outer
ZBL radii are 1 and 2 Å.

Earth used the [OAM training schedule](../README.md#training-recipes) with
six epochs of OMat24 pretraining and one fine-tuning epoch on sAlex and MPTrj.

[GPUMD](../../docs/deployment.md) supports heat-current calculations with
Earth, including HNEMD.
