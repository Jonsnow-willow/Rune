# Möbius Earth

[FP32 weights](model.pt) · [Pretraining](recipes/pretrain/rune.toml) · [Fine-tuning](recipes/finetune/rune.toml)

Earth predicts atomic energies from local invariant descriptors. It has
3,802,507 trainable parameters, a width of 256, four residual blocks and
no message layers or persistent angular states. The radial and angular
cutoffs are 6 and 5 Å. ZBL uses inner and outer radii of 1 and 2 Å.

The checkpoint follows six OMat24 epochs and one mixed fine-tuning epoch
with sAlex sampled once and MPTrj eight times. The global batch size was
256 structures in both stages (16 × 16, then 8 × 32).

The original scalar checkpoint used `rune.mobius`. The conversion retained
every weight and buffer. With `state_l_max = 0` and `message_layers = 0`,
the shared settings `message_dim = 192` and `angular_channels = 32` are
inactive. The [catalog](../README.md) gives the element order and ASE example.
The [GPUMD export](../../docs/deployment.md) uses schema 3 and supports heat current.

| Artifact | SHA-256 |
|---|---|
| Fine-tuning epoch 1, full checkpoint | `474645edea98c14a9805f7510f861db345fef696f13bfa6f20ce4e6ce5babe8b` |
| Inference `model.pt` | `7b752ad49fe97ad874cf006e6ef04543b3571e0c4ab6a4de1b93b2f37371c953` |
| Exported `mobius.txt` | `f62532fda0cb8e5fb613803f1d488aa91766b9687816d4beac6cfd3cf16e9518` |
