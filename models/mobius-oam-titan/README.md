# Möbius Titan

[FP32 weights](model.pt) · [Pretraining](recipes/pretrain/rune.toml) · [Fine-tuning](recipes/finetune/rune.toml)

Titan passes angular states of orders 1 through 4 between atoms in two
message layers. Each order has 32 channels. The model uses 256 scalar
channels in eight groups, an edge network of width 192 and four residual
blocks. It has 4,764,283 trainable parameters. The radial and angular
cutoffs are 6 and 5 Å, respectively. The inner and outer ZBL radii are
1 and 2 Å.

Titan followed the [OAM training schedule](../README.md#training-recipes)
with a global batch size of 256. We trained the first three OMat24 epochs
on 32 GPUs with 8 structures per GPU. We enabled automatic acceleration
for epochs 4–6 on 16 GPUs with 16 structures per GPU and for one fine-tuning
epoch on 8 GPUs with 32 structures per GPU.

The pretraining recipe starts a six-epoch run using the settings from
epochs 4–6. To follow the original schedule, set `batch_size = 8` and omit
`acceleration` for epochs 1–3. Restore the supplied settings and
[resume from the epoch 3 checkpoint](../../docs/training.md#continue-a-run)
without restarting the cosine schedule.

[GPUMD](../../docs/deployment.md) supports energies, forces and virials
with Titan. Heat current and HNEMD are unsupported.
