# Möbius Moon

[FP32 weights](model.pt) · [Pretraining](recipes/pretrain/rune.toml) · [Fine-tuning](recipes/finetune/rune.toml)

Moon has 4,444,795 trainable parameters, four residual blocks and two
message layers. Each message layer divides 256 scalar channels into eight
groups and uses 32 transient vector channels. The edge network has a hidden
width of 192. The radial and angular cutoffs are 6 and 5 Å. ZBL uses inner
and outer radii of 1 and 2 Å.

The weights come from the native PyTorch fine-tuning run. Six OMat24
pretraining epochs were followed by one mixed epoch with sAlex sampled
once and MPTrj eight times. The global batch size was 256 structures in
both stages (16 × 16, then 8 × 32).

The inference checkpoint preserves all 76 tensors from the fine-tuned model,
including the descriptor scaler. See the [catalog](../README.md) for the
element order and ASE example. The [GPUMD export](../../docs/deployment.md)
uses schema 3. Heat-current and HNEMD observables are unsupported for Moon.

| Artifact | SHA-256 |
|---|---|
| Fine-tuning epoch 1, full checkpoint | `243ab38d444a3ee0f68842b98fc294051652e65b68f50353097886278245edf8` |
| Inference `model.pt` | `83114ac8b649627af28d3601bb4172dec90c0723a79c3c92cd662bb309c80da3` |
| Exported `mobius.txt` | `f8c3288af1c08b4ec5ea3af2bc79e33c24aab76a960600ce2f68e3964f2a6f1b` |
