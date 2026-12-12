# Möbius Mars

[FP32 weights](model.pt) · [Pretraining](recipes/pretrain/rune.toml) · [Fine-tuning](recipes/finetune/rune.toml)

Mars adds a local angular update to the scalar network. It uses 32 channels
at each order from 1 through 4 and no message layers. It has 3,877,835
trainable parameters, a width of 256 and four residual blocks. The radial
and angular cutoffs are 6 and 5 Å. ZBL uses inner and outer radii of 1 and 2 Å.

The checkpoint follows six OMat24 epochs and one mixed fine-tuning epoch
with sAlex sampled once and MPTrj eight times. The global batch size was
256 structures in both stages (16 × 16, then 8 × 32).

The pretraining recipe expresses the original `local_equivariant` model
as `state_l_max = 4` and `message_layers = 0`. The fine-tuned checkpoint
already used `rune.potential`. All weights and buffers are preserved.
The [catalog](../README.md) gives the element order and ASE example.
The [GPUMD export](../../docs/deployment.md) uses schema 3.
Heat-current and HNEMD observables are unsupported for Mars.

| Artifact | SHA-256 |
|---|---|
| Fine-tuning epoch 1, full checkpoint | `f0a1b5fd469dfa1428fee79f055b7d39839d6a775e81d1bb9c3dacd32b1c97ee` |
| Inference `model.pt` | `4b4748d1f17a39087ed87a5934385b46fc925b4ace9aefaae8cabb7016977e46` |
| Exported `mobius.txt` | `bf56a8b3081bdfa9deb8744ffacec0bfdd2ac60316b9907df5de6606ea74f1b0` |
