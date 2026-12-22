# Deterministic FER autoencoder

`ae.py` defines the model, `layers.py` its Transformer helpers and `train.py` the CLI.
The legacy `posterior` layer name and `mu` output preserve AE checkpoint compatibility.

```sh
mise run fers vis
mise run train --config configs/ae/channel_patch_conv_huber.yml --dry-run
```

The viewer defaults to `assets/auto_encoder.cpkt` (AE version 6, epoch 472), accepts
the old `--vae` flag and lists new deterministic `outputs/ae` checkpoints.
Choose Validation or Test. See [AE experiments](../../configs/ae/README.md) and
the [archived research snapshot](../archived/README.md).
