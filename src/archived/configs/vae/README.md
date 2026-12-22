# Patch VAE

Original full-input VAE command:

```sh
mise run train --config configs/vae/train.yml --epochs 100
mise run fers vis --vae
```

The first run reused the MAE encoder and trained a transformer decoder. It
can optionally be retrained with a convolution decoder and Huber loss; VAE
runs `version_1`-`version_3` in `outputs/vae` showed posterior collapse in
these experiments (KL near zero and reconstruction close to a smooth mean).
The best reconstruction so far is the deterministic ablation in
`configs/ae/README.md`, visible through the same `--vae` viewer.

Training loss is normalized reconstruction loss plus beta-weighted patch KL.
Padding is excluded; instrument flags and gates do not filter measurements.
`val_mse_raw` and `val_kl` are logged separately. VAE validation and
visualization decode the posterior mean deterministically.
