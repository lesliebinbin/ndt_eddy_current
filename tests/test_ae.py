import numpy as np
import pytest
import pytorch_lightning as pl
import torch

from models.ae import LitAE
from src.gradios.fers import vae_vis


def save(model, path):
    torch.save({'state_dict': model.state_dict(), 'hyper_parameters': dict(model.hparams),
                'pytorch-lightning_version': pl.__version__}, path)


def test_viewer(tmp_path, monkeypatch):
    model = LitAE(encoder_dim=16, encoder_depth=1, heads=2).eval()
    monkeypatch.setattr(vae_vis, 'ROOT', tmp_path)
    folder = tmp_path / 'ae/version_0/checkpoints'
    folder.mkdir(parents=True)
    save(model, folder / 'last.ckpt')
    frames = np.zeros(17, dtype=[('pairs', 'i2', (4, 2)), ('flag', 'i2')])
    data = (vae_vis.CHANNELS, {'a': frames}, {}, {'a': [2, 15]})
    _, fig = vae_vis.preview(data, 'a', data[0][0], 'Y', vae_vis.checkpoints()[0])
    assert len(fig.data) == 5
    assert vae_vis.build_app()


def test_padding_and_gradients():
    for tokenizer in ('patch', 'channel_patch', 'frequency_patch'):
        model = LitAE(encoder_depth=1, tokenizer=tokenizer).eval()
        batch = {'x': torch.randn(2, 8, 25), 'valid': torch.arange(25) < torch.tensor([[9], [25]])}
        result = model(batch)
        batch['x'][0, :, 9:] = 32767
        again = model(batch)
        assert result['present'].sum() == 6
        for field in ('loss', 'reconstruction', 'mu'):
            torch.testing.assert_close(result[field], again[field])
        assert not result['reconstruction'][0, :, 9:].any()
        model.train()
        sample = model(batch)
        torch.testing.assert_close(sample['reconstruction'], model(batch)['reconstruction'])
        sample['loss'].backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_channel_patch_tokenizer():
    patch = LitAE(encoder_depth=1, tokenizer='patch')
    channel = LitAE(encoder_depth=1, tokenizer='channel_patch')
    assert 'channel_embedding.weight' not in patch.state_dict()
    assert channel.channel_embedding.weight.shape == (4, channel.hparams.encoder_dim)
    assert channel.embed.in_features == 2 * channel.patch_size
    assert channel.embed.out_features == patch.embed.out_features
    frequency = LitAE(encoder_depth=1, tokenizer='frequency_patch')
    assert frequency.embed.in_features == 4 * frequency.patch_size
    assert frequency.frequency_embedding.weight.shape == (2, frequency.hparams.encoder_dim)
    assert 'channel_embedding.weight' not in frequency.state_dict()
    with pytest.raises(ValueError, match='Channel tokens'):
        LitAE(channels=7, tokenizer='channel_patch')
    with pytest.raises(ValueError, match='Frequency-patch'):
        LitAE(channels=6, tokenizer='frequency_patch')
    with pytest.raises(ValueError, match='tokenizer'):
        LitAE(tokenizer='unknown')


