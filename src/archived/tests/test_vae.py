import numpy as np
import pytest
import pytorch_lightning as pl
import torch

from models.lightning_mae import LitMAE
from models.vae import LitVAE
from src.gradios.fers import vae_vis


def save(model, path):
    torch.save({'state_dict': model.state_dict(), 'hyper_parameters': dict(model.hparams),
                'pytorch-lightning_version': pl.__version__}, path)


def test_transfer_and_viewer(tmp_path, monkeypatch):
    source = LitMAE(encoder_dim=16, encoder_depth=1, heads=2)
    save(source, tmp_path / 'source.ckpt')
    model = LitVAE.from_mae(tmp_path / 'source.ckpt').eval()
    for part in ('embed', 'encoder'):
        for name, value in getattr(source.model, part).state_dict().items():
            torch.testing.assert_close(getattr(model, part).state_dict()[name], value)
    (tmp_path / 'source.ckpt').unlink()
    monkeypatch.setattr(vae_vis, 'ROOT', tmp_path)
    folder = tmp_path / 'ae/version_0/checkpoints'
    folder.mkdir(parents=True)
    save(model, folder / 'last.ckpt')
    frames = np.zeros(17, dtype=[('pairs', 'i2', (4, 2)), ('flag', 'i2')])
    data = (vae_vis.CHANNELS, {'a': frames}, {}, {'a': [2, 15]})
    _, fig = vae_vis.preview(data, 'a', data[0][0], 'Y', vae_vis.checkpoints()[0])
    assert len(fig.data) == 6
    assert vae_vis.build_app()


def test_padding_and_sampling():
    for tokenizer, variational in [('patch', True), ('channel_patch', True), ('channel_patch', False),
                                   ('frequency_patch', True)]:
        model = LitVAE(encoder_depth=1, tokenizer=tokenizer, variational=variational).eval()
        batch = {'x': torch.randn(2, 8, 25), 'valid': torch.arange(25) < torch.tensor([[9], [25]])}
        result = model(batch)
        batch['x'][0, :, 9:] = 32767
        again = model(batch)
        assert result['present'].sum() == 6
        for field in ('loss', 'reconstruction', 'mu', 'patch_kl'):
            torch.testing.assert_close(result[field], again[field])
        assert not result['reconstruction'][0, :, 9:].any()
        model.train()
        sample = model(batch)
        if variational:
            assert not torch.equal(sample['reconstruction'], model(batch)['reconstruction'])
        sample['loss'].backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_channel_patch_tokenizer():
    patch = LitVAE(encoder_depth=1, tokenizer='patch')
    channel = LitVAE(encoder_depth=1, tokenizer='channel_patch')
    assert 'channel_embedding.weight' not in patch.state_dict()
    assert channel.channel_embedding.weight.shape == (4, channel.hparams.encoder_dim)
    assert channel.embed.in_features == 2 * channel.patch_size
    assert channel.embed.out_features == patch.embed.out_features
    frequency = LitVAE(encoder_depth=1, tokenizer='frequency_patch')
    assert frequency.embed.in_features == 4 * frequency.patch_size
    assert frequency.frequency_embedding.weight.shape == (2, frequency.hparams.encoder_dim)
    assert 'channel_embedding.weight' not in frequency.state_dict()
    with pytest.raises(ValueError, match='Channel tokens'):
        LitVAE(channels=7, tokenizer='channel_patch')
    with pytest.raises(ValueError, match='Frequency-patch'):
        LitVAE(channels=6, tokenizer='frequency_patch')
    with pytest.raises(ValueError, match='tokenizer'):
        LitVAE(tokenizer='unknown')


def test_history_transfer(tmp_path):
    source = LitMAE(encoder_dim=16, encoder_depth=1, history_scale=97)
    with torch.no_grad():
        source.model.diff_weight.normal_(std=.01)
    save(source, tmp_path / 'history.ckpt')
    model = LitVAE.from_mae(tmp_path / 'history.ckpt')
    torch.testing.assert_close(source.model.diff_weight, model.diff_weight)
    batch = dict(x=torch.randn(2, 8, 21)*100, valid=torch.ones(2, 21, dtype=torch.bool))
    model(batch)['loss'].backward()
    assert model.diff_weight.grad.abs().sum() > 0
