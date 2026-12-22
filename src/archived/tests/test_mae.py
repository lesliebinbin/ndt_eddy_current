import pytest
import torch

from models.mae import SignalMAE, patch_mask, normalize_int16, denormalize_int16


def test_int16_scaling():
    raw = torch.arange(-32768, 32768).short()
    scaled = normalize_int16(raw)
    assert scaled[0] == -1 and scaled[32768] == 0 and scaled[-1] == 32767 / 32768
    assert torch.equal(torch.from_numpy(normalize_int16(raw.numpy())), scaled)
    assert (scaled.diff() > 0).all()
    assert torch.equal(denormalize_int16(scaled), raw.float())


@torch.inference_mode()
def test_preview_matches_model():
    import numpy as np
    from src.gradios.fers.mae_vis import preview

    frames = np.zeros(53, dtype=[('flag', 'u1'), ('pairs', '<i2', (4, 2))])
    frames['flag'][0] = 1
    key = ('project', 'scan', 'file', 3)
    data = (['a', 'b', 'c', 'd'], {'pull': frames}, {'pull': key})
    model = SignalMAE(encoder_depth=1, decoder_depth=1, mask_seed=7).eval()
    expected = model(torch.zeros(1, 8, 53), torch.ones(1, 53, dtype=torch.bool), [key], epoch=2)
    for channel, component in [('a', 'X'), ('b', 'Y')]:
        _, fig, rows = preview(data, 'pull', channel, component, 7, 2, 8, .5)
        assert rows[-1][1:3] == [48, 52]
        assert [v is None for v in fig.data[1].y] == expected['mask'][0].tolist()


@torch.inference_mode()
def test_checkpoint_view(monkeypatch):
    import numpy as np
    from src.gradios.fers import mae_vis

    frames = np.zeros(53, dtype=[('flag', 'u1'), ('pairs', '<i2', (4, 2))])
    frames['pairs'][:, 2, 1] = 800
    data = (mae_vis.CHANNELS, {'p': frames}, {'p': ('project', 'scan', 'file', 1)}, {'p': (2, 49)})
    model = SignalMAE(encoder_depth=1, decoder_depth=1, patch_size=8).eval()
    monkeypatch.setattr(mae_vis, 'checkpoint_model', lambda name: model)
    text, fig, rows = mae_vis.preview(data, 'p', data[0][2], 'Y', 1, 0, 4, .2, 'test.ckpt')
    assert 'RMSE' in text and len(rows) == 7
    assert [shape.x0 for shape in fig.layout.shapes] == [2, 49]
    for visible, predicted, error in zip(fig.data[1].y, fig.data[2].y, fig.data[3].y):
        if visible is None:
            assert error == pytest.approx(abs(predicted - 800 / 32768))
        else:
            assert predicted is None and error is None


def test_reproducible_mask():
    def draw(seed=7, epoch=0):
        return patch_mask([32], 32, 0.5, seed, epoch, ['pull'])[0]

    mask = draw()
    assert mask.sum() == 16
    assert torch.equal(mask, draw())
    assert not torch.equal(mask, draw(seed=8))
    assert not torch.equal(mask, draw(epoch=1))
    mixed = patch_mask([48, 32], 48, 0.5, 7, 0, ['other', 'pull'])
    assert torch.equal(mask, mixed[1, :32]) and not mixed[1, 32:].any()
    with pytest.raises(ValueError, match='two patches'):
        patch_mask([1], 1, 0.5, 7, 0, ['short'])


@pytest.mark.parametrize('tokenizer', ['patch', 'channel_patch', 'frequency_patch', 'history'])
@torch.inference_mode()
def test_masked_reconstruction(tokenizer):
    model = SignalMAE(encoder_dim=16, decoder_dim=8, encoder_depth=1, decoder_depth=1,
                      tokenizer='patch' if tokenizer == 'history' else tokenizer,
                      history_scale=97 if tokenizer == 'history' else None).eval()
    if tokenizer == 'history':
        model.diff_weight.normal_(std=.01)
    x = torch.randn(2, 8, 67)
    valid = torch.arange(67) < torch.tensor([[35], [67]])
    keys = ['a', 'b']
    result = model(x, valid, keys)
    mask, pred = result['mask'], result['prediction']
    assert pred.shape == x.shape and not mask[~valid].any()
    assert not pred.transpose(1, 2)[~valid].any()
    expected = (x - pred).transpose(1, 2)[mask].square().mean()
    torch.testing.assert_close(result['loss'] * 32768.0**2, expected)
    combined = result['reconstruction'].transpose(1, 2)
    torch.testing.assert_close(combined[valid & ~mask], x.transpose(1, 2)[valid & ~mask])
    # Neither masked targets nor arbitrary padding values may reach the encoder.
    changed = x.masked_fill((mask | ~valid)[:, None], 9999.)
    torch.testing.assert_close(pred, model(changed, valid, keys)['prediction'])
    single = model(x[:1, :, :35], valid[:1, :35], keys[:1])
    # Compare in decoder units before inverse scaling magnifies float32 roundoff.
    torch.testing.assert_close(normalize_int16(pred[:1, :, :35]), normalize_int16(single['prediction']))
