import torch
import pytest
from models.causal import LitCausal


@pytest.mark.parametrize('options', [{}, dict(increment_scale=97), dict(increment_scale=97, history_diff=True),
                                     dict(increment_scale=97, history_diff=True, compress=False, history_scale=32768),
                                     dict(increment_scale=97, history_diff=True, history_scale=[129,129,65,65]*2)])
def test_shift_and_causality(options):
    model = LitCausal(width=16, depth=1, **options)
    batch = dict(x=torch.randn(2, 8, 12)*1000, valid=torch.arange(12)<torch.tensor([[7],[12]]))
    out = model(batch)
    assert out['valid'].sum() == 17
    scale = options.get('increment_scale', 32768)
    increments = batch['x'].diff().transpose(1, 2)[out['valid']] / scale
    expected = torch.nn.functional.huber_loss(torch.zeros_like(increments), increments, delta=.003*32768/scale)
    torch.testing.assert_close(out['loss'], expected)
    torch.testing.assert_close(out['prediction'][1], batch['x'][1,:,:-1].T)
    out['loss'].backward()
    assert model.head.weight.grad.abs().sum() > 0
    with torch.no_grad():
        model.head.weight.normal_()
        model.eval()
        before = model(batch)['prediction']
        batch['x'][:,:,6:] += 20000
        torch.testing.assert_close(model(batch)['prediction'][:,:6], before[:,:6])
