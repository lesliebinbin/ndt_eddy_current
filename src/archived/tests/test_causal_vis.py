import torch
from src.gradios.fers.causal_vis import correlations, diagnostics


def test_lag_sign_and_flag_windows():
    y = torch.tensor([1., 4., 9., 2., 6., 7., 2., 5., 4., 1.])
    flags = torch.zeros_like(y, dtype=torch.bool)
    r = correlations(y[:-1], y, flags, 1, True).split(' | ')
    assert r[4] == '1.00000' and float(r[3]) < 1
    flags[4] = True
    assert '| Flagged | 3 |' in diagnostics(y[:-2], y, flags, 2)
    assert '—' in correlations(y[:1], y[:3], flags[:3], 2, True)
