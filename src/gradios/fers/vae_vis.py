"""Inspect deterministic full-pull AE reconstructions and patch features."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from einops import rearrange
from plotly.subplots import make_subplots

from dataset.lance_fer import ALL_CHANNELS, CHANNELS
from fers.database import ROOT_V2
from fers.scaling import MV_PER_COUNT
from src.models.ae import LitAE
from .basic_vis import _pull_nominal_for_channel
from .browser import browser, gr, normalized

ROOT = Path('outputs')
ASSETS = (Path('assets/ae_normalized_rft.cpkt'), Path('assets/auto_encoder.cpkt'))


def checkpoints():
    candidates = [*ROOT.glob('ae/*/checkpoints/*.ckpt'),
                  *ROOT.glob('ae_normalized_rft/*/checkpoints/*.ckpt')]
    defaults = [str(p) for p in ASSETS if ROOT == Path('outputs') and p.is_file()]
    return defaults + sorted(str(p.relative_to(ROOT)) for p in candidates
                  if p.is_file() and p.resolve().is_relative_to(ROOT.resolve()))


@lru_cache(maxsize=4)
def load_model(path, modified_ns):
    return LitAE.load_from_checkpoint(path, map_location='cpu', weights_only=True).eval()


@torch.inference_mode()
def preview(data, pull, channel, component, checkpoint, exclude_outliers=True):
    if checkpoint not in checkpoints():
        return 'Select a AE checkpoint. Refresh after the first validation epoch.', None
    if not data or pull not in data[1] or channel not in data[0]:
        return 'Select a scan and pull.', None
    asset_map = {str(p): p for p in ASSETS}
    path = asset_map.get(checkpoint, ROOT / checkpoint)
    try:
        model = load_model(path, path.stat().st_mtime_ns)
    except Exception:
        return 'Cannot load this AE checkpoint. Refresh or select another checkpoint.', None
    if len(data) == 4:
        channels, pulls, _, gates = data
        start, end = gates[pull]
        pull_meta = {
            'start': start,
            'end': end,
            'channel_modes': ['diff' if c.lower().startswith('diff') else 'abs' for c in channels],
            'pull_nominal_xy': None,
        }
    else:
        channels, pulls, meta_map = data
        pull_meta = meta_map[pull]
        start, end = pull_meta['start'], pull_meta['end']
    expected_channels = ALL_CHANNELS if model.channels == 12 else CHANNELS
    if channel not in expected_channels or not set(expected_channels).issubset(channels):
        return (f'Select a compatible scan ({len(expected_channels)} channels required by this checkpoint; '
                f'use outputs/database/rft_v2 for 6-channel RFT models).'), None
    frames = pulls[pull]
    ch_order = [channels.index(c) for c in expected_channels]
    pairs = torch.from_numpy(frames['pairs'].copy()).float()[:, ch_order]
    x = rearrange(pairs, 't c p -> 1 (c p) t')
    steps = torch.arange(len(frames))
    in_gate = ((steps >= start) & (steps <= end)).unsqueeze(0)
    flags_t = torch.from_numpy(frames['flag'].copy()).unsqueeze(0)
    model_in = {'x': x, 'valid': torch.ones(1, len(frames), dtype=torch.bool),
                'in_gate': in_gate, 'flags': flags_t}
    is_rft_norm = model.hparams.get('input_mode', 'int16') == 'rft_nominalized'
    if is_rft_norm:
        nom = np.stack([_pull_nominal_for_channel(frames, i, pull_meta) for i in ch_order], axis=0)
        model_in['nominal_xy'] = torch.from_numpy(nom).unsqueeze(0)
    out = model(model_in)
    ch_pos = expected_channels.index(channel)
    comp_idx = 'XY'.index(component)
    index = 2 * ch_pos + comp_idx

    if is_rft_norm:
        # Display in the model's physics-normalized RFT space (dPhase / dLogAmp or Diff dX/dY)
        ch_mode = pull_meta['channel_modes'][channels.index(channel)]
        orig_disp = out['target_norm'][0, index].numpy()
        pred_disp = out['pred_norm'][0, index].numpy()
        y_title = ('ΔPhase (P90 norm)' if comp_idx == 0 else 'ΔLog-Amp (P90 norm)') if ch_mode == 'abs' else f'Δ{component} (P90 norm)'
    else:
        orig_disp = normalized(x[0, index].numpy())
        pred_disp = normalized(out['reconstruction'][0, index].numpy())
        y_title = 'Normalized'

    original = x[0, index].numpy()
    pred = out['reconstruction'][0, index].numpy()
    error = np.abs(pred - original)
    t = np.arange(len(frames))
    patches = t // model.patch_size
    latent = out['mu'][0, patches].T.numpy().astype(np.float64)  # [D, T]
    flags = frames['flag']

    if exclude_outliers:
        keep = (t >= start) & (t <= end) & (flags == 0)
        sl = slice(start, end + 1)
        t_view = t[sl]
        flags_view = flags[sl]
        clean_view = flags_view == 0
        orig_view = np.where(clean_view, orig_disp[sl], np.nan)
        pred_view = np.where(clean_view, pred_disp[sl], np.nan)
        err_view = np.where(clean_view, error[sl], np.nan)
        latent_view = np.where(clean_view[None, :], latent[:, sl], np.nan)
        metric_err = error[keep] if keep.any() else error[sl]
        scope_label = (f'{int(keep.sum())} in-gate clean frames '
                       f'(excluded {len(t) - int(keep.sum())} out-of-gate/flagged)')
    else:
        t_view = t
        flags_view = flags
        orig_view = orig_disp
        pred_view = pred_disp
        err_view = error
        latent_view = latent
        metric_err = error
        scope_label = f'all {len(t)} frames'

    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=.045,
                        row_heights=[.4, .2, .3, .1])
    for row, name, values, color in [
        (1, 'Original', orig_view, '#2563eb'),
        (1, 'Reconstruction', pred_view, '#e66101'),
        (2, 'Absolute error', err_view, '#e66101'),
    ]:
        fig.add_scatter(x=t_view.tolist(), y=values.tolist(), name=name, mode='lines',
                        line=dict(color=color, shape='hv' if row == 3 else 'linear'), row=row, col=1)
    fig.add_heatmap(x=t_view.tolist(), z=latent_view.tolist(), colorscale='RdBu',
                    zmid=0, showscale=False, name='Latent', row=3, col=1)
    fig.add_bar(x=t_view.tolist(), y=flags_view.tolist(), name='Flag', marker_color='#8b5cf6', row=4, col=1)
    if not exclude_outliers:
        for boundary in (start, end):
            fig.add_vline(x=boundary, line_dash='dot', line_color='#888', row=1, col=1)
    for row, title in enumerate([y_title, '|Error| raw', 'Latent μ', 'Flag'], 1):
        fig.update_yaxes(title_text=title, row=row, col=1)
    fig.update_xaxes(title_text='Frame index', row=4, col=1)
    fig.update_layout(height=830, legend_orientation='h', margin=dict(t=15, b=55))
    return (f'**{component} · {scope_label} (raw units)** · RMSE {np.sqrt((metric_err**2).mean()):.2f}'
            f' · Mean absolute error {metric_err.mean():.2f} · {model.patch_size} frames/patch'), fig


def build_app():
    with gr.Blocks(title='FER · AE reconstruction') as app:
        gr.Markdown('# AE reconstruction\nCompare raw `ae` (8-ch) and `ae_normalized_rft` (12-ch) checkpoints. '
                    'Use `outputs/database/rft_v2` to view both 4-channel and 6-channel models.')
        with gr.Row():
            choices = checkpoints()
            checkpoint = gr.Dropdown(choices, value=next(iter(choices), None), label='AE checkpoint', interactive=True, scale=4)
            refresh = gr.Button('Refresh checkpoints')
        refresh.click(lambda: gr.update(choices=checkpoints(), value=None), outputs=checkpoint)
        state, pull, channel, panel, scan = browser(with_meta=True, default_root=ROOT_V2,
                                                    channel_label='Channel (Abs / Diff)')
        with panel:
            with gr.Row():
                component = gr.Radio(['X', 'Y'], value='X', label='Component (X / ΔPhase vs Y / ΔLog-Amp)', scale=2)
                exclude_outliers = gr.Checkbox(value=True, label='Exclude Outliers (out-of-gate & flag ≠ 0)', scale=2)
            summary = gr.Markdown()
            plot = gr.Plot(label='Signal and latent features')
        inputs = [state, pull, channel, component, checkpoint, exclude_outliers]
        scan.then(preview, inputs, [summary, plot])
        gr.on([pull.input, channel.input, component.input, checkpoint.change, exclude_outliers.input],
              preview, inputs, [summary, plot])
    return app


if __name__ == '__main__':
    build_app().launch(server_name='127.0.0.1', share=False)
