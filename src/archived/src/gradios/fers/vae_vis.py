"""Inspect deterministic full-pull VAE reconstructions and patch posteriors."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from einops import rearrange
from plotly.subplots import make_subplots

from dataset.lance_fer import CHANNELS
from src.models.vae import LitVAE
from .browser import browser, gr, normalized

ROOT = Path('outputs')


def checkpoints():
    candidates = [*ROOT.glob('vae/*/checkpoints/*.ckpt'), *ROOT.glob('ae/*/checkpoints/*.ckpt')]
    return sorted(str(p.relative_to(ROOT)) for p in candidates
                  if p.is_file() and p.resolve().is_relative_to(ROOT.resolve()))


@lru_cache(maxsize=2)
def load_model(path, modified_ns):
    return LitVAE.load_from_checkpoint(path, map_location='cpu', weights_only=True).eval()


@torch.inference_mode()
def preview(data, pull, channel, component, checkpoint):
    if checkpoint not in checkpoints():
        return 'Select a VAE checkpoint. Refresh after the first validation epoch.', None
    if not data or pull not in data[1] or channel not in data[0]:
        return 'Select a scan and pull.', None
    path = ROOT / checkpoint
    try:
        model = load_model(path, path.stat().st_mtime_ns)
    except Exception:
        return 'Cannot load this VAE checkpoint. Refresh or select another checkpoint.', None
    channels, pulls, _, gates = data
    if channel not in CHANNELS or not set(CHANNELS).issubset(channels) or model.channels != 8:
        return 'Select a compatible absolute-channel scan.', None
    frames = pulls[pull]
    pairs = torch.from_numpy(frames['pairs'].copy()).float()[:, [channels.index(c) for c in CHANNELS]]
    x = rearrange(pairs, 't c p -> 1 (c p) t')
    out = model({'x': x, 'valid': torch.ones(1, len(frames), dtype=torch.bool)})
    index = 2 * CHANNELS.index(channel) + 'XY'.index(component)
    original = x[0, index].numpy()
    pred = out['reconstruction'][0, index].numpy()
    error = np.abs(pred - original)
    t = np.arange(len(frames))
    patches = t // model.patch_size
    kl = out['patch_kl'][0].numpy()
    fig = make_subplots(rows=5, cols=1, shared_xaxes=True, vertical_spacing=.045,
                        row_heights=[.36, .16, .14, .24, .10])
    for row, name, values, color in [
        (1, 'Original', normalized(original), '#2563eb'),
        (1, 'Reconstruction', normalized(pred), '#e66101'),
        (2, 'Absolute error', error, '#e66101'),
        (3, 'Patch KL', kl[patches], '#0d9488'),
    ]:
        fig.add_scatter(x=t.tolist(), y=values.tolist(), name=name, mode='lines',
                        line=dict(color=color, shape='hv' if row == 3 else 'linear'), row=row, col=1)
    fig.add_heatmap(x=t.tolist(), z=out['mu'][0, patches].T.tolist(), colorscale='RdBu',
                    zmid=0, showscale=False, name='Posterior mean', row=4, col=1)
    fig.add_bar(x=t.tolist(), y=frames['flag'].tolist(), name='Flag', marker_color='#8b5cf6', row=5, col=1)
    for boundary in gates[pull]:
        fig.add_vline(x=boundary, line_dash='dot', line_color='#888', row=1, col=1)
    for row, title in enumerate(['Normalized', '|Error| raw', 'KL (nats)', 'Latent μ', 'Flag'], 1):
        fig.update_yaxes(title_text=title, row=row, col=1)
    fig.update_xaxes(title_text='Frame index', row=5, col=1)
    fig.update_layout(height=830, legend_orientation='h', margin=dict(t=15, b=55))
    return (f'**{component} · all {len(t)} frames (raw units)** · RMSE {np.sqrt((error**2).mean()):.2f}'
            f' · Mean absolute error {error.mean():.2f} · {model.patch_size} frames/patch', fig)


def build_app():
    with gr.Blocks(title='FER · VAE reconstruction') as app:
        gr.Markdown('# VAE reconstruction\nFull input, decoded from the posterior mean. Dotted lines mark sample gates. '
                    'KL and latent means use all channels and repeat across each patch. They are exploratory signals.')
        with gr.Row():
            checkpoint = gr.Dropdown(checkpoints(), value=None, label='VAE / deterministic AE checkpoint', interactive=True, scale=4)
            refresh = gr.Button('Refresh checkpoints')
        refresh.click(lambda: gr.update(choices=checkpoints(), value=None), outputs=checkpoint)
        state, pull, channel, panel, scan = browser(with_keys=True)
        with panel:
            component = gr.Radio(['X', 'Y'], value='X', label='Component')
            summary = gr.Markdown()
            plot = gr.Plot(label='Signal and latent features')
        inputs = [state, pull, channel, component, checkpoint]
        scan.then(preview, inputs, [summary, plot])
        gr.on([pull.input, channel.input, component.input, checkpoint.change], preview, inputs, [summary, plot])
    return app


if __name__ == '__main__':
    build_app().launch(server_name='127.0.0.1', share=False)
