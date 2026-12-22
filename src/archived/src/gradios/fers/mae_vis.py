"""Inspect MAE masks and local Lightning checkpoint reconstructions."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from plotly.subplots import make_subplots
import yaml

from .browser import browser, gr, normalized
import torch
from einops import rearrange
from dataset.lance_fer import CHANNELS
from src.models.lightning_mae import LitMAE
from src.models.mae import patch_mask


ROOT = Path('outputs/mae')


def checkpoints():
    return sorted(str(p.relative_to(ROOT)) for p in ROOT.glob('*/checkpoints/*.ckpt')
                  if p.is_file() and p.resolve().is_relative_to(ROOT.resolve()))


@lru_cache(maxsize=2)
def load_model(path, modified_ns):
    return LitMAE.load_from_checkpoint(path, map_location='cpu', weights_only=True).eval().model


def checkpoint_model(name):
    if name not in checkpoints():
        raise ValueError('Unknown checkpoint')
    path = ROOT / name
    return load_model(path, path.stat().st_mtime_ns)


@torch.inference_mode()
def reconstruct(model, channels, frames, key, channel, component, epoch):
    order = [channels.index(name) for name in CHANNELS]
    pairs = torch.from_numpy(frames['pairs'].copy()).float()[:, order]
    x = rearrange(pairs, 't c p -> 1 (c p) t')
    result = model(x, torch.ones(1, len(frames), dtype=torch.bool), [key], epoch=epoch)
    index = 2 * CHANNELS.index(channel) + 'XY'.index(component)
    return (result['patch_mask'][0].numpy(), result['mask'][0].numpy(),
            result['reconstruction'][0, index].numpy())


def preview(data, pull, channel, component, seed, epoch, size, ratio, checkpoint=None):
    if not data or pull not in data[1] or channel not in data[0]:
        return '', None, []
    channels, pulls, keys = data[:3]
    frames = pulls[pull]
    length = len(frames)
    model = None
    if checkpoint:
        try:
            model = checkpoint_model(checkpoint)
        except Exception:
            return 'Cannot load this checkpoint. Refresh the list or choose a compatible MAE.', None, []
        if channel not in CHANNELS or not set(CHANNELS).issubset(channels) or model.channels != 8:
            return 'Select an absolute channel from a compatible FER scan.', None, []
        size, seed, ratio = model.patch_size, model.mask_seed, model.mask_ratio
    if seed is None or epoch is None or size is None or size < 1 or size >= length:
        return 'Enter a seed, epoch and patch size smaller than the pull length.', None, []
    size = int(size)
    count = (length + size - 1) // size
    if model is None:
        hidden = patch_mask([count], count, ratio, int(seed), int(epoch), [keys[pull]])[0].numpy()
        mask = np.repeat(hidden, size)[:length]
    else:
        hidden, mask, reconstructed = reconstruct(model, channels, frames, keys[pull], channel, component, int(epoch))
    signal = normalized(frames['pairs'][:, channels.index(channel), 'XY'.index(component)])
    indices = list(range(length))
    details = np.column_stack((np.arange(length) // size, frames['flag'])).tolist()
    heights = [.44, .44, .12] if model is None else [.36, .26, .20, .10, .08]
    bottom = len(heights)
    fig = make_subplots(rows=bottom, cols=1, shared_xaxes=True, row_heights=heights,
                        vertical_spacing=.045)
    visible = [None if hide else float(value) for value, hide in zip(signal, mask)]
    for row, (name, values, color) in enumerate([
        ('Normalized', signal.tolist(), '#2563eb'), ('Visible input', visible, '#0d9488')
    ], 1):
        fig.add_scatter(x=indices, y=values, mode='lines+markers', marker_size=3,
                        line=dict(color=color, simplify=False), name=name, connectgaps=False,
                        customdata=details, row=row, col=1,
                        hovertemplate='Frame %{x} · %{y:.6f}<br>Patch %{customdata[0]} · Flag %{customdata[1]}<extra>%{fullData.name}</extra>')
        fig.update_yaxes(title_text=f'{name} {component}', row=row, col=1)
    fig.update_yaxes(matches='y', row=2, col=1)
    if model is not None:
        pred = normalized(reconstructed)
        error = np.abs(pred - signal)
        for row, values, name in [(1, pred, 'Reconstructed'), (3, error, 'Absolute error')]:
            fig.add_scatter(x=indices, y=[float(v) if m else None for v, m in zip(values, mask)],
                            name=name, mode='lines+markers', marker_size=4, line_color='#e66101',
                            hovertemplate='Frame %{x} · %{y:.6f}<extra>%{fullData.name}</extra>', row=row, col=1)
        fig.update_yaxes(title_text='|Error|', row=3, col=1)
        fig.add_bar(x=indices, y=frames['flag'].tolist(), name='Flag', marker_color='#8b5cf6', row=4, col=1)
        fig.update_yaxes(title_text='Flag', row=4, col=1)
        if len(data) > 3:
            for boundary in data[3][pull]:
                fig.add_vline(x=boundary, line_dash='dot', line_color='#888', row=1, col=1)
    states = ['Masked' if m else 'Visible' for m in mask]
    fig.add_heatmap(x=indices, y=['Mask'], z=[mask.astype(int).tolist()], text=[states],
                    colorscale=[[0, '#0d9488'], [1, '#f59e0b']], showscale=False, zmin=0, zmax=1,
                    hovertemplate='Frame %{x} · %{text}<extra></extra>', row=bottom, col=1)
    fig.update_yaxes(fixedrange=True, row=bottom, col=1)
    fig.update_xaxes(title_text='Frame index', row=bottom, col=1)
    fig.update_layout(height=540 if model is None else 810, showlegend=False, margin=dict(t=15, b=55, l=85, r=25))
    summary = (f'**{mask.sum()} / {length} frames hidden ({mask.mean():.1%})** · '
               f'{hidden.sum()} / {count} patches masked · Teal: visible · Amber: masked')
    if model is not None:
        residual = reconstructed[mask] - frames['pairs'][mask, channels.index(channel), 'XY'.index(component)]
        summary += (f'\n\n**Masked {component} only (raw units)** · RMSE {np.sqrt(np.mean(residual**2)):.2f}'
                    f' · Mean absolute error {np.abs(residual).mean():.2f}'
                    '\n\nBlue: original · Orange: predictions on hidden frames · Dotted lines: sample gates')
    rows = [[i, i*size, min((i+1)*size, length)-1, 'Masked' if m else 'Visible']
            for i, m in enumerate(hidden)]
    return summary, fig, rows


def build_app():
    config = yaml.safe_load(Path('configs/mae/baseline.yaml').read_text())
    with gr.Blocks(title='FER · MAE reconstruction') as app:
        gr.Markdown('# MAE reconstruction\nSelect a symmetric-normalization checkpoint or leave blank for masking only. '
                    'Epoch 0 uses the validation mask. Changing the mask epoch does not change model weights.')
        with gr.Row():
            checkpoint = gr.Dropdown(checkpoints(), value=None, label='Lightning checkpoint (.ckpt)', interactive=True, scale=4)
            refresh = gr.Button('Refresh checkpoints')
        refresh.click(lambda: gr.update(choices=checkpoints(), value=None), outputs=checkpoint)
        state, pull, channel, panel, scan = browser(with_keys=True)
        with panel:
            with gr.Row():
                component = gr.Radio(['X', 'Y'], value='X', label='Component')
                seed = gr.Number(value=config['mask_seed'], precision=0, label='Mask seed')
                epoch = gr.Number(value=0, minimum=0, precision=0, label='Epoch')
                size = gr.Number(value=config['patch_size'], minimum=1, precision=0, label='Frames per patch')
                ratio = gr.Slider(.01, .99, value=config['mask_ratio'], step=.01, label='Mask ratio')
            summary = gr.Markdown()
            plot = gr.Plot(label='Signal and masked frames')
            table = gr.Dataframe(headers=['Patch', 'First frame', 'Last frame (inclusive)', 'State'], interactive=False)
        def settings(name):
            if not name:
                return [gr.update(interactive=True) for _ in range(3)]
            try:
                model = checkpoint_model(name)
            except Exception:
                return [gr.update(interactive=False) for _ in range(3)]
            return [gr.update(value=v, interactive=False) for v in (model.mask_seed, model.patch_size, model.mask_ratio)]

        inputs = [state, pull, channel, component, seed, epoch, size, ratio, checkpoint]
        outputs = [summary, plot, table]
        scan.then(preview, inputs, outputs)
        checkpoint.change(settings, checkpoint, [seed, size, ratio]).then(preview, inputs, outputs)
        gr.on([pull.input, channel.input, component.input, seed.input, epoch.change, size.input,
               ratio.release], preview, inputs, outputs)
    return app


if __name__ == '__main__':
    build_app().launch(server_name='127.0.0.1', share=False)
