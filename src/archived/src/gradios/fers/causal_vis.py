from pathlib import Path
import torch
from plotly.subplots import make_subplots
from models.causal import LitCausal
from dataset.lance_fer import CHANNELS
from dataset.splits import PARTS, read_manifest
from .browser import browser, gr


def checkpoints():
    return sorted(map(str, Path('outputs/causal').glob('*/checkpoints/best-*.ckpt')))


def correlations(pred, y, flags, k, clean):
    # Compare pred[t] with y[t-lag] on common support for all five lags.
    start = max(k, 2)
    t = torch.arange(len(y))[start:-2]
    if clean and len(t):
        t = t[~flags.unfold(0, start+3, 1).any(1)]
    values = []
    for lag in range(-2, 3):
        if len(t) < 3:
            values.append('—')
            continue
        r = torch.corrcoef(torch.stack((pred[t-k], y[t-lag])).double())[0, 1]
        values.append(f'{r:.5f}' if torch.isfinite(r) else '—')
    return f'{len(t)} | ' + ' | '.join(values)


def diagnostics(pred, y, flags, k):
    origin = y[:-k]
    target = y[k:]
    flagged = flags.unfold(0, k+1, 1).any(1)
    lines = ['| Window | N | Model MAE | Persistence MAE | Mean absolute forecast adjustment |',
             '|---|---:|---:|---:|---:|']
    errors = ((pred-target).abs(), (origin-target).abs(), (pred-origin).abs())
    for label, mask in [('Unflagged', ~flagged), ('Flagged', flagged)]:
        means = [f'{v[mask].mean():.2f}' if mask.any() else '—' for v in errors]
        lines.append(f'| {label} | {int(mask.sum())} | ' + ' | '.join(means) + ' |')
    lines += ['', 'Flags cover origin through target. Adjustment = forecast minus persistence.', '',
              '| Level correlation | N | −2 | −1 | 0 | +1 | +2 |', '|---|---:|---:|---:|---:|---:|---:|']
    for clean, label in [(False, 'All'), (True, 'Unflagged')]:
        lines.append(f'| {label} | {correlations(pred, y, flags, k, clean)} |')
    lines += ['', 'Positive lag means the forecast trails observations. All lags use the same targets; '
              'unflagged also excludes flags within ±2 frames. — = insufficient data or constant trace.']
    return '\n'.join(lines)


@torch.inference_mode()
def preview(data, pull, channel, component, path):
    if not data or pull not in data[1] or channel not in CHANNELS or path not in checkpoints():
        return 'Select a pull and checkpoint.', None
    names, pulls = data[:2]
    frames = pulls[pull]
    model = LitCausal.load_from_checkpoint(path, map_location='cpu', weights_only=True).eval()
    k = model.hparams.horizon
    if len(frames) <= k or not set(CHANNELS).issubset(names):
        return 'Incompatible pull.', None
    x = torch.tensor(frames['pairs'].copy()).float()[:, [names.index(c) for c in CHANNELS]].flatten(1)
    i = CHANNELS.index(channel)*2 + 'XY'.index(component)
    pred = model(dict(x=x.T[None], valid=torch.ones(1,len(x),dtype=torch.bool)))['prediction'][0,:,i]
    y = x[:,i]
    flags = torch.tensor(frames['flag'].copy()).bool()
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=.045,
                        row_heights=[.36,.27,.25,.12])
    fig.add_scatter(y=y.tolist(), name='Observed', line_color='#2563eb', row=1, col=1)
    origin = y[:-k]
    for row, label, values, color in [
        (1, 'Transformer', pred, '#e66101'), (1, f'Persistence (t−{k})', origin, '#8750af'),
        (2, 'Observed Δ', y[k:]-origin, '#2563eb'), (2, 'Forecast Δ', pred-origin, '#e66101'),
        (3, 'Model error', (pred-y[k:]).abs(), '#e66101'), (3, 'Persistence error', (origin-y[k:]).abs(), '#8750af')]:
        fig.add_scatter(x=list(range(k,len(y))), y=values.tolist(), name=label, mode='lines',
                        line=dict(color=color, dash='dot' if label.startswith('Persistence') else 'solid'),
                        customdata=list(range(len(pred))), hovertemplate='Origin %{customdata} → target %{x}: %{y:.2f}',
                        row=row, col=1)
    fig.add_bar(y=frames['flag'].tolist(), name='Flag', row=4, col=1)
    for row, title in enumerate(['Counts', 'Change', 'Absolute error', 'Flag'], 1):
        fig.update_yaxes(title_text=title, row=row, col=1)
    fig.update_xaxes(title_text='Target frame',row=4,col=1)
    fig.update_layout(height=820, hovermode='x unified', legend_orientation='h')
    split = 'unknown'
    if len(data) > 2 and pull in data[2] and Path('outputs/data.yml').exists():
        manifest = read_manifest('outputs/data.yml')
        key = [*data[2][pull][:2], pull]
        split = next((part for part in PARTS if key in manifest[part]), 'unknown')
    summary = f'**Split: {split}** · horizon {k} · raw counts · residual={model.hparams.residual}'
    summary += '\n\n' + diagnostics(pred, y, flags, k)
    if k == 1:
        sharp = x.diff(dim=0).norm(dim=1) >= 564.2351684570312
        onset = sharp & ~torch.cat((sharp.new_zeros(1), sharp[:-1]))
        summary += '\n\nSharp onset: joint change crosses 564.24 counts (training P95), flags included. '
        for label, mask in [('Onset', onset), ('Following frame', torch.cat((onset.new_zeros(1), onset[:-1])))]:
            if mask.any():
                a, b = ((v-y[1:]).abs()[mask].mean() for v in (pred, origin))
                summary += f'{label} (n={int(mask.sum())}): model MAE {a:.2f}, persistence {b:.2f}. '
    return summary, fig


def build_app():
    with gr.Blocks() as app:
        path = gr.Dropdown(checkpoints(), label='Causal checkpoint')
        state,pull,channel,panel,event = browser(with_keys=True, channel_label='X/Y channel · raw counts')
        with panel:
            component = gr.Radio(['X','Y'],value='X')
            outputs = [gr.Markdown(), gr.Plot()]
        inputs = [state,pull,channel,component,path]
        event.then(preview,inputs,outputs)
        gr.on([pull.input,channel.input,component.input,path.change],preview,inputs,outputs)
    return app


if __name__ == '__main__':
    build_app().launch(share=False)
