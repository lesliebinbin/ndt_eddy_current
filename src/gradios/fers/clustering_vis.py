"""Run locally with mise run fers vis --clustering."""
import numpy as np
import torch
from plotly.subplots import make_subplots

from fers.database import ROOT_V2
from fers.scaling import MV_PER_COUNT, nominalize_rft
from src.fers.clustering import dbscan, k_means
from src.fers.clustering.features import features
from src.fers.clustering.metrics import silhouette_score
from .basic_vis import _pull_nominal_for_channel
from .browser import browser, gr

EXCLUDED = -2
PALETTE = ['#2563eb', '#059669', '#9333ea', '#e69f00', '#0891b2', '#be5098',
           '#475569', '#84a12b', '#6244ad', '#986739', '#00806a', '#548ad1']


def _extract_2d(frames, ch_idx, pull_meta, feature_space):
    pairs = frames['pairs'][:, ch_idx].astype(np.float64)
    mv_scale = float(pull_meta.get('mv_per_count') or MV_PER_COUNT)
    ch_mode = pull_meta['channel_modes'][ch_idx]
    if feature_space == 'RFT Nominalized':
        nom = _pull_nominal_for_channel(frames, ch_idx, pull_meta)
        xy_t = torch.from_numpy(pairs[:, None, :].astype(np.float32))
        nom_t = torch.from_numpy(nom[None, :])
        out = nominalize_rft(xy_t, nom_t, [ch_mode], mv_per_count=mv_scale)[:, 0, :].numpy().astype(np.float64)
        if ch_mode == 'abs':
            return np.degrees(out), ('ΔPhase (°)', 'ΔLog-Amp (180/π·ln|z/z₀|)')
        return out, ('ΔX (mV)', 'ΔY (mV)')
    return pairs * mv_scale, ('X (mV)', 'Y (mV)')


def analyze(data, choice, channel, method, feature_space, gated_clean_only, weight, eps, minimum, k):
    if not data or choice not in data[1] or channel not in data[0]:
        return None, '', None
    channels, pulls, meta_map = data
    frames = pulls[choice]
    pull_meta = meta_map[choice]
    ch_idx = channels.index(channel)
    n_total = len(frames)
    values_2d, (axis_a, axis_b) = _extract_2d(frames, ch_idx, pull_meta, feature_space)

    all_idx = np.arange(n_total)
    if gated_clean_only:
        in_gate = (all_idx >= pull_meta['start']) & (all_idx <= pull_meta['end'])
        active_mask = in_gate & (frames['flag'] == 0)
    else:
        active_mask = np.ones(n_total, dtype=bool)

    active_idx = np.flatnonzero(active_mask)
    if len(active_idx) == 0:
        return None, 'No frames remain after gate/saturation filter.', None

    points = features(values_2d[active_idx], weight, indices=active_idx, total_length=n_total)
    if method == 'DBSCAN':
        active_labels = dbscan.cluster(points, eps, minimum)
    else:
        if k > len(np.unique(points, axis=0)):
            return None, 'Reduce K: fewer distinct observations than clusters.', None
        active_labels = k_means.cluster(points, k)

    labels = np.full(n_total, EXCLUDED, dtype=np.int64)
    labels[active_idx] = active_labels

    assigned = active_labels >= 0
    count = len(np.unique(active_labels[assigned]))
    noise = int((~assigned).sum())
    excluded = int(n_total - len(active_idx))
    score = 'N/A'
    if 1 < count < assigned.sum():
        score = f'{silhouette_score(points[assigned], active_labels[assigned]):.3f}'
    summary = (f"**{pull_meta['modality']}** · {pull_meta['instrument']} · **{count} clusters** · "
               f"{noise}/{len(active_idx)} noise ({noise/len(active_idx):.1%}) · "
               f"{excluded} excluded (out-of-gate/saturated) · "
               f"Silhouette (excl. noise): **{score}**")

    details = np.column_stack((values_2d, frames['flag']))
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                        row_heights=[0.78, 0.22])

    # Background line for the primary axis on active frames so temporal context is clear.
    trace_y = np.where(active_mask, values_2d[:, 0], np.nan)
    fig.add_scatter(x=all_idx.tolist(), y=trace_y.tolist(), mode='lines', name=axis_a,
                    line=dict(color='#cbd5e1', width=1.2), showlegend=False, hoverinfo='skip', row=1, col=1)

    # Draw excluded first, then clusters, then noise on top so isolated points stay visible.
    order = sorted(np.unique(labels), key=lambda n: (n == -1, n != EXCLUDED, n))
    for label in order:
        idx = np.flatnonzero(labels == label)
        if label == EXCLUDED:
            name, color, size = 'Excluded (gate/flag)', '#94a3b8', 5
            y_vals = [0] * len(idx)
        elif label == -1:
            name, color, size = 'Noise (-1)', '#e11d28', 8
            y_vals = values_2d[idx, 0].tolist()
        else:
            name, color, size = f'Cluster {label}', PALETTE[label % len(PALETTE)], 7
            y_vals = values_2d[idx, 0].tolist()

        if label != EXCLUDED:
            fig.add_scatter(
                x=idx.tolist(), y=y_vals, mode='markers', name=name, legendgroup=name,
                customdata=details[idx].tolist(), marker=dict(size=size, color=color),
                hovertemplate=(f'Frame %{{x}}<br>{axis_a}: %{{customdata[0]:.3f}}'
                               f'<br>{axis_b}: %{{customdata[1]:.3f}}'
                               '<br>Flag: %{customdata[2]}<extra>%{fullData.name}</extra>'),
                row=1, col=1,
            )
        fig.add_scatter(
            x=idx.tolist(), y=[0] * len(idx), mode='markers', name=name, legendgroup=name,
            showlegend=bool(label == EXCLUDED), customdata=details[idx].tolist(),
            marker=dict(size=size, color=color),
            hovertemplate=(f'Frame %{{x}}<br>{axis_a}: %{{customdata[0]:.3f}}'
                           f'<br>{axis_b}: %{{customdata[1]:.3f}}'
                           '<br>Flag: %{customdata[2]}<extra>%{fullData.name}</extra>'),
            row=2, col=1,
        )

    for boundary in (pull_meta['start'], pull_meta['end']):
        fig.add_vline(x=boundary, line_dash='dot', line_color='#888', row=1, col=1)
        fig.add_vline(x=boundary, line_dash='dot', line_color='#888', row=2, col=1)

    fig.update_yaxes(title_text=axis_a, automargin=True, row=1, col=1)
    fig.update_yaxes(visible=False, fixedrange=True, range=[-1, 1], row=2, col=1)
    fig.update_xaxes(title_text='Frame index', tickformat='d', minallowed=-1, zeroline=False, row=2, col=1)
    fig.update_layout(
        height=460, margin=dict(t=55, b=50, l=75, r=25), dragmode='zoom',
        legend=dict(orientation='h', y=1.06, yanchor='bottom'),
    )

    label_text = lambda v: 'Excluded' if v == EXCLUDED else ('Noise (-1)' if v == -1 else str(int(v)))
    rows = [[i, f'({pair[0]:.3f}, {pair[1]:.3f})', int(frames['flag'][i]), label_text(labels[i])]
            for i, pair in enumerate(values_2d)]
    return fig, summary, {'headers': ['Frame', f'({axis_a}, {axis_b})', 'Flag', 'Cluster'], 'data': rows}


def build_app():
    with gr.Blocks(title='FER clustering', delete_cache=(600, 3600)) as app:
        gr.Markdown('# FER clustering · mlpack\nEach fit uses one pull and channel (defaults to `outputs/database/rft_v2`). '
                    'Cluster IDs are local to that fit. Noise means low density, not a confirmed defect.')
        state, pull, channel, panel, scan = browser(
            with_meta=True, default_root=ROOT_V2, channel_label='Channel (Abs / Diff)')
        with panel:
            with gr.Row():
                method = gr.Radio(['DBSCAN', 'K-Means'], value='DBSCAN', label='Algorithm', scale=1)
                feature_space = gr.Radio(['RFT Nominalized', 'Cartesian (mV)'], value='RFT Nominalized',
                                         label='Feature space', scale=2)
                gated_clean = gr.Checkbox(value=True, label='Gated & unflagged only (flag = 0)', scale=1)
            with gr.Row():
                weight = gr.Slider(0, 10, value=1, step=0.1, label='Frame weight · 0 ignores frame order')
                eps = gr.Slider(0.01, 5, value=0.3, step=0.01, label='DBSCAN · eps')
                minimum = gr.Slider(2, 50, value=5, step=1, label='DBSCAN · min samples')
                k = gr.Slider(2, 12, value=3, step=1, label='K-Means · K', visible=False)
            summary = gr.Markdown()
            plot = gr.Plot(label='Cluster assignment by frame')
            table = gr.Dataframe(interactive=False)
        inputs = [state, pull, channel, method, feature_space, gated_clean, weight, eps, minimum, k]
        outputs = [plot, summary, table]
        method.input(lambda m: [gr.update(visible=m == 'DBSCAN'), gr.update(visible=m == 'DBSCAN'),
                                gr.update(visible=m == 'K-Means')], method, [eps, minimum, k])
        scan.then(analyze, inputs, outputs)
        gr.on([pull.input, channel.input, method.input, feature_space.input, gated_clean.input,
               weight.release, eps.release, minimum.release, k.release], analyze, inputs, outputs)
    return app


if __name__ == '__main__':
    build_app().launch(server_name='127.0.0.1', share=False)
