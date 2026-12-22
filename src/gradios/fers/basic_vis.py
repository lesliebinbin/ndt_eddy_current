"""Local FER signal viewer (supports rft_v2 and legacy archives): mise run fers vis --basic"""
import math

import numpy as np
import torch
from plotly.subplots import make_subplots

from fers.database import ROOT_V2
from fers.scaling import MV_PER_COUNT, nominalize_rft
from .browser import browser, format_xy, gr, normalized


def _pull_nominal_for_channel(frames, ch_idx, pull_meta):
    stored = pull_meta.get('pull_nominal_xy')
    if stored and ch_idx < len(stored):
        return np.asarray(stored[ch_idx], dtype=np.float32)
    start, end = pull_meta['start'], pull_meta['end']
    gated = frames[start:end + 1]
    clean = gated[gated['flag'] == 0]
    src = clean if len(clean) else gated
    return np.median(src['pairs'][:, ch_idx].astype(np.float32), axis=0)


def components(frames, ch_idx, mode, pull_meta, mask_saturated=True):
    pairs = frames['pairs'][:, ch_idx].astype(np.float64)
    flags = frames['flag']
    mv_scale = float(pull_meta.get('mv_per_count') or MV_PER_COUNT)
    ch_mode = pull_meta['channel_modes'][ch_idx]
    saturated = flags != 0

    if mode == 'RFT Nominalized':
        nom = _pull_nominal_for_channel(frames, ch_idx, pull_meta)
        xy_t = torch.from_numpy(pairs[:, None, :].astype(np.float32))
        nom_t = torch.from_numpy(nom[None, :])
        out = nominalize_rft(xy_t, nom_t, [ch_mode], mv_per_count=mv_scale)[:, 0, :].numpy().astype(np.float64)
        if ch_mode == 'abs':
            # Match Adept Pro display: degrees for both phase and (180/pi)*ln(|z/z_ref|)
            s1 = np.degrees(out[:, 0])
            s2 = np.degrees(out[:, 1])
            labels = ('ΔPhase (°)', 'ΔLog-Amp (180/π·ln|z/z₀|)')
            summary = f'Nominal z₀ = ({nom[0]:.1f}, {nom[1]:.1f}) counts · {ch_mode.upper()} mode'
        else:
            s1, s2 = out[:, 0], out[:, 1]
            labels = ('ΔX (mV)', 'ΔY (mV)')
            summary = f'Nominal z₀ = ({nom[0]:.1f}, {nom[1]:.1f}) counts · {ch_mode.upper()} mode'
        series = (s1, s2)
    elif mode == 'Polar':
        xy_mv = pairs * mv_scale
        amp = np.hypot(xy_mv[:, 0], xy_mv[:, 1])
        phase = np.degrees(np.arctan2(xy_mv[:, 1], xy_mv[:, 0]))
        phase[amp == 0] = np.nan
        labels, series, summary = ('Amplitude (mV)', 'Phase (°)'), (amp, phase), f'Scale: {mv_scale:.6f} mV/count'
    elif mode == 'PCA':
        xy_mv = pairs * mv_scale
        valid_mask = (~saturated) if (mask_saturated and (~saturated).any()) else np.ones(len(pairs), dtype=bool)
        center = xy_mv[valid_mask].mean(axis=0)
        centered = xy_mv - center
        fit_c = centered[valid_mask]
        energy, axes = np.linalg.eigh(fit_c.T @ fit_c)
        w = axes[:, -1]
        w = w * np.sign(w[np.abs(w).argmax()]) if np.any(w) else w
        summary = 'No variation · explained variance and weights undefined'
        if energy.sum() > 0:
            summary = (f'Explained variance: {energy[-1] / energy.sum():.2%} · '
                       f'X weight: {w[0]:.4f} · Y weight: {w[1]:.4f}')
        labels, series = ('PC1 score (mV)',), (centered @ w,)
    else:  # Cartesian (mV)
        xy_mv = pairs * mv_scale
        labels, series, summary = ('X (mV)', 'Y (mV)'), (xy_mv[:, 0], xy_mv[:, 1]), f'Scale: {mv_scale:.6f} mV/count'

    if mask_saturated:
        series = tuple(np.where(saturated, np.nan, arr) for arr in series)
    return labels, series, summary


def render(data, choice, channel, mode='RFT Nominalized', exclude_outliers=True):
    if not data or choice not in data[1] or channel not in data[0]:
        return '', None, None
    channels, pulls, meta_map = data
    frames = pulls[choice]
    pull_meta = meta_map[choice]
    ch_idx = channels.index(channel)
    labels, series, summary = components(frames, ch_idx, mode, pull_meta, mask_saturated=exclude_outliers)

    start, end = pull_meta['start'], pull_meta['end']
    sl = slice(start, end + 1) if exclude_outliers else slice(None)
    indices = list(range(len(frames)))[sl]
    mv_scale = float(pull_meta.get('mv_per_count') or MV_PER_COUNT)
    pairs_mv = frames['pairs'][:, ch_idx].astype(np.float64) * mv_scale
    details = np.column_stack((pairs_mv, frames['flag']))[sl].tolist()

    n_sig = len(series)
    row_heights = [0.43, 0.43, 0.14] if n_sig == 2 else [0.80, 0.20]
    fig = make_subplots(rows=n_sig + 1, cols=1, shared_xaxes=True,
                        vertical_spacing=0.055, row_heights=row_heights)
    for row, (label, values, color) in enumerate(zip(labels, series, ['#2563eb', '#e87918']), 1):
        fig.add_scatter(x=indices, y=values[sl].tolist(), name=label, mode='lines',
                        line=dict(color=color, simplify=False), customdata=details,
                        hovertemplate=('Frame %{x} · %{y:.4g}<br>X: %{customdata[0]:.3f} mV · '
                                       'Y: %{customdata[1]:.3f} mV<br>Flag: %{customdata[2]}<extra>%{fullData.name}</extra>'),
                        row=row, col=1)
        fig.update_yaxes(title_text=label, automargin=True, row=row, col=1)
        if not exclude_outliers:
            for boundary in (start, end):
                fig.add_vline(x=boundary, line_dash='dot', line_color='#888', row=row, col=1)

    fig.add_bar(x=indices, y=frames['flag'][sl].tolist(), name='Flag (saturation)',
                marker_color='#8b5cf6', row=n_sig + 1, col=1)
    fig.update_yaxes(title_text='Flag', automargin=True, row=n_sig + 1, col=1)
    fig.update_xaxes(title_text='Frame index', row=n_sig + 1, col=1)
    fig.update_layout(height=660 if n_sig == 2 else 500, title=dict(text=summary, font_size=13),
                      margin=dict(t=45 if summary else 20, b=50, l=85, r=25),
                      showlegend=False, hovermode='x unified')

    n_sat = int((frames['flag'] != 0).sum())
    header = (f"**{pull_meta['modality']}** · {pull_meta['instrument']} ({pull_meta['vendor']}) · "
              f"Gates `{start}..{end}` / `{len(frames)}` frames · "
              f"Saturated (`flag≠0`): `{n_sat}` frames")

    table = raw_table(data, choice)
    if mode == 'PCA':
        table['headers'].append(f'{channel} PC1 (mV)')
        for row_data, score in zip(table['data'], series[0]):
            row_data.append(None if math.isnan(score) else round(float(score), 4))
    return header, fig, table


def raw_table(data, choice):
    if not data or choice not in data[1]:
        return None
    channels, pulls, meta_map = data
    frames = pulls[choice]
    mv_scale = float(meta_map[choice].get('mv_per_count') or MV_PER_COUNT)
    rows = [[i, int(frames['flag'][i]), *(f'({p[0]:.3f}, {p[1]:.3f})' for p in pairs)]
            for i, pairs in enumerate(frames['pairs'].astype(np.float64) * mv_scale)]
    return {'headers': ['Frame', 'Flag', *(f'{c} (mV)' for c in channels)], 'data': rows}


def build_app():
    with gr.Blocks(title='FER signal viewer', delete_cache=(600, 3600)) as app:
        gr.Markdown('# FER signal viewer\nInspect RFT absolute & differential channels with verified '
                    'mV calibration (`5000/32768 mV/count`), per-pull nominalization, sample gates '
                    '(dotted lines), and ADC saturation flags (`flag ≠ 0`).')
        state, selector, channel, panel, scan = browser(
            with_meta=True, default_root=ROOT_V2, channel_label='Channel (Abs / Diff)')
        with panel:
            with gr.Row():
                mode = gr.Radio(
                    ['RFT Nominalized', 'Cartesian (mV)', 'Polar', ('PCA (1D)', 'PCA')],
                    value='RFT Nominalized', label='Representation', scale=3,
                )
                mask_sat = gr.Checkbox(value=True, label='Exclude Outliers (out-of-gate & flag ≠ 0)', scale=1)
            info = gr.Markdown()
            plot = gr.Plot(label='Selected channel by frame')
            table = gr.Dataframe(label='Full pull · calibrated (X, Y) in mV per channel', interactive=False)
        inputs = [state, selector, channel, mode, mask_sat]
        scan.then(render, inputs, [info, plot, table])
        gr.on([selector.input, channel.input, mode.input, mask_sat.input], render, inputs, [info, plot, table])
    return app


if __name__ == '__main__':
    build_app().launch(server_name='127.0.0.1', share=False)
