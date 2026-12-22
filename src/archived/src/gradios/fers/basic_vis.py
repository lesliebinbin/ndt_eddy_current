"""Local FER viewer: uv run python -m src.gradios.fers.basic_vis"""
import numpy as np
from plotly.subplots import make_subplots

from .browser import browser, format_xy, gr, normalized


def components(pairs, mode):
    xy = normalized(pairs).astype(np.float64)
    x, y = xy.T
    if mode == 'Polar':
        amplitude = np.hypot(x, y)
        phase = np.degrees(np.arctan2(y, x))
        phase[amplitude == 0] = np.nan
        return ('Amplitude [0, 1]', 'Phase (°)'), (amplitude / np.sqrt(2), phase), ''
    if mode == 'PCA':
        centered = xy - xy.mean(axis=0)
        energy, axes = np.linalg.eigh(centered.T @ centered)
        # Eigenvalues are ascending. Fix the arbitrary sign of the largest loading.
        w = axes[:, -1]
        w = w * np.sign(w[np.abs(w).argmax()])
        summary = 'No variation · explained variance and weights undefined'
        if energy.sum() > 0:
            summary = (f'Explained variance: {energy[-1] / energy.sum():.2%}  ·  '
                       f'X weight: {w[0]:.4f}  ·  Y weight: {w[1]:.4f}')
        return ('PC1 score',), (centered @ w,), summary
    return ('X [-1, 1]', 'Y [-1, 1]'), (x, y), ''


def render(data, choice, channel, mode='Cartesian'):
    if not data or choice not in data[1] or channel not in data[0]:
        return None, None
    channels, pulls = data
    pairs = pulls[choice]['pairs'][:, channels.index(channel)]
    labels, series, summary = components(pairs, mode)
    indices = list(range(len(pairs)))
    details = np.column_stack((normalized(pairs), pulls[choice]['flag'])).tolist()
    n = len(series)
    fig = make_subplots(rows=n, cols=1, shared_xaxes=True, vertical_spacing=0.08)
    for row, (label, values, color) in enumerate(zip(labels, series, ['#2563eb', '#e87918']), 1):
        fig.add_scatter(x=indices, y=values.tolist(), name=label, mode='lines',
                        line=dict(color=color, simplify=False), customdata=details,
                        hovertemplate=('Frame %{x} · %{y:.6g}<br>X: %{customdata[0]:.6f} · Y: %{customdata[1]:.6f}'
                                       '<br>Flag: %{customdata[2]}<extra>%{fullData.name}</extra>'),
                        row=row, col=1)
        fig.update_yaxes(title_text=label, automargin=True, row=row, col=1)
    # Plotly synchronizes hover across stacked traces sharing the same axis ID.
    if n == 2:
        fig.update_traces(xaxis='x2')
    fig.update_xaxes(title_text='Frame index', row=n, col=1)
    fig.update_layout(height=560 if n == 2 else 420, title=dict(text=summary, font_size=14),
                      margin=dict(t=60 if summary else 25, b=55, l=85, r=25),
                      showlegend=False, hovermode='x', hoversubplots='axis')
    table = raw_table(data, choice)
    if mode == 'PCA':
        table['headers'].append(f'{channel} PC1')
        for row, score in zip(table['data'], series[0]):
            row.append(float(score))
    return fig, table


def raw_table(data, choice):
    if not data or choice not in data[1]:
        return None
    channels, pulls = data
    frames = pulls[choice]
    rows = [[i, int(frames['flag'][i]), *map(format_xy, pairs)]
            for i, pairs in enumerate(normalized(frames['pairs']))]
    return {'headers': ['Frame', 'Flag', *channels], 'data': rows}


def build_app():
    with gr.Blocks(title='FER signal viewer', delete_cache=(600, 3600)) as app:
        gr.Markdown('# FER signal viewer')
        state, selector, channel, panel, scan = browser()
        with panel:
            mode = gr.Radio(['Cartesian', 'Polar', ('PCA (1D)', 'PCA')], value='Cartesian', label='Representation',
                            info='PCA projects the selected channel’s centered X/Y pairs onto PC1 using the full pull, including flagged frames.')
            plot = gr.Plot(label='Selected channel by frame')
            table = gr.Dataframe(label='Full pull · normalized (X, Y) per channel', interactive=False)
        inputs = [state, selector, channel, mode]
        scan.then(render, inputs, [plot, table])
        gr.on([selector.input, channel.input, mode.input], render, inputs, [plot, table])
    return app


if __name__ == '__main__':
    build_app().launch(server_name='127.0.0.1', share=False)
