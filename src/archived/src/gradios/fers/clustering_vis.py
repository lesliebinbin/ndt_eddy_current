"""Run locally with mise run fers vis --clustering."""
from .browser import gr, browser, format_xy, normalized

import numpy as np
import plotly.graph_objects as go
from src.fers.clustering.metrics import silhouette_score

from src.fers.clustering import dbscan, k_means
from src.fers.clustering.features import features


def analyze(data, choice, channel, method, weight, eps, minimum, k):
    if not data or choice not in data[1] or channel not in data[0]:
        return None, '', None
    channels, pulls = data
    frames = pulls[choice]
    xy = frames['pairs'][:, channels.index(channel)]
    points = features(xy, weight)
    if method == 'DBSCAN':
        labels = dbscan.cluster(points, eps, minimum)
    else:
        if k > len(np.unique(points, axis=0)):
            return None, 'Reduce K: fewer distinct observations than clusters.', None
        labels = k_means.cluster(points, k)

    assigned = labels >= 0
    count = len(np.unique(labels[assigned]))
    noise = int((~assigned).sum())
    score = 'N/A'
    if 1 < count < assigned.sum():
        score = f'{silhouette_score(points[assigned], labels[assigned]):.3f}'
    summary = (f'**{count} clusters** · {noise}/{len(labels)} noise frames '
               f'({noise/len(labels):.1%}) · Silhouette (excluding noise): **{score}**')

    display = normalized(xy)
    details = np.column_stack((display, frames['flag']))
    fig = go.Figure()
    palette = ['#2563eb', '#059669', '#9333ea', '#e69f00', '#0891b2', '#be5098',
               '#475569', '#84a12b', '#6244ad', '#986739', '#00806a', '#548ad1']
    # Draw noise last so isolated points remain visible on long pulls.
    for label in sorted(np.unique(labels), key=lambda n: n == -1):
        idx = np.flatnonzero(labels == label)
        name = 'Noise (-1)' if label == -1 else f'Cluster {label}'
        fig.add_scatter(
            x=idx.tolist(), y=[0] * len(idx), mode='markers', name=name,
            customdata=details[idx].tolist(),
            marker=dict(size=9, color='#e11d28' if label == -1 else palette[label % len(palette)]),
            hovertemplate=('Frame %{x}<br>X: %{customdata[0]:.6f}<br>Y: %{customdata[1]:.6f}'
                           '<br>Flag: %{customdata[2]}<extra>%{fullData.name}</extra>'),
        )
    fig.update_layout(
        height=230, margin=dict(t=55, b=55, l=25, r=25), dragmode='zoom',
        legend=dict(orientation='h', y=1.1, yanchor='bottom'),
        xaxis=dict(title='Frame index', tickformat='d', minallowed=-1, zeroline=False),
        yaxis=dict(visible=False, fixedrange=True, range=[-1, 1]),
    )
    return fig, summary, [[i, format_xy(pair), int(frames['flag'][i]), int(labels[i])]
                          for i, pair in enumerate(display)]


def build_app():
    with gr.Blocks(title='FER clustering', delete_cache=(600, 3600)) as app:
        gr.Markdown('# FER clustering · mlpack\nEach fit uses one full pull and channel. Cluster IDs are local to that fit. '
                    'Noise means low density, not a confirmed defect.')
        state, pull, channel, panel, scan = browser()
        with panel:
            with gr.Row():
                method = gr.Radio(['DBSCAN', 'K-Means'], value='DBSCAN', label='Algorithm')
                weight = gr.Slider(0, 10, value=1, step=0.1, label='Frame weight · 0 uses X/Y only')
            with gr.Row():
                eps = gr.Slider(0.01, 5, value=0.3, step=0.01, label='DBSCAN · eps')
                minimum = gr.Slider(2, 50, value=5, step=1, label='DBSCAN · min samples')
                k = gr.Slider(2, 12, value=3, step=1, label='K-Means · K', visible=False)
            summary = gr.Markdown()
            plot = gr.Plot(label='Cluster assignment by frame')
            table = gr.Dataframe(headers=['Frame', 'Normalized (X, Y)', 'Flag', 'Cluster'], interactive=False)
        inputs = [state, pull, channel, method, weight, eps, minimum, k]
        outputs = [plot, summary, table]
        method.input(lambda m: [gr.update(visible=m == 'DBSCAN'), gr.update(visible=m == 'DBSCAN'),
                                gr.update(visible=m == 'K-Means')], method, [eps, minimum, k])
        scan.then(analyze, inputs, outputs)
        gr.on([pull.input, channel.input, method.input, weight.release, eps.release,
               minimum.release, k.release], analyze, inputs, outputs)
    return app


if __name__ == '__main__':
    build_app().launch(server_name='127.0.0.1', share=False)
