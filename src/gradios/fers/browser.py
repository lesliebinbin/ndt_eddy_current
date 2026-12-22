"""Shared local LanceDB navigation for the FER viewers."""
import os
from pathlib import Path

os.environ['GRADIO_ANALYTICS_ENABLED'] = 'False'
os.environ['GRADIO_TEMP_DIR'] = str(Path('outputs/gradio').resolve())
# HTTPX rejects legacy socks:// URLs even for local-only Gradio apps.
for key in ('ALL_PROXY', 'all_proxy', 'HTTP_PROXY', 'http_proxy', 'HTTPS_PROXY', 'https_proxy'):
    if os.environ.get(key, '').startswith('socks://'):
        del os.environ[key]
os.environ['no_proxy'] = os.environ.get('no_proxy', os.getenv('NO_PROXY', '')) + ',localhost,127.0.0.1'

import gradio as gr
import lancedb
import numpy as np
from dataset.splits import read_manifest

from src.fers.database import ROOT, ROOT_V2, display_name, namespace_id, labeled_rows


from fers.scaling import MV_PER_COUNT, normalize_int16 as normalized


def format_xy(pair):
    return f'({pair[0]:.6f}, {pair[1]:.6f})'


def read_pulls(table, allowed, keys=None, meta=None):
    pulls = {}
    channels = []
    rows = table.search().where('recorded = true').limit(None).to_arrow()
    for row, name in labeled_rows(rows.to_pylist()):
        if name not in allowed:
            continue
        if channels and channels != row['channels']:
            raise ValueError('Mixed channel layouts')
        channels = row['channels']
        frames = np.empty(row['length'], dtype=[('flag', 'u1'), ('pairs', '<i2', (len(channels), 2))])
        frames['pairs'] = row['xy']
        frames['flag'] = row['flags']
        pulls[name] = frames
        if keys is not None:
            keys[name] = (row['source'], row['record_id'], row['start'], row['end'])
        if meta is not None:
            meta[name] = {
                'start': row['start'],
                'end': row['end'],
                'modality': row.get('modality', 'RFT'),
                'vendor': row.get('vendor', 'Russell NDE Systems'),
                'instrument': row.get('instrument', 'Ferroscope 308'),
                'mv_per_count': row.get('mv_per_count') or MV_PER_COUNT,
                'channel_modes': row.get('channel_modes') or [
                    'diff' if c.lower().startswith('diff') else 'abs' for c in channels
                ],
                'pull_nominal_xy': row.get('pull_nominal_xy') or None,
            }
    return channels, pulls


LEVELS = ['Project', 'Scan identifier']


def folders():
    return sorted(str(p.parent) for p in Path('outputs').rglob('__manifest') if p.is_dir())


def navigate(path, *selected, with_keys=False, with_meta=False, split='valid'):
    depth = len(selected)
    ns = [namespace_id(value) if value else None for value in selected]
    children, channels, pulls = [], [], {}
    keys = {} if with_keys else None
    meta = {} if with_meta else None
    message = 'Choose a database folder' if not path else 'Choose the next namespace'
    if split not in ('valid', 'test'):
        message = 'Choose Validation or Test.'
    elif path and all(ns):
        error = 'Cannot read this selection. Check the LanceDB folder and namespace.'
        try:
            root = Path(path).expanduser().resolve()
            if not (root / '__manifest').is_dir():
                raise ValueError('Missing manifest')
            db = lancedb.connect(root, manifest_enabled=True)
            if depth == len(LEVELS):
                error = 'Cannot read dataset splits. Check outputs/data.yml.'
                manifest = read_manifest('outputs/data.yml')
                allowed = {label for project, scan, label in manifest[split] if (project, scan) == selected}
                excluded = {label for part in ('train', 'valid', 'test') if part != split
                            for project, scan, label in manifest[part] if (project, scan) == selected}
                if allowed & excluded:
                    raise ValueError('Ambiguous split')
                error = 'Cannot read the selected scan.'
                channels, pulls = read_pulls(db.open_table('fer', namespace_path=ns), allowed, keys, meta)
                message = f'{split} · {len(pulls)} matching pulls'
            else:
                children = [display_name(key) for key in sorted(db.list_namespaces(ns))
                            if not depth or 'fer' in db.list_tables(namespace_path=[*ns, key])]
                if not children:
                    message = 'No scans found. Choose a project/scan/fer archive or reimport the folder.'
        except Exception:
            message = error
    updates = [gr.update(choices=children if i == depth else [], value=None,
                         visible=i == depth and bool(children)) for i in range(depth, len(LEVELS))]
    if with_keys:
        data = (channels, pulls, {k: (*selected, *v[:2]) for k, v in keys.items()},
                {k: v[2:] for k, v in keys.items()})
    elif with_meta:
        data = (channels, pulls, meta)
    else:
        data = (channels, pulls)
    return (*updates, data if pulls else None,
            gr.update(choices=list(pulls), value=next(iter(pulls), None)),
            gr.update(choices=channels, value=channels[0] if channels else None), message,
            gr.update(visible=bool(pulls)))


def browser(*, with_keys=False, with_meta=False, default_root=None,
            channel_label='X/Y channel · normalized [-1, 1]'):
    state = gr.State()
    choices = folders()
    preferred = str(default_root) if default_root is not None else str(ROOT)
    default = preferred if preferred in choices else (str(ROOT) if str(ROOT) in choices else None)
    initial = navigate(default, with_keys=with_keys, with_meta=with_meta)
    with gr.Row():
        path = gr.Dropdown(choices, label='LanceDB folder · select or enter a local path',
                           value=default, allow_custom_value=True, interactive=True, scale=4)
        refresh = gr.Button('Refresh folders')
    refresh.click(lambda: gr.update(choices=folders(), value=None), outputs=path)
    with gr.Row():
        levels = [gr.Dropdown(update['choices'], label=name, value=None, interactive=True,
                              visible=update['visible']) for name, update in zip(LEVELS, initial)]
    split = gr.Radio([('Validation', 'valid'), ('Test', 'test')], value='valid', label='Dataset split')
    status = gr.Markdown(initial[-2])
    panel = gr.Column(visible=False)
    with panel:
        with gr.Row():
            pull = gr.Dropdown([], label='Tube and pull', interactive=True)
            channel = gr.Dropdown([], label=channel_label, interactive=True)
    controls = [path, *levels]
    def browse(split, path, *selected):
        return navigate(path, *selected, with_keys=with_keys, with_meta=with_meta, split=split)

    for depth, component in enumerate(controls[:-1]):
        trigger = component.change if depth == 0 else component.input
        trigger(browse, [split, *controls[:depth + 1]],
                [*levels[depth:], state, pull, channel, status, panel])
    event = gr.on([levels[-1].input, split.input], browse, [split, *controls],
                  [state, pull, channel, status, panel])
    return state, pull, channel, panel, event
