from src.gradios.fers.browser import navigate, read_manifest


def test_held_out_browser():
    manifest = read_manifest('outputs/data.yml')
    db = 'outputs/database/absolute'
    scans = {(p, s) for part in ('train', 'valid', 'test') for p, s, _ in manifest[part]}
    for project, scan in scans:
        for part in ('valid', 'test'):
            options = {} if part == 'valid' else {'split': part}
            state, dropdown, *_ = navigate(db, project, scan, with_keys=True, **options)
            expected = {label for p, s, label in manifest[part] if (p, s) == (project, scan)}
            assert set(dropdown['choices']) == expected
            if expected:
                assert set(state[1]) == set(state[2]) == set(state[3]) == expected
            else:
                assert state is None
        assert navigate(db, project, scan, split='train')[0] is None


def test_basic_vis_v2():
    from src.gradios.fers.basic_vis import build_app, render

    manifest = read_manifest('outputs/data.yml')
    project, scan, label = manifest['valid'][0]
    state, *_ = navigate('outputs/database/rft_v2', project, scan, with_meta=True, split='valid')
    assert state is not None
    channels, pulls, meta = state
    assert len(channels) == 6
    assert label in pulls and label in meta
    assert meta[label]['modality'] == 'RFT'
    for ch in ('Abs1 80 Hz', 'Diff A1_A2 40 Hz'):
        for mode in ('RFT Nominalized', 'Cartesian (mV)', 'Polar', 'PCA'):
            header, fig, table = render(state, label, ch, mode=mode, exclude_outliers=True)
            assert 'RFT' in header and 'Ferroscope 308' in header
            assert fig is not None and len(fig.data) in (2, 3)
            assert table is not None and len(table['data']) == len(pulls[label])
    assert build_app() is not None


def test_vae_vis_exclude_outliers():
    from src.gradios.fers.vae_vis import build_app, checkpoints, preview

    manifest = read_manifest('outputs/data.yml')
    project, scan, label = manifest['valid'][0]
    state, *_ = navigate('outputs/database/rft_v2', project, scan, with_meta=True, split='valid')
    ckpt = checkpoints()[0]
    summary_clean, fig_clean = preview(state, label, 'Abs1 80 Hz', 'X', ckpt, exclude_outliers=True)
    summary_all, fig_all = preview(state, label, 'Abs1 80 Hz', 'X', ckpt, exclude_outliers=False)
    assert 'in-gate clean frames' in summary_clean and fig_clean is not None
    assert 'all ' in summary_all and fig_all is not None
    assert build_app() is not None
