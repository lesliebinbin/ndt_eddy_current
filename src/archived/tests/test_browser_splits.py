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
