import torch

from dataset import FerDataModule, FerDataset


def test_seeded_manifest(tmp_path):
    from dataset.splits import manifest, group

    path = tmp_path / 'data.yml'
    dm = FerDataModule(data_yaml=path)
    from dataset import LanceFerDataset
    samples = LanceFerDataset('RFT trial').samples
    text = manifest(samples, 42)
    assert text == manifest(samples[::-1], 42)
    assert text.splitlines()[2:] != manifest(samples, 43).splitlines()[2:]
    path.write_text(text, encoding='utf-8')
    dm.setup('fit')
    loaders = [dm.train_dataloader(), dm.val_dataloader(), dm.test_dataloader()]
    assert [len(loader.dataset) for loader in loaders] == [202, 68, 68]
    seen = set()
    for loader in loaders:
        assert next(iter(loader))['x'].shape[1] == 8
        keys = {group(s) for s in loader.dataset}
        assert seen.isdisjoint(keys)
        seen.update(keys)


def test_absolute_loaders():
    source = FerDataset()
    reference = {(s['inspection'], s['record_id']): s for s in source}
    holdout = source[0]['inspection']
    dm = FerDataModule('RFT trial', val_scans=[holdout], num_workers=1)
    dm.setup('fit')
    assert len(dm.dataset) == len(reference) == 338
    assert all(s['scan'] != holdout for s in dm.train_dataloader().dataset)
    assert all(s['scan'] == holdout for s in dm.val_dataloader().dataset)
    dm.setup('predict')
    total = 0
    for batch in dm.predict_dataloader():
        assert batch['x'].shape[1] == 8
        assert torch.equal(batch['valid'].sum(1), batch['lengths'])
        for i, meta in enumerate(batch['metadata']):
            expected = reference.pop((meta['scan'], meta['record_id']))
            n = expected['length']
            assert torch.equal(batch['x'][i, :, :n], expected['x'][:8])
            assert torch.equal(batch['flags'][i, :n], expected['flags'])
            total += n
    assert not reference and total == 166853
