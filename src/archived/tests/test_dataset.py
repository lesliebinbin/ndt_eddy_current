import torch
from torch.utils.data import DataLoader

from dataset import FerDataset, collate_pulls


def test_snapshot_batches():
    dataset = FerDataset()
    assert len(dataset) == 338
    frames = flagged = offset = 0
    keys = set()
    for batch in DataLoader(dataset, batch_size=16, collate_fn=collate_pulls):
        x, valid = batch['x'], batch['valid']
        assert x.dtype == torch.float32 and x.device.type == 'cpu'
        assert batch['flags'].dtype == torch.uint8
        assert torch.equal(valid.sum(1), batch['lengths'])
        assert not x.transpose(1, 2)[~valid].any()
        assert not batch['flags'][~valid].any()
        for i, meta in enumerate(batch['metadata']):
            sample = dataset[offset]
            offset += 1
            keys.add((meta['inspection'], meta['tube'], meta['pull']))
            length = sample['length']
            assert 0 <= meta['start'] <= meta['end'] < length
            assert torch.equal(x[i, :, :length], sample['x'])
            assert torch.equal(batch['flags'][i, :length], sample['flags'])
        frames += valid.sum().item()
        flagged += batch['flags'][valid].count_nonzero().item()
    assert (len(keys), frames, flagged) == (338, 166853, 5314)
