"""Deterministic per-tube split manifests for a LanceDB project."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import yaml

from fers.database import ROOT

PARTS = ('train', 'valid', 'test')


def identity(sample):
    return sample['project'], sample['scan'], sample['pull_label']


def group(sample):
    return sample['project'], sample['scan'], sample['tube']


def manifest(samples, seed=42):
    groups = defaultdict(list)
    for sample in samples:
        groups[group(sample)].append(identity(sample))
    if len(groups) < 3:
        raise ValueError('At least three distinct tube groups are required')

    def priority(key):
        # Place repeat groups first, then fill remaining slots with singletons.
        digest = hashlib.sha256(json.dumps([seed, *key]).encode()).digest()
        return -len(groups[key]), digest

    held = max(1, round(len(samples) / 5))
    targets = (len(samples) - 2 * held, held, held)
    buckets = [[], [], []]
    for key in sorted(groups, key=priority):
        i = min(range(3), key=lambda j: len(buckets[j]) / targets[j])
        buckets[i].extend(groups[key])
    lines = [f'seed: {seed}', 'ratio: [3, 1, 1]']
    for part, bucket in zip(PARTS, buckets):
        lines.append(f'{part}:')
        lines.extend('  - ' + json.dumps(key, ensure_ascii=False) for key in sorted(bucket))
    return '\n'.join(lines) + '\n'


def read_manifest(path):
    config = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    if not isinstance(config, dict):
        raise ValueError('Expected a YAML mapping with train, valid and test')
    for part in PARTS:
        rows = config.get(part)
        if not isinstance(rows, list) or not rows:
            raise ValueError(f'Expected a nonempty {part} list')
        for row in rows:
            if not isinstance(row, list) or len(row) != 3 or not all(isinstance(v, str) for v in row):
                raise ValueError(f'Expected [project, scan, pull] in {part}')
    return config


def split_indices(samples, config):
    remaining = {identity(s): i for i, s in enumerate(samples)}
    owners = {}
    splits = []
    for part in PARTS:
        indices = []
        for row in config[part]:
            index = remaining.pop(tuple(row), None)
            if index is None:
                raise ValueError(f'Duplicate or unknown pull in {part}')
            if owners.setdefault(group(samples[index]), part) != part:
                raise ValueError('Repeat pulls must stay in the same split')
            indices.append(index)
        splits.append(indices)
    if remaining:
        raise ValueError('Split file omits recorded pulls')
    return splits


def main():
    from .lance_fer import LanceFerDataset
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', required=True)
    parser.add_argument('--db', type=Path, default=ROOT)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=Path, default=Path('outputs/data.yml'))
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(Path('outputs').resolve()) or args.output.suffix not in ('.yml', '.yaml'):
        parser.error('Choose a YAML file under outputs/')
    dataset = LanceFerDataset(args.project, args.db)
    text = manifest(dataset.samples, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(text.encode('utf-8'))
    splits = split_indices(dataset.samples, read_manifest(args.output))
    print('Seed:', args.seed, dict(zip(PARTS, map(len, splits))))


if __name__ == '__main__':
    main()
