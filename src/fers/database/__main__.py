import argparse
from pathlib import Path

import lancedb

from . import ROOT, ROOT_V2, ingest, tables


def main():
    parser = argparse.ArgumentParser(description='Import one inspection folder into local LanceDB')
    actions = parser.add_mutually_exclusive_group(required=True)
    for action in ('build', 'verify', 'tree', 'stats'):
        actions.add_argument('--' + action, action='store_true')
    parser.add_argument('--input', '--src', type=Path, default=Path('data/raw'))
    parser.add_argument('--output', type=Path, default=ROOT)
    parser.add_argument('--project')
    parser.add_argument('--schema', choices=('absolute', 'v2'), default='absolute',
                        help='Archive schema: absolute (legacy 4-ch) or v2 (full 6-ch + provenance/calibration)')
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(Path('outputs').resolve()):
        parser.error('Choose a database directory under outputs/')
    if args.build and not args.input.is_dir():
        parser.error('Source must be a directory')
    if not args.build and not args.output.is_dir():
        parser.error('Build the database first')
    if (args.build or args.verify) and not args.project:
        parser.error('Supply --project for build or verification')
    db = lancedb.connect(args.output, manifest_enabled=True)
    if args.build or args.verify:
        count = ingest(db, args.input, args.project, args.build, schema=args.schema)
        print(f'Verified {count} FER tables against input ({args.schema} schema)')
        return
    sections = pulls = frames = missing = 0
    identities = {}
    modalities = set()
    channel_counts = set()
    for ns, table in tables(db):
        sections += 1
        if args.tree:
            project = identities.setdefault(ns[0], len(identities) + 1)
            print(f'project_{project:02}/scan_{sections:02}/fer')
        cols = ['recorded', 'length', 'channels']
        has_modality = 'modality' in table.schema.names
        if has_modality:
            cols.append('modality')
        for row in table.search().select(cols).limit(None).to_arrow().to_pylist():
            pulls += row['recorded']
            frames += row['length']
            missing += not row['recorded']
            channel_counts.add(len(row['channels']))
            if has_modality:
                modalities.add(row['modality'])
    extra = f', channels={sorted(channel_counts)}' + (f', modalities={sorted(modalities)}' if modalities else '')
    print(f'{sections} tables, {pulls} pulls, {frames} frames, {missing} unrecorded entries{extra}')


if __name__ == '__main__':
    main()
