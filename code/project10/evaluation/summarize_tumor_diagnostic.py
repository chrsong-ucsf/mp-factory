"""Merge complete independent lesion diagnostic shards and count overlapping failures."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory', type=Path, required=True)
    p.add_argument('--manifest', type=Path, default=Path('results/project10/synthetic_tumors/tumor_manifest_master.csv'))
    p.add_argument('--shards', type=int, default=8)
    a = p.parse_args()
    with a.manifest.open(newline='') as stream:
        manifest = list(csv.DictReader(stream))
    digest = hashlib.sha256(a.manifest.read_bytes()).hexdigest()
    rows = []
    for index in range(a.shards):
        with (a.directory / f'rows_{index:02d}.jsonl').open() as stream:
            rows.extend(json.loads(line) for line in stream)
    if len(rows) != len(manifest) or {r['row_index'] for r in rows} != set(range(len(manifest))):
        raise ValueError('Incomplete or duplicate diagnostic rows')
    for row in rows:
        if row['manifest_sha256'] != digest or row['mask'] != manifest[row['row_index']]['Mask_File']:
            raise ValueError('Manifest changed or row identity mismatch')
    failures, combinations, by_type, checked = Counter(), Counter(), defaultdict(Counter), Counter()
    for row in rows:
        failed = sorted([key for key, value in row['checks'].items() if value is False] +
                        ['error:' + key for key in row['errors']])
        failures.update(failed)
        combinations.update([', '.join(failed) if failed else 'no recorded failure'])
        checked.update(row['checks'].keys())
        by_type[row['type']].update(failed or ['no recorded failure'])
    summary = {'rows': len(rows), 'manifest_sha256': digest, 'checks_performed': dict(checked),
               'failures': dict(failures), 'failure_combinations': dict(combinations),
               'failures_by_type': {k: dict(v) for k, v in by_type.items()},
               'note': 'Counts may overlap; missing checks are not passes. This diagnostic is not a release audit.'}
    with (a.directory / 'summary.json').open('x') as stream:
        json.dump(summary, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    with (a.directory / 'rows.jsonl').open('x') as stream:
        for row in sorted(rows, key=lambda r: r['row_index']):
            stream.write(json.dumps(row, allow_nan=False) + '\n')
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
