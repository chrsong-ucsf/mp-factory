"""Compare historical worker counts with master rows and observed mask counts."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path('results/project10/synthetic_tumors')
OUT = Path('results/project10/diagnostics/tumor_audit_20261211')


def main():
    workers = defaultdict(list)
    hashes = {}
    for path in sorted(ROOT.glob('tumor_manifest_worker_*.csv')):
        hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        with path.open(newline='') as stream:
            for row in csv.DictReader(stream):
                workers[row['Mask_File']].append((str(path), int(row['Tumor_Voxels'])))
    results, counts = [], Counter()
    with (OUT / 'rows.jsonl').open() as stream:
        for line in stream:
            row = json.loads(line)
            entries = workers[row['mask']]
            matching_mask = [p for p, n in entries if n == row.get('voxels')]
            matching_master = [p for p, n in entries if n == row.get('recorded_voxels')]
            key = ('mask_match' if matching_mask else 'no_mask_match') + '_' + ('master_match' if matching_master else 'no_master_match')
            counts[key] += 1
            results.append({'row_index': row['row_index'], 'mask': row['mask'],
                            'worker_counts': entries, 'matching_mask': matching_mask,
                            'matching_master': matching_master})
    with (OUT / 'worker_comparison.json').open('x') as stream:
        json.dump({'worker_sha256': hashes, 'counts': counts, 'rows': results}, stream, indent=2)
        stream.write('\n')
    print(json.dumps(dict(counts), sort_keys=True))


if __name__ == '__main__':
    main()
