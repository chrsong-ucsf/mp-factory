#!/usr/bin/env python3
"""Summarize registration CSV transitions without emitting case identifiers."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


def read(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def key(row):
    return row['subject_p0'], row['subject_target']


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    base = args.root / 'results/project10/manifests'
    discovery_path = base / 'multiphase_pairs_verified_same_session.csv'
    worker_paths = [base / f'registration_log_{i}.csv' for i in range(8)]
    merged_path = base / 'registration_log.csv'
    smoke_path = args.root / 'results/closeout/smoke_20261211c/registration_log_audited.csv'
    paths = [discovery_path, *worker_paths, merged_path, smoke_path]
    discovery, *rest = [read(p) for p in paths]
    workers, merged, smoke = rest[:8], rest[8], rest[9]
    worker_rows = [r for rows in workers for r in rows]
    worker_keys = {key(r) for r in worker_rows}
    merged_keys = {key(r) for r in merged}
    smoke_keys = {key(r) for r in smoke}
    missing = [r for r in discovery if key(r) not in worker_keys]
    omitted = [r for r in worker_rows if key(r) not in merged_keys]
    excluded = [r for r in merged if key(r) not in smoke_keys]
    def breakdown(rows, column):
        return dict(sorted(Counter(r.get(column, '') or 'unknown' for r in rows).items()))
    result = {
        'input_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        'discovery_missing_worker': {'rows': len(missing), 'phase': breakdown(missing, 'phase_target'),
            'session_status': breakdown(missing, 'temporal_match_status'),
            'expected_shard': dict(sorted(Counter(str(i % 8) for i, r in enumerate(discovery) if key(r) not in worker_keys).items()))},
        'workers_missing_merged': {'rows': len(omitted), 'phase': breakdown(omitted, 'phase_target'),
            'status': breakdown(omitted, 'status'),
            'worker_shard': {str(i): sum(key(r) not in merged_keys for r in rows) for i, rows in enumerate(workers)}},
        'merged_missing_smoke': {'rows': len(excluded), 'phase': breakdown(excluded, 'phase_target'),
            'status': breakdown(excluded, 'status')},
        'limitations': 'CSV membership and recorded statuses only; no cause, session identity, geometry, or clinical acceptance established.'}
    args.out.mkdir(mode=0o700, parents=False, exist_ok=False)
    (args.out / 'aggregate.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
