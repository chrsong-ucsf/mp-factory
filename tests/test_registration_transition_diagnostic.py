"""Synthetic checks for the registration transition inventory."""
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / 'code/project10/training/diagnose_registration_transitions.py'
FIELDS = ['subject_p0', 'subject_target', 'phase_target', 'temporal_match_status', 'status']


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def test_membership_and_hashes(tmp_path):
    base = tmp_path / 'results/project10/manifests'
    smoke = tmp_path / 'results/closeout/smoke_20261211c/registration_log_audited.csv'
    def row(name, status='PROVISIONAL_PASS_QA_SCREEN'):
        return dict(subject_p0=name, subject_target=name + 't', phase_target='P3_venous',
                    temporal_match_status='verified_same_session', status=status)
    discovery = base / 'multiphase_pairs_verified_same_session.csv'
    write_csv(discovery, [row('missing'), row('kept'), row('omitted'), row('excluded')])
    for i in range(8):
        write_csv(base / f'registration_log_{i}.csv', [row('kept'), row('omitted'), row('excluded')] if i == 0 else [])
    write_csv(base / 'registration_log.csv', [row('kept'), row('excluded')])
    write_csv(smoke, [row('kept')])
    out = tmp_path / 'out'
    subprocess.run([sys.executable, str(SCRIPT), '--root', str(tmp_path), '--out', str(out)], check=True, capture_output=True)
    result = json.loads((out / 'aggregate.json').read_text())
    assert result['discovery_missing_worker']['rows'] == 1
    assert result['workers_missing_merged']['rows'] == 1
    assert result['merged_missing_smoke']['rows'] == 1
    assert result['input_sha256'][discovery.name] == hashlib.sha256(discovery.read_bytes()).hexdigest()
    assert subprocess.run([sys.executable, str(SCRIPT), '--root', str(tmp_path), '--out', str(out)], capture_output=True).returncode != 0
