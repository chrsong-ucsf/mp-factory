import csv
import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location('ledger_identity', Path(__file__).parents[1] / 'code/project10/training/ledger_identity.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def write(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    return str(path)


def fixture(tmp_path):
    d = dict(patient_id='alias', subject_p0='s', subject_target='t', phase_source='P0_ncct', phase_target='P3_venous', ct_path_p0='src', ct_path_target='dst')
    m = dict(pair_id='s--t', patient_id='alias', subject_p0='s', subject_target='t', phase_target='P3_venous', status='success')
    c = {'discovery': write(tmp_path/'d.csv', [d]), 'workers': [write(tmp_path/'w.csv', [m])], 'merged': write(tmp_path/'m.csv', [m]),
         'canonical_mapping': write(tmp_path/'c.csv', [dict(alias='alias', canonical_patient='p')]),
         'image_hashes': write(tmp_path/'h.csv', [dict(path='src', sha256='a', content_sha256='ca', parent_sha256=''), dict(path='dst', sha256='b', content_sha256='cb', parent_sha256='')]),
         'session_evidence': write(tmp_path/'se.csv', [dict(pair_id='s--t', session_id='session', source_acquisition='a1', target_acquisition='a2', proof='accession')]),
         'registration_evidence': write(tmp_path/'q.csv', [dict(pair_id='s--t', version='v', transform_valid='true', support_valid='true', spatial_qa='pass', review_decision='accepted')])}
    p = tmp_path/'split.json'; p.write_text(json.dumps({'splits': {'train': {'patient_ids': ['p']}}})); c['splits'] = str(p)
    return c, d, m


def test_clean_control_and_missing_worker(tmp_path):
    c, _, _ = fixture(tmp_path)
    rows, reg, report = module.build_identity(c, tmp_path)
    assert rows[0]['inclusion'] == 'eligible'
    assert report['comparisons']['workers_to_merged']['exact_multiset_match']
    c['workers'] = []
    rows, _, report = module.build_identity(c, tmp_path)
    assert rows[0]['inclusion'] == 'quarantine'
    assert report['comparisons']['discovery_to_workers']['missing_occurrences'] == 1


def test_alias_collision_and_missing_session(tmp_path):
    c, _, _ = fixture(tmp_path)
    c['canonical_mapping'] = write(tmp_path/'c2.csv', [dict(alias='alias', canonical_patient='p'), dict(alias='alias', canonical_patient='other')])
    c.pop('session_evidence')
    rows, _, _ = module.build_identity(c, tmp_path)
    assert 'unresolved_or_ambiguous_alias' in rows[0]['reason']
    assert 'unverified_session_or_acquisition' in rows[0]['reason']


def test_duplicate_multiset_and_conflicting_phase(tmp_path):
    c, d, m = fixture(tmp_path)
    c['discovery'] = write(tmp_path/'d2.csv', [d, d])
    m['phase_target'] = 'P1_arterial_early'
    c['merged'] = write(tmp_path/'m2.csv', [m])
    rows, reg, report = module.build_identity(c, tmp_path)
    assert all('registration_identity_conflict' in r['reason'] for r in rows)
    assert report['comparisons']['discovery_to_merged']['missing_occurrences'] == 1
    assert sum(r['disposition'] == 'duplicate' for r in reg) == 2


def test_derivative_cross_split_conflict(tmp_path):
    c, d, m = fixture(tmp_path)
    d2 = dict(d, patient_id='alias2', subject_p0='s2', subject_target='t2', ct_path_p0='src2', ct_path_target='dst2')
    m2 = dict(m, patient_id='alias2', subject_p0='s2', subject_target='t2', pair_id='s2--t2')
    c['discovery'] = write(tmp_path/'d2.csv', [d, d2]); c['workers'] = [write(tmp_path/'w2.csv', [m, m2])]; c['merged'] = write(tmp_path/'m2.csv', [m, m2])
    c['canonical_mapping'] = write(tmp_path/'c2.csv', [dict(alias='alias', canonical_patient='p'), dict(alias='alias2', canonical_patient='p2')])
    c['image_hashes'] = write(tmp_path/'h2.csv', [dict(path='src', sha256='a', content_sha256='', parent_sha256=''), dict(path='dst', sha256='b', content_sha256='', parent_sha256=''), dict(path='src2', sha256='c', content_sha256='', parent_sha256='a'), dict(path='dst2', sha256='d', content_sha256='', parent_sha256='')])
    Path(c['splits']).write_text(json.dumps({'splits': {'train': {'patient_ids': ['p']}, 'test': {'patient_ids': ['p2']}}}))
    rows, _, _ = module.build_identity(c, tmp_path)
    assert all('image_ownership_or_split_conflict' in r['reason'] for r in rows)


def test_retry_conflict_and_contradictory_session(tmp_path):
    cfg, discovery, registration = fixture(tmp_path)
    discovery.update(accession_p0='exam-one', accession_target='exam-two')
    cfg['discovery'] = write(tmp_path/'discovery.csv', [discovery])
    cfg['workers'] = [write(tmp_path/'workers.csv',
                            [registration, dict(registration, status='FAILED')])]
    rows, audit, report = module.build_identity(cfg, tmp_path)
    assert rows[0]['inclusion'] == 'quarantine'
    assert 'contradictory_session_accessions' in rows[0]['reason']
    assert sum(r['disposition'] == 'conflicting_worker_records' for r in audit) == 2
    assert report['comparisons']['discovery_to_workers']['extra_occurrences'] == 1


def test_ledger_completion_and_deterministic_regeneration(tmp_path, monkeypatch):
    import pytest
    from code.project10.training import run_provenance_ledger as run

    cfg, _, _ = fixture(tmp_path)
    cfg.update(schema_version=1, source_root=str(tmp_path),
               smoke=cfg['merged'], legacy=cfg['merged'], archive=cfg['discovery'])
    config_path = tmp_path/'config.json'
    config_path.write_text(json.dumps(cfg))
    monkeypatch.setattr(run, 'require_revision', lambda _: None)
    out1, out2 = tmp_path/'first', tmp_path/'second'
    run.execute(config_path, out1, 'revision')
    run.execute(config_path, out2, 'revision')
    assert run.verify_completion(out1) == run.verify_completion(out2)
    assert json.loads((out1/'decisions.json').read_text())['row_counts']['identity'] == 1
    (out1/'identity.csv').write_text('invalid')
    with pytest.raises(ValueError, match='digest'):
        run.verify_completion(out1)
    (out2/'COMPLETED.json').unlink()
    with pytest.raises(FileNotFoundError):
        run.verify_completion(out2)
