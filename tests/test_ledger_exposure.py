import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
from project10.training.ledger_exposure import build_exposure, _bucket


def model(tmp_path, name, train=(), validation=(), parents=(), teachers=(), bindings=None):
    checkpoint = tmp_path / (name + '.pt')
    checkpoint.write_bytes(name.encode())
    sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    evidence = tmp_path / (name + '.json')
    evidence.write_text(json.dumps({'checkpoint_sha256': sha, 'complete': True,
                                    'membership': {'train': list(train), 'validation': list(validation)},
                                    'parents': list(parents), 'teachers': list(teachers),
                                    'lineage_sha256': bindings or {}}))
    return {'id': name, 'checkpoint': checkpoint.name, 'checkpoint_sha256': sha,
            'evidence': evidence.name, 'evidence_sha256': hashlib.sha256(evidence.read_bytes()).hexdigest()}


def identity(alias, split='test'):
    return {'canonical_patient': alias, 'dataset_alias': alias, 'split': split}


def test_clean_and_unknown(tmp_path):
    m = model(tmp_path, 'clean')
    rows, aggregate = build_exposure({'models': [m]}, tmp_path, [identity('p')])
    assert aggregate['status'] == 'COMPLETE' and rows[0]['membership'] == 'none'
    m.pop('evidence_sha256')
    rows, aggregate = build_exposure({'models': [m]}, tmp_path, [identity('p')])
    assert aggregate['status'] == 'BLOCKED' and rows[0]['membership'] == 'unknown'


def test_parent_teacher_leakage_and_binding(tmp_path):
    parent = model(tmp_path, 'teacher', train=['p'])
    child = model(tmp_path, 'student', teachers=['teacher'], bindings={'teacher': parent['checkpoint_sha256']})
    rows, agg = build_exposure({'models': [child, parent]}, tmp_path, [identity('p')])
    assert agg['status'] == 'BLOCKED'
    assert 'teacher:train' in next(r for r in rows if r['model'] == 'student')['membership']
    parent['checkpoint_sha256'] = 'bad'
    assert build_exposure({'models': [child, parent]}, tmp_path, [identity('p')])[1]['unknown']


def test_ambiguous_and_unresolved_identity(tmp_path):
    m = model(tmp_path, 'm', train=['alias'])
    ids = [{'canonical_patient': p, 'dataset_alias': 'alias', 'split': 'train'} for p in ('a', 'b')]
    assert build_exposure({'models': [m]}, tmp_path, ids)[1]['unknown']


def test_historical_collision_is_blocked(tmp_path):
    patient = next(str(i) for i in range(10000) if 1000 <= _bucket(str(i)) < 2000)
    m = model(tmp_path, 'stage2')
    m['historical_rule'] = 'stage2_seed42'
    rows, agg = build_exposure({'models': [m]}, tmp_path, [identity(patient)])
    assert rows[0]['historical_residual_test_stage2_train_collision']
    assert agg['status'] == 'BLOCKED' and agg['historical_bucket_collisions'] == 1


def test_changed_evidence_and_cycle_fail_closed(tmp_path):
    m = model(tmp_path, 'm')
    (tmp_path / m['evidence']).write_text('{}')
    assert build_exposure({'models': [m]}, tmp_path, [identity('p')])[1]['unknown']


def test_native_roster_positive_only(tmp_path):
    m = model(tmp_path, 'native')
    path = tmp_path / m['evidence']
    path.write_text(json.dumps({'checkpoint_sha256': m['checkpoint_sha256'],
                                'train_patients': ['p'], 'val_patients': []}))
    m['evidence_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    rows, agg = build_exposure({'models': [m]}, tmp_path, [identity('p')])
    assert rows[0]['membership'] == 'native:train'
    assert agg['unknown'] and agg['status'] == 'BLOCKED'


def test_alias_only_collision(tmp_path):
    alias = next(str(i) for i in range(10000) if 1000 <= _bucket(str(i)) < 2000)
    m = model(tmp_path, 'm')
    (tmp_path / 'splits.json').write_text(json.dumps({'splits': {'test': {'patient_ids': [alias]}}}))
    _, agg = build_exposure({'models': [m], 'historical_splits': 'splits.json'}, tmp_path, [identity('p')])
    assert agg['alias_rule_only_collisions'] == 1 and agg['status'] == 'BLOCKED'
