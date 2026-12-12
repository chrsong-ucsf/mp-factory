import json
from pathlib import Path

import pytest

from project10.kinetics import cohort_pilot_lineage as lineage


def test_pilot_subset_must_match_cohort_sources_and_producer(tmp_path, monkeypatch):
    pilot, source, cohort = (tmp_path / n for n in ('pilot', 'source', 'cohort'))
    for path in (pilot, source, cohort):
        path.mkdir()
    for folder in (source, cohort):
        (folder / 'candidates.jsonl').write_text('candidates')
        (folder / 'config.json').write_text('config')
    (pilot / 'attempts.json').write_text('attempts')
    generator = {'generator_sha256': 'g', 'kinetics_sha256': 'k', 'geometry_backend': 'ellipsoid',
                 'size': 'small', 'phases': ['ncct', 'arterial', 'venous']}
    config = dict(generator, input_audit=str(source), input_audit_sha256=lineage.sha(source / 'candidates.jsonl'),
                  input_config_sha256=lineage.sha(source / 'config.json'))
    (pilot / 'config.json').write_text(json.dumps(config))
    verifier = Path(lineage.__file__).parents[1] / 'evaluation' / 'verify_replacement_tumors.py'
    evidence = {'passed': True, 'mode': 'pilot', 'geometry_backend': 'ellipsoid',
                'lineage_version': 'totalsegmentator-native-binary-v1', 'synthetic_controls': {'all_passed': True},
                'results': [{'type': x, 'pair_id': 'a'} for x in lineage.TYPES], 'cohort': str(pilot),
                'cohort_config_sha256': lineage.sha(pilot / 'config.json'),
                'attempts_sha256': lineage.sha(pilot / 'attempts.json'),
                'input_audit_sha256': lineage.sha(source / 'candidates.jsonl'),
                'verification_script_sha256': lineage.sha(verifier)}
    ev = tmp_path / 'evidence.json'
    ev.write_text(json.dumps(evidence))
    candidate = {'pair_id': 'a', 'subject_id': 's', 'patient_id': 'p', 'source': 'ct',
                 'source_sha256': 'x', 'shape': [1, 1, 1], 'affine': [[1]]}
    new_candidate = dict(candidate)
    monkeypatch.setattr(lineage, 'read_candidates', lambda path: ({'manifest_sha256': 'm', 'splits_sha256': 's'},
                                                                 [candidate if path == source else new_candidate]))
    monkeypatch.setattr(lineage, '_producer', lambda candidate: {'weights': {'model': 'hash'}})
    assert lineage.validate_pilot_for_cohort(ev, cohort, generator)['matched_pilot_pairs'] == ['a']
    new_candidate['source_sha256'] = 'changed'
    with pytest.raises(ValueError, match='source identity'):
        lineage.validate_pilot_for_cohort(ev, cohort, generator)
