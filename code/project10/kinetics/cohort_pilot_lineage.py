"""Compare a reviewed pilot with a separately produced full-cohort source audit.

This module is a prerequisite check, not a replacement for the independent
lesion verifier. It does not start generation or change existing artifacts.
"""
import json
from pathlib import Path

from project10.kinetics.produce_host_masks import validate_producer
from project10.kinetics.replacement_tumors import read_candidates, sha

TYPES = {'hcc', 'pdac', 'hemangioma', 'metastasis'}


def _producer(candidate):
    path = Path(candidate['host_producer'])
    if sha(path) != candidate['host_producer_sha256']:
        raise ValueError('Changed producer record')
    producer = json.loads(path.read_text())
    validate_producer(producer)
    if (producer['source'] != candidate['source'] or
            producer['source_sha256'] != candidate['source_sha256']):
        raise ValueError('Producer source does not match candidate')
    return producer


def validate_pilot_for_cohort(evidence_path, cohort_audit, generator_config):
    evidence_path, cohort_audit = Path(evidence_path), Path(cohort_audit)
    evidence = json.loads(evidence_path.read_text())
    pilot = Path(evidence.get('cohort', ''))
    if (not evidence.get('passed') or evidence.get('mode') != 'pilot' or
            evidence.get('geometry_backend') != 'ellipsoid' or
            evidence.get('lineage_version') != 'totalsegmentator-native-binary-v1' or
            not evidence.get('synthetic_controls', {}).get('all_passed') or
            {r['type'] for r in evidence.get('results', [])} != TYPES):
        raise ValueError('Pilot audit did not pass all required checks')
    if (evidence.get('cohort_config_sha256') != sha(pilot / 'config.json') or
            evidence.get('attempts_sha256') != sha(pilot / 'attempts.json')):
        raise ValueError('Pilot artifacts changed')
    verifier = Path(__file__).parents[1] / 'evaluation' / 'verify_replacement_tumors.py'
    if evidence.get('verification_script_sha256') != sha(verifier):
        raise ValueError('Pilot verifier implementation changed')
    pilot_config = json.loads((pilot / 'config.json').read_text())
    if any(pilot_config.get(k) != generator_config.get(k) for k in
           ('generator_sha256', 'kinetics_sha256', 'geometry_backend', 'size', 'phases')):
        raise ValueError('Pilot and cohort generator settings differ')
    pilot_audit = Path(pilot_config['input_audit'])
    if (sha(pilot_audit / 'candidates.jsonl') != pilot_config['input_audit_sha256'] or
            sha(pilot_audit / 'config.json') != pilot_config['input_config_sha256'] or
            evidence.get('input_audit_sha256') != pilot_config['input_audit_sha256']):
        raise ValueError('Pilot source audit changed')
    pilot_audit_config, pilot_candidates = read_candidates(pilot_audit)
    cohort_audit_config, cohort_candidates = read_candidates(cohort_audit)
    if any(pilot_audit_config[k] != cohort_audit_config[k] for k in ('manifest_sha256', 'splits_sha256')):
        raise ValueError('Pilot and cohort use different training inputs')
    cohort_by_pair = {r['pair_id']: r for r in cohort_candidates}
    selected = {r['pair_id'] for r in evidence['results']}
    pilot_by_pair = {r['pair_id']: r for r in pilot_candidates}
    if not selected or not selected <= pilot_by_pair.keys() or not selected <= cohort_by_pair.keys():
        raise ValueError('Pilot selected cases missing from cohort')
    for pair in selected:
        left, right = pilot_by_pair[pair], cohort_by_pair[pair]
        if any(left.get(k) != right.get(k) for k in ('subject_id', 'patient_id', 'source', 'source_sha256', 'shape', 'affine')):
            raise ValueError('Pilot source identity or crop differs')
        lp, rp = _producer(left), _producer(right)
        if any(lp.get(k) != rp.get(k) for k in ('format', 'task', 'fast', 'producer_script_sha256', 'versions', 'software_files', 'weights', 'overlay_files')):
            raise ValueError('Pilot host producer lineage differs')
    return {'pilot_evidence_sha256': sha(evidence_path),
            'pilot_audit_sha256': sha(pilot_audit / 'candidates.jsonl'),
            'cohort_audit_sha256': sha(cohort_audit / 'candidates.jsonl'),
            'matched_pilot_pairs': sorted(selected)}
