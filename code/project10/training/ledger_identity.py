"""Reconcile registration populations and conservatively assign trusted identities.

All input files are read-only. This module does not infer patients from scan IDs.
Image hash evidence must be generated from the actual images by the caller; an
optional content hash and parent hash allow renamed and derivative overlap checks.
"""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


def _read(path, root):
    if not path:
        return []
    p = Path(path)
    if not p.is_absolute():
        p = root / p
    with p.open(newline='') as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError('Missing or duplicate CSV header')
        rows = list(reader)
    if any(None in r or None in r.values() for r in rows):
        raise ValueError('Malformed CSV record')
    return [{k: v.strip() for k, v in r.items()} for r in rows]


def _pair(r):
    return r.get('pair_id') or (r.get('subject_p0', '') + '--' + r.get('subject_target', ''))


def _key(r):
    return (r.get('subject_p0', ''), r.get('subject_target', ''))


def _image_hashes(path):
    import nibabel as nib
    import numpy as np

    with path.open('rb') as stream:
        raw = hashlib.file_digest(stream, 'sha256').hexdigest()
    try:
        img = nib.load(path)
        content = hashlib.sha256(str(img.shape).encode())
        for index in range(img.shape[-1]):
            content.update(np.ascontiguousarray(img.dataobj[..., index], dtype='<f4').tobytes())
    except (OSError, ValueError, nib.filebasedimages.ImageFileError):
        return raw, ''
    return raw, content.hexdigest()


def _splits(path, root):
    if not path:
        return {}
    p = Path(path)
    data = json.loads((p if p.is_absolute() else root / p).read_text())
    result = defaultdict(set)
    for name, group in data.get('splits', data).items():
        if name not in ('train', 'validation', 'test'):
            continue
        patients = group.get('patient_ids', []) if isinstance(group, dict) else group
        for patient in patients:
            result[patient].add(name)
    return result


def build_identity(config, root):
    """Return identity rows, per-record registration rows, aggregate reconciliation.

    Paths in config: discovery, workers (list), merged, smoke, legacy, archive,
    splits; optional canonical_mapping CSV (alias,canonical_patient), image_hashes
    CSV (path,sha256,content_sha256,parent_sha256), session_evidence CSV (pair_id,
    session_id,source_acquisition,target_acquisition,proof), and registration_evidence
    CSV (pair_id,version,transform_valid,support_valid,spatial_qa,review_decision).
    CSV evidence is an assertion, not independent verification of image bytes.
    """
    root = Path(root)
    populations = {name: _read(config.get(name), root) for name in
                   ('discovery', 'merged', 'smoke', 'legacy', 'archive')}
    workers = [_read(p, root) for p in config.get('workers', [])]
    populations['workers'] = [r for group in workers for r in group]
    mappings = defaultdict(set)
    for r in _read(config.get('canonical_mapping'), root):
        if r.get('alias') and r.get('canonical_patient'):
            mappings[r['alias']].add(r['canonical_patient'])
    splits = _splits(config.get('splits'), root)
    hashes = defaultdict(list)
    for r in _read(config.get('image_hashes'), root):
        if r.get('path'):
            hashes[r['path']].append(r)
    sessions = defaultdict(list)
    for r in _read(config.get('session_evidence'), root):
        sessions[r.get('pair_id', '')].append(r)
    qa = defaultdict(list)
    for r in _read(config.get('registration_evidence'), root):
        qa[r.get('pair_id', '')].append(r)
    counts = {name: Counter(_key(r) for r in rows) for name, rows in populations.items()}
    comparisons = {}
    for left_name, right_name in (('discovery', 'workers'), ('discovery', 'merged'), ('workers', 'merged'),
                                  ('merged', 'smoke'), ('merged', 'legacy'),
                                  ('discovery', 'smoke'), ('archive', 'discovery')):
        left, right = counts[left_name], counts[right_name]
        comparisons[f'{left_name}_to_{right_name}'] = {
            'common_occurrences': sum((left & right).values()),
            'missing_occurrences': sum((left - right).values()),
            'extra_occurrences': sum((right - left).values()), 'exact_multiset_match': left == right}
    by_stage = {}
    for stage, records in populations.items():
        groups = defaultdict(list)
        for r in records:
            groups[_key(r)].append(r)
        by_stage[stage] = groups
    reg = []
    for population, rows in populations.items():
        for index, r in enumerate(rows, 1):
            key = _key(r)
            disposition = 'recorded'
            if population != 'archive':
                if not all(key):
                    disposition = 'invalid_key'
                elif counts[population][key] > 1:
                    disposition = 'duplicate'
                elif population == 'discovery' and not counts['merged'][key]:
                    disposition = 'missing_from_merged'
                elif population != 'discovery' and not counts['discovery'][key]:
                    disposition = 'not_in_discovery'
                if population == 'workers' and counts['workers'][key] > 1:
                    fields = ('patient_id', 'phase_target', 'status', 'out_reg_path', 'out_rigid_path', 'out_affine_path')
                    signatures = {tuple(v.get(f, '') for f in fields) for v in by_stage['workers'][key]}
                    disposition = 'conflicting_worker_records' if len(signatures) > 1 else 'duplicate_worker_record'
                elif r.get('status', '').upper() == 'FAILED':
                    disposition = 'failed'
                elif r.get('audit_status', '') == 'excluded':
                    disposition = 'excluded'
            reg.append({'population': population, 'record_number': index, 'pair_id': _pair(r),
                        'subject_p0': key[0], 'subject_target': key[1],
                        'status': r.get('status', ''), 'disposition': disposition,
                        'phase_target': r.get('phase_target', ''), 'dataset_alias': r.get('patient_id', ''),
                        'worker_record_present': bool(counts['workers'][key]),
                        'merged_record_present': bool(counts['merged'][key]),
                        'smoke_record_present': bool(counts['smoke'][key]),
                        'legacy_record_present': bool(counts['legacy'][key]),
                        'recorded_reason': r.get('exclusion_reason') or r.get('error', ''),
                        'out_reg_path': r.get('out_reg_path', ''),
                        'out_rigid_path': r.get('out_rigid_path', ''),
                        'out_affine_path': r.get('out_affine_path', '')})
    merged = defaultdict(list)
    for r in populations['merged']:
        merged[_key(r)].append(r)
    identities, cached_images = [], {}
    roots = [root / p for p in config.get('source_roots', [])]

    def check_image(path, scan):
        candidates = [root / path] if path else []
        if scan and Path(scan).name == scan:
            candidates.extend(base / scan / 'ct.nii.gz' for base in roots)
        for candidate in candidates:
            if candidate.is_file():
                candidate = candidate.resolve()
                if candidate not in cached_images:
                    cached_images[candidate] = _image_hashes(candidate)
                return str(candidate), *cached_images[candidate]
        return path, '', ''
    for r in populations['discovery']:
        pair = _pair(r); key = _key(r); alias = r.get('patient_id', '')
        candidates = mappings.get(alias, set())
        canonical = next(iter(candidates)) if len(candidates) == 1 else ''
        assignments = splits.get(canonical, set())
        split = next(iter(assignments)) if len(assignments) == 1 else ''
        session = sessions[pair][0] if len(sessions[pair]) == 1 else {}
        evidence = qa[pair][0] if len(qa[pair]) == 1 else {}
        source, target = r.get('ct_path_p0', ''), r.get('ct_path_target', '')
        sh = hashes[source][0] if len(hashes[source]) == 1 else {}
        th = hashes[target][0] if len(hashes[target]) == 1 else {}
        reasons = []
        if roots:
            for path, scan, metadata, side in ((source, key[0], sh, 'source'), (target, key[1], th, 'target')):
                actual_path, raw, content = check_image(path, scan)
                if metadata.get('sha256') and metadata['sha256'] != raw:
                    reasons.append(side + '_image_hash_drift')
                checked = dict(metadata, sha256=raw, content_sha256=content)
                if side == 'source':
                    source, sh = actual_path, checked
                else:
                    target, th = actual_path, checked
        if not canonical: reasons.append('unresolved_or_ambiguous_alias')
        if not split: reasons.append('missing_or_conflicting_split')
        if not all(key) or counts['discovery'][key] != 1: reasons.append('invalid_or_duplicate_discovery')
        if counts['workers'][key] != 1 or counts['merged'][key] != 1: reasons.append('registration_reconciliation')
        m = merged[key][0] if len(merged[key]) == 1 else {}
        if m and any(m.get(k, '') != r.get(k, '') for k in ('patient_id', 'subject_p0', 'subject_target', 'phase_target')):
            reasons.append('registration_identity_conflict')
        fields = ('patient_id', 'phase_target')
        if any(any(v.get(k, '') != r.get(k, '') for k in fields)
               for stage in ('workers', 'smoke', 'legacy') for v in by_stage[stage].get(key, [])):
            reasons.append('stage_identity_conflict')
        accession_source = r.get('accession_p0')
        accession_target = r.get('accession_target')
        if accession_source and accession_target and accession_source != accession_target:
            reasons.append('contradictory_session_accessions')
        if not session.get('session_id') or not session.get('proof') or not session.get('source_acquisition') or not session.get('target_acquisition'):
            reasons.append('unverified_session_or_acquisition')
        if r.get('phase_source', '').lower() not in ('ncct', 'p0_ncct', 'noncontrast', 'non-contrast', 'precontrast', 'pre-contrast') or r.get('phase_target', '').lower() not in ('p1_arterial_early', 'p2_arterial_late', 'p3_venous', 'p4_delayed', 'arterial', 'venous', 'portal', 'delayed'):
            reasons.append('unverified_phase_order')
        if not sh.get('sha256') or not th.get('sha256'): reasons.append('missing_image_hash')
        if m.get('status', '').lower() not in ('success', 'completed', 'ok'):
            reasons.append('registration_not_successful')
        if not evidence.get('version') or evidence.get('transform_valid', '').lower() != 'true' or evidence.get('support_valid', '').lower() != 'true' or not evidence.get('spatial_qa') or evidence.get('review_decision', '').lower() not in ('accepted', 'approved'):
            reasons.append('registration_qa_unverified')
        identities.append({'canonical_patient': canonical, 'dataset_alias': alias, 'pair_id': pair,
            'subject_p0': key[0], 'subject_target': key[1], 'session': session.get('session_id', ''),
            'session_proof': session.get('proof', ''), 'source_acquisition': session.get('source_acquisition', ''),
            'target_acquisition': session.get('target_acquisition', ''), 'phase_source': r.get('phase_source', ''),
            'phase_target': r.get('phase_target', ''), 'source_path': source, 'target_path': target,
            'source_sha256': sh.get('sha256', ''), 'target_sha256': th.get('sha256', ''),
            'source_content_sha256': sh.get('content_sha256', ''), 'target_content_sha256': th.get('content_sha256', ''),
            'source_parent_sha256': sh.get('parent_sha256', ''), 'target_parent_sha256': th.get('parent_sha256', ''),
            'split': split, 'inclusion': 'quarantine' if reasons else 'eligible', 'reason': ';'.join(reasons)})
    # Build a transitive image lineage graph: parent and child must share a split.
    parent = {}
    def find(x):
        parent.setdefault(x, x)
        if parent[x] != x: parent[x] = find(parent[x])
        return parent[x]
    def union(a, b):
        if a and b: parent[find(a)] = find(b)
    for row in identities:
        for side in ('source', 'target'):
            ids = [row[side + '_' + k] for k in ('sha256', 'content_sha256', 'parent_sha256')]
            for item in ids[1:]: union(ids[0], item)
    owners = defaultdict(list)
    targets = Counter(row['subject_target'] for row in identities if row['subject_target'])
    for idx, row in enumerate(identities):
        if targets[row['subject_target']] > 1:
            row['inclusion'] = 'quarantine'
            row['reason'] = ';'.join(filter(None, (row['reason'], 'reused_target')))
        for k in ('canonical_patient', 'source_acquisition', 'target_acquisition', 'subject_p0', 'subject_target'):
            if row[k]: owners[(k if k == 'canonical_patient' else 'scan' if k.startswith('subject_') else 'acquisition', row[k])].append(idx)
        for side in ('source', 'target'):
            digest = row[side + '_sha256']
            if digest: owners[('image', find(digest))].append(idx)
    for (kind, _), indices in owners.items():
        patients = {identities[i]['canonical_patient'] for i in indices if identities[i]['canonical_patient']}
        assigned = {identities[i]['split'] for i in indices if identities[i]['split']}
        if len(patients) > 1 or len(assigned) > 1:
            for i in indices:
                row = identities[i]; row['inclusion'] = 'quarantine'
                row['reason'] = ';'.join(filter(None, (row['reason'], kind + '_ownership_or_split_conflict')))
    for record in reg:
        ev = qa.get(record['pair_id'], [])
        ev = ev[0] if len(ev) == 1 else {}
        se = sessions.get(record['pair_id'], [])
        se = se[0] if len(se) == 1 else {}
        record.update({'session_proof': se.get('proof', ''), 'registration_version': ev.get('version', ''),
                       'transform_valid': ev.get('transform_valid', ''), 'support_valid': ev.get('support_valid', ''),
                       'spatial_qa': ev.get('spatial_qa', ''), 'review_decision': ev.get('review_decision', '')})
    report = {'population_counts': {name: len(rows) for name, rows in populations.items()},
              'population_distinct_pairs': {name: len(value) for name, value in counts.items()},
              'population_distinct_patient_aliases': {
                  name: len({r.get('patient_id') for r in rows if r.get('patient_id')})
                  for name, rows in populations.items()},
              'population_distinct_scan_aliases': {
                  name: len({s for r in rows for s in _key(r) if s}) for name, rows in populations.items()},
              'population_phase_counts': {name: dict(Counter(r.get('phase_target') for r in rows))
                                          for name, rows in populations.items()},
              'worker_file_count': len(workers), 'worker_row_counts': [len(x) for x in workers],
              'disposition_counts': dict(Counter(r['disposition'] for r in reg)),
              'identity_dispositions': dict(Counter(r['inclusion'] for r in identities)),
              'phase_counts': dict(Counter(r['phase_target'] for r in identities)),
              'unique_canonical_patients': len({r['canonical_patient'] for r in identities if r['canonical_patient']}),
              'excluded_patients': len({r['canonical_patient'] for r in identities if r['canonical_patient'] and r['inclusion'] != 'eligible'}),
              'reason_counts': dict(Counter(reason for r in identities for reason in r['reason'].split(';') if reason)),
              'comparisons': comparisons, 'archive_is_separate_population': True}
    return identities, reg, report
