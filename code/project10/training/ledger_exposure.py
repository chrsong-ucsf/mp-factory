"""Conservative checkpoint-bound exposure ledger.

Evidence JSON is a pinned, externally reviewed attestation, not a checkpoint parser.
A digest only establishes integrity; callers must choose trustworthy evidence sources.
"""
import hashlib
import json
from pathlib import Path


def _digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _bucket(patient):
    return int(hashlib.md5(f'stage1_val::42::{patient}'.encode()).hexdigest(), 16) % 10000


def build_exposure(config, root, identities):
    """Return patient/model rows and aggregate status; never infer absent exposure.

    Each model entry has id, checkpoint, checkpoint_sha256, evidence and
    evidence_sha256. Evidence JSON binds checkpoint_sha256, complete=true,
    membership={train:[aliases], validation:[aliases]}, parents and teachers
    (model IDs). Parent and teacher closure is propagated to each model.
    Evidence and checkpoint must both be independently pinned in the config.
    """
    root = Path(root)
    models = config.get('models', [])
    by_id = {}
    for model in models:
        mid = model.get('id')
        if not mid or mid in by_id:
            raise ValueError('model IDs must be nonempty and unique')
        by_id[mid] = model

    aliases, patients, split_sets, historical_aliases = {}, set(), {}, {}
    unresolved_identity = False
    for identity in identities:
        patient = identity.get('canonical_patient')
        alias = identity.get('dataset_alias')
        if not patient:
            unresolved_identity = True
            continue
        patients.add(patient)
        if alias:
            historical_aliases.setdefault(patient, set()).add(alias)
        for name in (patient, alias):
            if name:
                aliases.setdefault(name, set()).add(patient)
        split_sets.setdefault(patient, set()).add(identity.get('split', ''))
    ambiguous = {a for a, values in aliases.items() if len(values) != 1}
    known = {a: next(iter(v)) for a, v in aliases.items() if len(v) == 1}
    model_data = {}
    hash_cache = {}

    def digest(path):
        if path not in hash_cache:
            hash_cache[path] = _digest(path)
        return hash_cache[path]
    for mid, model in by_id.items():
        issues = []
        proof = {}
        weight_hash = ''
        try:
            checkpoint = root / model['checkpoint']
            weight_hash = digest(checkpoint)
            evidence = root / model['evidence']
            evidence_hash = digest(evidence)
            native = model.get('native_manifest') is True
            if (model.get('checkpoint_sha256') or not native) and weight_hash != model.get('checkpoint_sha256'):
                raise ValueError('checkpoint digest missing or changed')
            if (model.get('evidence_sha256') or not native) and evidence_hash != model.get('evidence_sha256'):
                raise ValueError('evidence digest missing or changed')
            proof = json.loads(evidence.read_text())
            if proof.get('checkpoint_sha256') != weight_hash:
                raise ValueError('evidence not bound to checkpoint')
            membership = proof.get('membership')
            if membership is None and 'train_patients' in proof and 'val_patients' in proof:
                membership = {'train': proof['train_patients'], 'validation': proof['val_patients']}
                proof['membership'] = membership
                issues.append('native manifest provides positive exposure only; ancestry and absence unknown')
                proof.setdefault('parents', [])
                proof.setdefault('teachers', [])
                proof.setdefault('lineage_sha256', {})
            elif proof.get('complete') is not True:
                issues.append('exposure attestation incomplete')
            if not isinstance(membership, dict) or not {'train', 'validation'} <= set(membership) or not set(membership) <= {'train', 'validation', 'held_out', 'development'}:
                raise ValueError('training and validation rosters required')
            if any(not isinstance(membership[k], list) for k in membership):
                raise ValueError('invalid roster')
            if not isinstance(proof.get('lineage_sha256'), dict):
                raise ValueError('lineage digest bindings required')
            for key in ('parents', 'teachers'):
                if not isinstance(proof.get(key), list) or any(not isinstance(x, str) for x in proof[key]):
                    raise ValueError('parent and teacher declarations required')
        except (OSError, KeyError, ValueError, TypeError, json.JSONDecodeError) as exc:
            issues.append(str(exc))
            proof = {}
        members = {role: set() for role in ('train', 'validation', 'held_out', 'development')}
        if proof:
            for role, roster in proof['membership'].items():
                for alias in roster:
                    if not isinstance(alias, str) or alias not in known:
                        issues.append('unresolved or ambiguous roster identity')
                    else:
                        members[role].add(known[alias])
            if members['train'] & members['validation']:
                issues.append('patient appears in training and validation')
        model_data[mid] = {'proof': proof, 'issues': issues, 'members': members, 'weights': weight_hash}

    def closure(mid, stack):
        if mid in stack:
            return set(), ['cyclic model lineage']
        if mid not in model_data:
            return set(), ['missing lineage model']
        data = model_data[mid]
        found, issues = {mid}, list(data['issues'])
        for parent in data['proof'].get('parents', []) + data['proof'].get('teachers', []):
            expected = data['proof'].get('lineage_sha256', {}).get(parent)
            if not expected or parent not in model_data or expected != model_data[parent]['weights']:
                issues.append('missing or mismatched lineage digest')
            nested, errors = closure(parent, stack | {mid})
            found.update(nested)
            issues.extend(errors)
        return found, issues

    rows, collisions = [], 0
    for mid in by_id:
        lineage, issues = closure(mid, set())
        direct = model_data[mid]
        for patient in sorted(patients):
            roles = []
            for source in sorted(lineage):
                for role in ('train', 'validation', 'held_out', 'development'):
                    if patient in model_data[source]['members'][role]:
                        roles.append(f'{source}:{role}')
            split = next(iter(split_sets[patient])) if len(split_sets[patient]) == 1 else 'unknown'
            bucket_aliases = historical_aliases.get(patient, set())
            bucket = _bucket(next(iter(bucket_aliases))) if len(bucket_aliases) == 1 else None
            collision = (split == 'test' and bucket is not None and 1000 <= bucket < 2000
                         and any(by_id[source].get('historical_rule') == 'stage2_seed42' for source in lineage))
            collisions += int(collision)
            parent_hashes = sorted(model_data[p]['weights'] for p in lineage - {mid} if model_data[p]['weights'])
            rows.append({'model': mid, 'canonical_patient': patient, 'split': split,
                         'weights_sha256': direct['weights'], 'parent_weights_sha256': ';'.join(parent_hashes),
                         'teacher': ';'.join(direct['proof'].get('teachers', [])),
                         'membership': ';'.join(roles) if roles else ('unknown' if issues else 'none'),
                         'source_proof': by_id[mid].get('evidence', ''),
                         'unknowns': '; '.join(sorted(set(issues))),
                         'historical_bucket': bucket, 'historical_residual_test_stage2_train_collision': collision,
                         'test_exposed': split == 'test' and bool(roles)})
    unknown = unresolved_identity or bool(ambiguous) or not by_id or not patients or any(closure(mid, set())[1] for mid in by_id)
    unknown |= any(len(s) != 1 or not next(iter(s)) for s in split_sets.values())
    unknown |= any(len(historical_aliases.get(p, set())) != 1 for p in patients) and any(m.get('historical_rule') == 'stage2_seed42' for m in models)
    exposed = sum(bool(row['test_exposed']) for row in rows)
    alias_collisions = []
    split_aliases = list(config.get('historical_test_patient_ids', []))
    alias_splits = config.get('historical_splits') or config.get('splits')
    if alias_splits:
        try:
            split_document = json.loads((root / alias_splits).read_text())
            split_aliases.extend(split_document['splits']['test']['patient_ids'])
        except (OSError, ValueError, KeyError, TypeError):
            unknown = True
    for alias in set(split_aliases):
        if isinstance(alias, str) and 1000 <= _bucket(alias) < 2000:
            alias_collisions.append(alias)
    collisions += len(alias_collisions)
    for mid, data in model_data.items():
        if not patients:
            rows.append({'model': mid, 'canonical_patient': '', 'split': 'unknown',
                         'weights_sha256': data['weights'], 'membership': 'unknown',
                         'source_proof': by_id[mid].get('evidence', ''),
                         'unknowns': 'no trusted canonical mapping; ' + '; '.join(data['issues'])})
    return rows, {'status': 'BLOCKED' if unknown or exposed or collisions else 'COMPLETE',
                  'unknown': bool(unknown), 'ambiguous_alias_count': len(ambiguous),
                  'test_exposure_rows': exposed, 'historical_bucket_collisions': collisions, 'alias_rule_only_collisions': len(alias_collisions),
                  'checkpoint_inventory': {mid: {'weights_sha256': data['weights'],
                                                  'lineage_status': 'unknown' if data['issues'] or not patients else 'recorded'}
                                           for mid, data in model_data.items()},
                  'note': 'Historical bucket collisions describe rules, not proof of actual checkpoint membership.'}
