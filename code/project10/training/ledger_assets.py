"""Evidence for explicitly configured image assets in a training ledger.

Asset paths are resolved relative to the caller-supplied input root.  The
module never infers that an image is an expert annotation from its filename.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def _path(root, value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else Path(root) / path


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def image_evidence(path, count_labels=True):
    """Hash the actual file and inspect a NIfTI image when nibabel is available.

    An unreadable image remains explicitly unknown; its byte hash is still
    useful evidence and hashing never relies on a manifest's asserted digest.
    """
    path = Path(path)
    evidence = {'sha256': None, 'geometry': None, 'voxel_counts': None,
                'support_voxels': None, 'image_status': 'unknown'}
    if not path.is_file():
        evidence['image_status'] = 'missing'
        return evidence
    evidence['sha256'] = sha256_file(path)
    try:
        import nibabel as nib
        import numpy as np
    except ImportError:
        return evidence
    try:
        if path.name.endswith('.nrrd'):
            import nrrd
            data, header = nrrd.read(str(path))
            directions = np.asarray(header['space directions'])
            if directions.shape != (3, 3) or data.ndim != 3 or header.get('space') not in (
                'left-posterior-superior', 'right-anterior-superior'
            ):
                return evidence
            affine = np.eye(4)
            affine[:3, :3], affine[:3, 3] = directions.T, header['space origin']
            if header['space'] == 'left-posterior-superior':
                affine = np.diag([-1, -1, 1, 1]) @ affine
            evidence['geometry'] = {'shape': list(data.shape), 'affine': affine.tolist(),
                                    'spacing': np.linalg.norm(directions, axis=1).tolist()}
            evidence['image_status'] = 'readable' if np.isfinite(data).all() else 'invalid'
            return evidence
        image = nib.load(str(path))
        data = np.asanyarray(image.dataobj)
        if data.ndim != 3 or not np.isfinite(data).all():
            evidence['image_status'] = 'invalid'
            return evidence
        evidence['geometry'] = {'shape': list(data.shape), 'affine': image.affine.tolist(),
                                'spacing': list(image.header.get_zooms()[:3])}
        if count_labels:
            values, counts = np.unique(data, return_counts=True)
            evidence['voxel_counts'] = {str(v.item()): int(c) for v, c in zip(values, counts)}
            evidence['support_voxels'] = int(np.count_nonzero(data))
        evidence['image_status'] = 'readable'
    except (ImportError, OSError, ValueError, TypeError, EOFError, KeyError, nib.filebasedimages.ImageFileError):
        evidence['image_status'] = 'unreadable'
    return evidence


def _hash_status(actual, expected):
    if not actual or not expected:
        return 'unknown'
    return 'match' if actual.lower() == str(expected).lower() else 'mismatch'


def _alignment(a, b):
    if not a or not b:
        return 'unknown'
    import numpy as np
    return ('aligned' if a['shape'] == b['shape'] and
            np.allclose(a['affine'], b['affine'], rtol=0, atol=1e-4)
            else 'mismatch')


def _weights(raw, root):
    if not isinstance(raw, dict):
        return {'metadata': raw, 'sha256': None, 'hash_status': 'unknown'}
    result = dict(raw)
    path = raw.get('path')
    actual = sha256_file(_path(root, path)) if path and _path(root, path).is_file() else None
    result.update(sha256=actual, hash_status=_hash_status(actual, raw.get('expected_sha256')))
    return result


def _asset(raw, root, identities, reference=False):
    if not isinstance(raw, dict):
        raise ValueError('asset entries must be objects')
    path = raw.get('path')
    ct_path = raw.get('ct_path')
    image = image_evidence(_path(root, path)) if path else image_evidence(Path(root) / '__missing_asset__')
    ct = image_evidence(_path(root, ct_path), count_labels=False) if ct_path else None
    pair_id = raw.get('pair_id')
    matches = [row for row in identities if pair_id and row.get('pair_id') == pair_id]
    ct_hashes = {row.get(key) for row in matches for key in ('source_sha256', 'target_sha256') if row.get(key)}
    binding = ('unknown' if not ct or not ct.get('sha256') or not ct_hashes else
               'match' if ct['sha256'] in ct_hashes else 'mismatch')
    result = {
        'id': raw.get('id'), 'pair_id': pair_id, 'path': path, 'ct_path': ct_path,
        'producer': raw.get('producer'), 'version': raw.get('version'), 'task': raw.get('task'),
        'label_dictionary': raw.get('label_dictionary'), 'weights': _weights(raw.get('weights'), root),
        'image': image, 'hash_status': _hash_status(image['sha256'], raw.get('expected_sha256')),
        'ct': ct, 'ct_hash_status': _hash_status(ct and ct['sha256'], raw.get('expected_ct_sha256')),
        'identity_binding': binding,
        'alignment': _alignment(image['geometry'], ct and ct['geometry']),
        'schema_status': 'unverified',
    }
    if reference:
        status = raw.get('annotation_status')
        result['annotation_status'] = status if status in ('direct', 'propagated') else 'unknown'
        # Trust is an explicit assertion, and only direct annotations can be
        # treated as direct references. Evidence discrepancies override it.
        if raw.get('trusted') is False:
            trust = 'untrusted'
        elif (raw.get('trusted') is True and status == 'direct' and binding == 'match'
              and result['alignment'] == 'aligned' and result['hash_status'] == 'match'
              and result['ct_hash_status'] != 'mismatch'):
            trust = 'trusted_direct'
        elif raw.get('trusted') is True and status == 'propagated':
            trust = 'propagated_not_direct'
        else:
            trust = 'unknown'
        result['reference_status'] = trust
    return result


def build_assets(config, root, identities):
    """Build explicit mask/reference records and a compact evidence summary."""
    mask_inputs = list(config.get('masks', []))
    reference_inputs = list(config.get('references', []))
    if config.get('asset_splits'):
        audited = json.loads(_path(root, config['asset_splits']).read_text())
        for pair, paths in sorted(audited.get('pair_files', {}).items()):
            for kind in ('mask', 'support'):
                if paths.get(kind):
                    mask_inputs.append({'id': kind, 'pair_id': pair, 'path': paths[kind],
                                        'ct_path': paths.get('source'),
                                        'expected_sha256': audited.get('files', {}).get(paths[kind]),
                                        'expected_ct_sha256': audited.get('files', {}).get(paths.get('source'))})
    if config.get('reference_cohort'):
        cohort = json.loads(_path(root, config['reference_cohort']).read_text())
        for name, item in sorted(cohort.get('inputs', {}).items()):
            reference_inputs.append({'id': name, 'path': item.get('reference'), 'ct_path': item.get('ct'),
                                     'expected_sha256': item.get('reference_sha256'),
                                     'expected_ct_sha256': item.get('ct_sha256'),
                                     'annotation_status': item.get('annotation')})
        for name in sorted(cohort.get('exclusions', {})):
            reference_inputs.append({'id': name})
    masks = [_asset(item, root, identities) for item in mask_inputs]
    references = [_asset(item, root, identities, True) for item in reference_inputs]
    records = masks + references
    aggregate = {'masks': len(masks), 'references': len(references),
                 'hash_mismatches': sum(r['hash_status'] == 'mismatch' or
                                        r['ct_hash_status'] == 'mismatch' or
                                        r['weights']['hash_status'] == 'mismatch' for r in records),
                 'alignment_mismatches': sum(r['alignment'] == 'mismatch' for r in records),
                 'trusted_direct_references': sum(r['reference_status'] == 'trusted_direct' for r in references),
                 'unverified_mask_schemas': sum(r['schema_status'] == 'unverified' for r in masks)}
    return masks, references, aggregate
