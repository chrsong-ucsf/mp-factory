"""Independently verify every saved tumor, its inputs, and procedural kinetics."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to

from project10.datasets.multiphase_paired_dataset import MultiphasePairedDataset
from project10.evaluation.verify_tumor_kinetic_controllability import run_dynamic_containment_suite

TYPES = {'hcc', 'pdac', 'hemangioma', 'metastasis'}
PHASES = ('ncct', 'arterial', 'venous')


def sha(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify_one(root, entry, ds, indices):
    candidate, pair, kind = entry['candidate'], entry['pair_id'], entry['type']
    from project10.kinetics.produce_host_masks import validate_producer
    if candidate['pair_id'] != pair or sha(candidate['source']) != candidate['source_sha256'] or sha(candidate['host_producer']) != candidate['host_producer_sha256']:
        raise ValueError('Changed or inconsistent source identity')
    producer = json.loads(Path(candidate['host_producer']).read_text())
    validate_producer(producer)
    if producer['source'] != candidate['source'] or producer['source_sha256'] != candidate['source_sha256']:
        raise ValueError('Host producer source identity mismatch')
    crop = ds[indices[pair]]['ncct']
    expected = np.asarray(crop[0], dtype=np.float32) * 2000.0
    affine = np.asarray(crop.affine)
    folder = root / entry['folder']
    if folder.parent != root or folder.name != f'{pair}__{kind}':
        raise ValueError('Invalid lesion folder identity')
    loaded = {}
    for name in ('source_crop.nii.gz', 'mask.nii.gz', *(p + '.nii.gz' for p in PHASES)):
        path = folder / name
        if sha(path) != entry['hashes'][name]:
            raise ValueError(f'Changed saved {name}')
        image = nib.load(path)
        values = np.asanyarray(image.dataobj)
        if image.shape != expected.shape or not np.allclose(image.affine, affine, atol=1e-4, rtol=0) or not np.isfinite(values).all():
            raise ValueError(f'Invalid geometry or values in {name}')
        loaded[name] = values
    source = loaded['source_crop.nii.gz']
    if not np.array_equal(source, expected):
        raise ValueError('Saved source crop differs from audited source CT')
    mask = loaded['mask.nii.gz']
    if not np.isin(mask, [0, 1]).all() or int(mask.sum()) < 50:
        raise ValueError('Invalid lesion mask')
    lesion = mask.astype(bool)
    organ = 'pancreas' if kind == 'pdac' else 'liver'
    host = np.asanyarray(resample_from_to(nib.load(producer['masks'][organ]['path']), (source.shape, affine), order=0).dataobj) == 1
    count = int(lesion.sum())
    volume = count * abs(np.linalg.det(affine[:3, :3])) / 1000
    if (lesion & ~host).any() or int(host.sum()) < 200 or count != entry['voxels'] or not np.isclose(volume, entry['volume_cc'], rtol=1e-5, atol=1e-5):
        raise ValueError('Host containment, count, or volume mismatch')
    means = {}
    for phase in PHASES:
        vol = loaded[phase + '.nii.gz']
        if not np.array_equal(vol[~lesion], source[~lesion]):
            raise ValueError(f'Outside-lesion change in {phase}')
        means[phase] = float(vol[lesion].mean())
        if not np.isclose(means[phase], entry['means_hu'][phase], atol=1e-4, rtol=1e-6):
            raise ValueError(f'Recorded intensity mismatch in {phase}')
    n, a, v = (means[p] for p in PHASES)
    compliant = {'hcc': a > n and v < a, 'pdac': a < n and v < n,
                 'hemangioma': a > n and v > n, 'metastasis': a > n}[kind]
    if not compliant:
        raise ValueError('Programmed directional kinetics not satisfied')
    return {'pair_id': pair, 'type': kind, 'voxels': count, 'volume_cc': volume,
            'means_hu': means, 'directional_compliance': True}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cohort', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    root = args.cohort.resolve()
    config = json.loads((root / 'config.json').read_text())
    kinetics = Path(__file__).parents[1] / 'kinetics' / 'multiphase_tumor_kinetics.py'
    generator = Path(__file__).parents[1] / 'kinetics' / 'replacement_tumors.py'
    if config.get('geometry_backend') != 'ellipsoid' or config.get('kinetics_sha256') != sha(kinetics) or config.get('generator_sha256') != sha(generator):
        raise ValueError('Unpinned or changed generator geometry backend')
    attempts = json.loads((root / 'attempts.json').read_text())
    audit_dir = Path(config['input_audit'])
    if sha(audit_dir / 'candidates.jsonl') != config['input_audit_sha256'] or sha(audit_dir / 'config.json') != config['input_config_sha256']:
        raise ValueError('Source audit changed')
    audit = json.loads((audit_dir / 'config.json').read_text())
    if sha(audit['manifest']) != audit['manifest_sha256'] or sha(audit['splits']) != audit['splits_sha256']:
        raise ValueError('Source manifest or split changed')
    candidates = [json.loads(line) for line in (audit_dir / 'candidates.jsonl').read_text().splitlines()]
    if len(candidates) != audit['candidate_count'] or len({r['pair_id'] for r in candidates}) != len(candidates):
        raise ValueError('Incomplete or duplicate source audit')
    source_by_pair = {r['pair_id']: r for r in candidates}
    identities = [(r.get('pair_id'), r.get('type')) for r in attempts]
    expected = {(r['pair_id'], kind) for r in candidates for kind in TYPES}
    if len(identities) != len(expected) or set(identities) != expected:
        raise ValueError('Incomplete or duplicate candidate/type attempts')
    train_ids = set(json.loads(Path(audit['splits']).read_text())['splits']['train']['pair_ids'])
    ds = MultiphasePairedDataset(registration_csv=audit['manifest'], base_dir='.',
                                 mask_dir='results/totalseg_gi_masks', totalseg_task='total')
    indices = {str(row['pair_id']): i for i, row in ds.df.iterrows()}
    generated = [r for r in attempts if r['status'] == 'generated']
    if len({(r['pair_id'], r['type']) for r in generated}) != len(generated):
        raise ValueError('Duplicate generated lesion identities')
    failures = [{'type': r['type'], 'pair_id': r.get('pair_id'), 'error': r.get('reason')} for r in attempts if r['status'] == 'failed']
    results = []
    for row in generated:
        try:
            if row['pair_id'] not in train_ids or row['candidate'] != source_by_pair.get(row['pair_id']):
                raise ValueError('Lesion does not match an audited training candidate')
            results.append(verify_one(root, row, ds, indices))
        except Exception as exc:
            failures.append({'type': row['type'], 'pair_id': row['pair_id'], 'error': f'{type(exc).__name__}: {exc}'})
        print(f'verified {len(results) + len(failures)}/{len(generated)}', flush=True)
    controls = run_dynamic_containment_suite()
    passed = bool(generated and len(results) == len(generated) and not failures and
                  {r['type'] for r in results} == TYPES and controls['all_passed'])
    result = {'passed': passed, 'mode': config['mode'], 'cohort': str(root),
              'geometry_backend': 'ellipsoid', 'lineage_version': 'totalsegmentator-native-binary-v1',
              'cohort_config_sha256': sha(root / 'config.json'), 'attempts_sha256': sha(root / 'attempts.json'),
              'input_audit_sha256': config['input_audit_sha256'], 'verification_script_sha256': sha(__file__),
              'attempt_status': dict(Counter(r['status'] for r in attempts)), 'verified': len(results),
              'manifest_rows': len(generated),
              'subtypes': {kind: {'n': sum(r['type'] == kind for r in results),
                                  'directional_compliance': 1.0} for kind in sorted({r['type'] for r in results})},
              'results': results, 'failures': failures, 'synthetic_controls': controls,
              'scope': 'Procedural kinetics and geometry; no clinical realism claim'}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    with (args.out.parent / 'lesions.csv').open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['pair_id', 'type', 'voxels', 'volume_cc', 'means_hu', 'directional_compliance'])
        writer.writeheader()
        writer.writerows(results)
    if not passed:
        raise RuntimeError('Independent verification failed; see evidence')


if __name__ == '__main__':
    main()
