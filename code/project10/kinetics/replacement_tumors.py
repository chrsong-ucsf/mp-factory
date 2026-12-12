"""Generate a versioned, provenance-bound procedural tumor pilot or cohort.

The inputs are a completed training-patient source audit. Every attempt is
recorded. A full cohort is permitted only after an independent pilot audit.
"""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to

from project10.datasets.multiphase_paired_dataset import MultiphasePairedDataset
from project10.kinetics.multiphase_tumor_kinetics import MultiPhaseTumorAugment, SUPPORTED_TUMOR_TYPES

PHASES = ('ncct', 'arterial', 'venous')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def read_candidates(directory):
    config = json.loads((directory / 'config.json').read_text())
    records = [json.loads(line) for line in (directory / 'candidates.jsonl').read_text().splitlines()]
    if len(records) != config['candidate_count'] or len({r['pair_id'] for r in records}) != len(records):
        raise ValueError('Source audit is incomplete or has duplicate candidates')
    if sha(config['manifest']) != config['manifest_sha256'] or sha(config['splits']) != config['splits_sha256']:
        raise ValueError('Audited source manifest or split changed')
    if config.get('mask_schema') != 'named binary native CT masks with producer lineage':
        raise ValueError('Source audit lacks producer-bound named organ masks')
    if any(r['status'] == 'audited' and not r.get('host_producer_sha256') for r in records):
        raise ValueError('Source audit lacks host producer provenance')
    return config, records


def source_crop(ds, index, candidate):
    from project10.kinetics.produce_host_masks import validate_producer
    if sha(candidate['host_producer']) != candidate['host_producer_sha256']:
        raise ValueError('Host producer record changed')
    producer = json.loads(Path(candidate['host_producer']).read_text())
    validate_producer(producer)
    if producer['source'] != candidate['source'] or producer['source_sha256'] != candidate['source_sha256']:
        raise ValueError('Host producer source identity mismatch')
    batch = ds[index]
    tensor = batch['ncct']
    image = np.asarray(tensor[0], dtype=np.float32) * 2000.0
    affine = np.asarray(tensor.affine)
    if list(image.shape) != candidate['shape'] or not np.allclose(affine, candidate['affine'], atol=1e-5, rtol=0):
        raise ValueError('NCCT crop grid differs from input audit')
    labels = np.zeros(image.shape, dtype=np.uint8)
    for organ, label in (('liver', 5), ('pancreas', 7)):
        raw = nib.load(producer['masks'][organ]['path'])
        mask = np.asanyarray(resample_from_to(raw, (image.shape, affine), order=0).dataobj)
        if not np.isin(mask, (0, 1)).all() or ((mask == 1) & (labels != 0)).any():
            raise ValueError('Invalid or overlapping binary organ masks')
        labels[mask == 1] = label
    if {str(k): int((labels == k).sum()) for k in (5, 7)} != candidate['host_voxels']:
        raise ValueError('Resampled host labels differ from input audit')
    if not np.isfinite(image).all():
        raise ValueError('Non-finite source crop')
    return image, affine, labels


def save_image(path, data, affine):
    if path.exists():
        raise FileExistsError(path)
    nib.save(nib.Nifti1Image(data, affine), path)
    return sha(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-audit', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--mode', choices=('pilot', 'cohort'), required=True)
    p.add_argument('--pilot-evidence', type=Path)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    audit, candidates = read_candidates(args.input_audit)
    if args.mode == 'cohort':
        if not args.pilot_evidence:
            p.error('cohort requires --pilot-evidence')
        evidence = json.loads(args.pilot_evidence.read_text())
        pilot = Path(evidence.get('cohort', ''))
        if (not evidence.get('passed') or evidence.get('mode') != 'pilot' or
                evidence.get('input_audit_sha256') != sha(args.input_audit / 'candidates.jsonl') or
                evidence.get('cohort_config_sha256') != sha(pilot / 'config.json') or
                evidence.get('attempts_sha256') != sha(pilot / 'attempts.json') or
                evidence.get('geometry_backend') != 'ellipsoid' or
                evidence.get('lineage_version') != 'totalsegmentator-native-binary-v1' or
                evidence.get('verification_script_sha256') != sha(Path(__file__).parents[1] / 'evaluation' / 'verify_replacement_tumors.py') or
                not evidence.get('synthetic_controls', {}).get('all_passed') or
                {r['type'] for r in evidence.get('results', [])} != set(SUPPORTED_TUMOR_TYPES)):
            raise ValueError('Pilot evidence does not verify this source audit')
    args.out.mkdir(parents=True, exist_ok=False)
    ds = MultiphasePairedDataset(registration_csv=audit['manifest'], base_dir='.',
                                 mask_dir='results/totalseg_gi_masks', totalseg_task='total')
    indices = {str(row['pair_id']): i for i, row in ds.df.iterrows()}
    config = {'mode': args.mode, 'revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
              'generator_sha256': sha(__file__), 'kinetics_sha256': sha(Path(__file__).with_name('multiphase_tumor_kinetics.py')),
              'input_audit': str(args.input_audit.resolve()), 'input_audit_sha256': sha(args.input_audit / 'candidates.jsonl'),
              'input_config_sha256': sha(args.input_audit / 'config.json'), 'seed': args.seed,
              'size': 'small', 'phases': list(PHASES),
              'geometry_backend': 'ellipsoid',
              'pilot_evidence': str(args.pilot_evidence.resolve()) if args.pilot_evidence else None,
              'pilot_evidence_sha256': sha(args.pilot_evidence) if args.pilot_evidence else None,
              'scope': 'Procedural simulator consistency, not clinical validation'}
    (args.out / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    attempts = []
    for kind in SUPPORTED_TUMOR_TYPES:
        eligible_key = 'pancreas_eligible' if kind == 'pdac' else 'liver_eligible'
        eligible = [r for r in candidates if r['status'] == 'audited' and r[eligible_key]]
        eligible_ids = {r['pair_id'] for r in eligible}
        for candidate in candidates:
            if candidate['pair_id'] not in eligible_ids:
                attempts.append({'type': kind, 'pair_id': candidate['pair_id'], 'status': 'excluded',
                                 'reason': candidate.get('reason', 'Insufficient host on crop')})
        if args.mode == 'pilot':
            for candidate in eligible[1:]:
                attempts.append({'type': kind, 'pair_id': candidate['pair_id'], 'status': 'excluded',
                                 'reason': 'Not selected for pilot'})
            eligible = eligible[:1]
        if not eligible:
            attempts.append({'type': kind, 'status': 'excluded', 'reason': 'No eligible host crop'})
        for candidate in eligible:
            pair = candidate['pair_id']
            entry = {'type': kind, 'pair_id': pair, 'subject_id': candidate['subject_id'],
                     'patient_id': candidate['patient_id'], 'candidate': candidate,
                     'seed': (args.seed + int(hashlib.sha256(f'{pair}:{kind}'.encode()).hexdigest()[:8], 16)) % (2 ** 32)}
            try:
                if Path(pair).name != pair:
                    raise ValueError('Invalid pair identifier')
                image, affine, labels = source_crop(ds, indices[pair], candidate)
                host = labels == (7 if kind == 'pdac' else 5)
                aug = MultiPhaseTumorAugment(tumor_type=kind, size='small',
                                              organ='pancreas' if kind == 'pdac' else 'liver', seed=entry['seed'],
                                              geometry_backend='ellipsoid')
                aug.sample_geometry(host)
                lesion = np.asarray(aug.geo_mask, dtype=bool)
                if int(lesion.sum()) < 50 or (lesion & ~host).any():
                    raise ValueError('Empty, too small, or non-contained lesion')
                folder = args.out / f'{pair}__{kind}'
                folder.mkdir(exist_ok=False)
                hashes = {'source_crop.nii.gz': save_image(folder / 'source_crop.nii.gz', image, affine),
                          'mask.nii.gz': save_image(folder / 'mask.nii.gz', lesion.astype(np.uint8), affine)}
                means = {}
                for phase in PHASES:
                    vol = aug.apply(image, host, phase=phase)
                    hashes[phase + '.nii.gz'] = save_image(folder / (phase + '.nii.gz'), vol, affine)
                    means[phase] = float(vol[lesion].mean())
                entry.update(status='generated', folder=folder.name, hashes=hashes,
                             voxels=int(lesion.sum()), volume_cc=float(lesion.sum() * abs(np.linalg.det(affine[:3, :3])) / 1000), means_hu=means)
            except Exception as exc:
                entry.update(status='failed', reason=f'{type(exc).__name__}: {exc}')
            attempts.append(entry)
            print(f'{kind} {pair}: {entry["status"]}', flush=True)
    (args.out / 'attempts.json').write_text(json.dumps(attempts, indent=2, allow_nan=False) + '\n')
    if any(r['status'] == 'failed' for r in attempts) or {r['type'] for r in attempts if r['status'] == 'generated'} != set(SUPPORTED_TUMOR_TYPES):
        raise RuntimeError('Generation failures; see attempts.json')


if __name__ == '__main__':
    main()
