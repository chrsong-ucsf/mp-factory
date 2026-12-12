"""Audit candidate NCCT crops and raw organ masks for a replacement lesion cohort.

Run under Slurm. Only residual-training patients are eligible, to avoid using
held-out patients when developing procedural lesions. No source is modified.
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
from project10.training.build_audited_manifest import verify_audited_inputs


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, default=Path('results/closeout/smoke_20261211c/registration_log_audited.csv'))
    p.add_argument('--splits', type=Path, default=Path('results/closeout/smoke_20261211c/audited_splits.json'))
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    verify_audited_inputs(args.manifest, args.splits, 'results/totalseg_gi_masks', 'total')
    audit = json.loads(args.splits.read_text())
    ds = MultiphasePairedDataset(registration_csv=args.manifest, base_dir='.',
                                 mask_dir='results/totalseg_gi_masks', totalseg_task='total')
    train = set(audit['splits']['train']['pair_ids'])
    seen = set()
    selected = []
    for i, row in ds.df.iterrows():
        pair, subject = str(row['pair_id']), str(row['subject_p0'])
        if pair in train and subject not in seen:
            selected.append((i, pair, subject, str(row['patient_id'])))
            seen.add(subject)
    info = {'manifest_sha256': sha(args.manifest), 'splits_sha256': sha(args.splits),
            'manifest': str(args.manifest.resolve()), 'splits': str(args.splits.resolve()),
            'revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
            'selection': 'first audited training pair per NCCT subject',
            'mask_schema': 'TotalSegmentator total v2 labels 5=liver, 7=pancreas; producer version not checkpoint-bound',
            'candidate_count': len(selected)}
    (args.out / 'config.json').write_text(json.dumps(info, indent=2) + '\n')
    with (args.out / 'candidates.jsonl').open('x') as stream:
        for number, (index, pair, subject, patient) in enumerate(selected, 1):
            record = {'pair_id': pair, 'subject_id': subject, 'patient_id': patient}
            try:
                paths = audit['pair_files'][pair]
                source, mask_path = paths['source'], paths['mask']
                batch = ds[index]
                crop = batch['ncct']
                image = np.asarray(crop[0]) * 2000.0
                affine = np.asarray(crop.affine)
                organ = nib.load(mask_path)
                raw = np.asanyarray(organ.dataobj)
                if raw.ndim != 3 or not np.isfinite(raw).all() or (raw != np.floor(raw)).any() or raw.min() < 0 or raw.max() > 117:
                    raise ValueError('mask is not a plausible raw total-label image')
                labels = np.asanyarray(resample_from_to(organ, (image.shape, affine), order=0).dataobj)
                if not np.isfinite(image).all() or np.linalg.det(affine[:3, :3]) == 0:
                    raise ValueError('invalid NCCT crop or affine')
                counts = {str(k): int((labels == k).sum()) for k in (5, 7)}
                tissue = int(((image > -175) & (image < 250)).sum())
                if not tissue:
                    raise ValueError('empty soft-tissue crop')
                record.update(status='audited', source=source, source_sha256=sha(source),
                              host_mask=mask_path, host_sha256=sha(mask_path),
                              shape=list(image.shape), affine=affine.tolist(),
                              source_crop_hu_min=float(image.min()), source_crop_hu_max=float(image.max()),
                              tissue_voxels=tissue, host_voxels=counts,
                              liver_eligible=counts['5'] >= 200, pancreas_eligible=counts['7'] >= 200,
                              resampling='nearest-neighbor raw labels to MONAI 1.5mm centered NCCT crop grid')
                if record['source_sha256'] != audit['files'][source] or record['host_sha256'] != audit['files'][mask_path]:
                    raise ValueError('input changed relative to frozen QA')
            except Exception as exc:
                record.update(status='excluded', reason=f'{type(exc).__name__}: {exc}')
            stream.write(json.dumps(record, allow_nan=False) + '\n')
            stream.flush()
            print(f'audited {number}/{len(selected)}: {record["status"]}', flush=True)


if __name__ == '__main__':
    main()
