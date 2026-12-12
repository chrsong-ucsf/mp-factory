"""Independent, non-destructive checks of saved lesion artifacts, sharded by row.

This is a diagnostic, not a replacement for the closeout acceptance audit.
Run under Slurm with a fresh output directory and merge all shards afterwards.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np

from project10.kinetics.generate_multiphase_tumors import find_and_extract_host_parenchyma


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def inspect(row, root, dirs):
    result = {'mask': row['Mask_File'], 'pair': row['Pair_ID'], 'subject': row['Subject_ID'],
              'type': row['Tumor_Type'], 'checks': {}, 'errors': {}}
    checks, errors = result['checks'], result['errors']
    kind = row['Tumor_Type']
    organ = 'pancreas' if kind == 'pdac' else 'liver'
    checks['identity'] = (kind in {'pdac', 'hcc', 'hemangioma', 'metastasis'} and
        row['Organ'] == organ and row['Subject_ID'] == row['Pair_ID'].split('--')[0] and
        Path(row['Mask_File']).name == row['Mask_File'] and
        row['Mask_File'] == f"{row['Pair_ID']}_{kind}_mask.nii.gz")
    path = root / row['Mask_File']
    image = mask = None
    try:
        image = nib.load(path)
        arr = np.asanyarray(image.dataobj)
        checks['binary_nonempty'] = bool(arr.ndim == 3 and np.isin(arr, [0, 1]).all() and arr.any())
        result['mask_sha256'] = digest(path)
        result['mask_shape'] = list(arr.shape)
        if checks['binary_nonempty']:
            mask = arr.astype(bool)
            count = int(mask.sum())
            volume = float(count * abs(np.linalg.det(image.affine[:3, :3])) / 1000)
            recorded_count, recorded_volume = int(row['Tumor_Voxels']), float(row['Tumor_Volume_cc'])
            result.update(voxels=count, recorded_voxels=recorded_count,
                          volume_cc=volume if np.isfinite(volume) else None,
                          recorded_volume_cc=recorded_volume if np.isfinite(recorded_volume) else None)
            checks['voxel_count'] = count == recorded_count
            checks['physical_volume'] = bool(np.isfinite(volume) and volume > 0 and
                                               np.isclose(volume, recorded_volume, rtol=1e-5, atol=1e-5))
    except Exception as exc:
        errors['mask'] = f'{type(exc).__name__}: {exc}'
    if mask is not None:
        try:
            host, source = find_and_extract_host_parenchyma(row['Subject_ID'], dirs, mask,
                                                             str(path), organ, 'total', 200)
            checks['host_available'] = bool(source)
            if source:
                result['host'] = source
                result['host_sha256'] = digest(source)
                result['host_voxels'] = int(host.sum())
                result['outside_host_voxels'] = int((mask & ~host).sum())
                checks['containment'] = result['outside_host_voxels'] == 0
        except Exception as exc:
            errors['host'] = f'{type(exc).__name__}: {exc}'
    for phase in ('ncct', 'arterial', 'venous'):
        phase_path = root / row['Mask_File'].replace('_mask.nii.gz', f'_{phase}.nii.gz')
        try:
            ct = nib.load(phase_path)
            data = np.asanyarray(ct.dataobj)
            result[phase + '_sha256'] = digest(phase_path)
            checks[phase + '_geometry'] = bool(image is not None and ct.shape == image.shape and
                np.allclose(ct.affine, image.affine, rtol=0, atol=1e-4))
            checks[phase + '_finite'] = bool(np.isfinite(data).all())
            if mask is not None and checks[phase + '_geometry'] and checks[phase + '_finite']:
                observed = float(data[mask].mean())
                recorded = float(row[phase.capitalize() + '_Mean_HU'])
                result[phase + '_mean_hu'] = observed if np.isfinite(observed) else None
                result[phase + '_recorded_hu'] = recorded if np.isfinite(recorded) else None
                checks[phase + '_intensity'] = bool(np.isfinite(recorded) and abs(observed - recorded) <= 1.001)
        except Exception as exc:
            errors[phase] = f'{type(exc).__name__}: {exc}'
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('results/project10/synthetic_tumors'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--shard', type=int, required=True)
    p.add_argument('--shards', type=int, default=8)
    args = p.parse_args()
    if not 0 <= args.shard < args.shards:
        p.error('invalid shard')
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.root / 'tumor_manifest_master.csv'
    with manifest.open(newline='') as f:
        rows = list(csv.DictReader(f))
    dirs = [Path('results/totalseg_gi_masks'), Path('results/totalseg_gi_masks_bdmap'), Path('results/totalseg_masks')]
    manifest_hash = digest(manifest)
    path = args.out / f'rows_{args.shard:02d}.jsonl'
    counts = Counter()
    with path.open('x') as f:
        for i in range(args.shard, len(rows), args.shards):
            record = inspect(rows[i], args.root, dirs)
            record.update(row_index=i, manifest_sha256=manifest_hash)
            f.write(json.dumps(record, allow_nan=False) + '\n')
            f.flush()
            counts.update(k for k, v in record['checks'].items() if v is False)
            counts.update('error:' + k for k in record['errors'])
            if (i // args.shards) % 25 == 0:
                print(f'shard {args.shard}: row {i}/{len(rows)}', flush=True)
    if digest(manifest) != manifest_hash:
        raise RuntimeError('Manifest changed during diagnostic')
    print(json.dumps(dict(counts), sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
