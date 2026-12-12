"""Investigate examples across failure categories and types without altering inputs."""
import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to

from project10.evaluation.diagnose_tumor_artifacts import digest

ROOT = Path('results/project10/synthetic_tumors')
DIAG = Path('results/project10/diagnostics/tumor_audit_20261211')
MASK_DIRS = [Path('results/totalseg_gi_masks'), Path('results/totalseg_gi_masks_bdmap'), Path('results/totalseg_masks')]


def main():
    rows = [json.loads(line) for line in (DIAG / 'rows.jsonl').read_text().splitlines()]
    selected = {}
    for row in rows:
        checks = row['checks']
        groups = []
        if checks.get('voxel_count') is False:
            groups.append('voxel_mismatch')
        if checks.get('host_available') is False:
            groups.append('no_host')
        if checks.get('containment') is False:
            groups.append('outside_host')
        if not any(value is False for value in checks.values()) and not row['errors']:
            groups.append('pass')
        for group in groups:
            selected.setdefault((row['type'], group), row)
    with (ROOT / 'tumor_manifest_master.csv').open(newline='') as stream:
        manifest = list(csv.DictReader(stream))
    workers = {}
    for path in sorted(ROOT.glob('tumor_manifest_worker_*.csv')):
        with path.open(newline='') as stream:
            workers[str(path)] = {r['Mask_File']: r for r in csv.DictReader(stream)}
    results = []
    for (kind, group), row in sorted(selected.items()):
        image = nib.load(ROOT / row['mask'])
        lesion = np.asanyarray(image.dataobj).astype(bool)
        rec = {'group': group, 'type': kind, 'row_index': row['row_index'],
               'mask': row['mask'], 'worker_manifest_rows': {}, 'host_candidates': [], 'sources': []}
        for name, entries in workers.items():
            if row['mask'] in entries:
                rec['worker_manifest_rows'][name] = {'same_as_master': entries[row['mask']] == manifest[row['row_index']],
                                                     'record': entries[row['mask']]}
        for directory in MASK_DIRS:
            for suffix in ('.nii.gz', '.nii', '_mask.nii.gz', '_gi_mask.nii.gz', '_consensus.nii.gz', '_autolabel.nii.gz'):
                path = directory / (row['subject'] + suffix)
                if not path.exists():
                    continue
                try:
                    source = nib.load(path)
                    aligned = np.asanyarray(resample_from_to(source, (image.shape, image.affine), order=0).dataobj)
                    raw_values = np.unique(np.asanyarray(source.dataobj))
                    labels = {}
                    for value in (5, 7, 10):
                        host = aligned == value
                        labels[str(value)] = {'voxels': int(host.sum()), 'lesion_outside': int((lesion & ~host).sum())}
                    rec['host_candidates'].append({'path': str(path), 'sha256': digest(path),
                        'source_shape': list(source.shape), 'source_labels': raw_values.tolist(), 'labels_on_lesion_grid': labels})
                except Exception as exc:
                    rec['host_candidates'].append({'path': str(path), 'error': f'{type(exc).__name__}: {exc}'})
        for directory in (Path('results/project10/synthetic_volumes'), Path('results/project10/synthetic_volumes_v2')):
            for path in directory.glob(row['pair'] + '.nii*'):
                rec['sources'].append({'path': str(path), 'sha256': digest(path)})
        results.append(rec)
        print(f"Investigated {kind} {group}", flush=True)
    with (DIAG / 'forensic_examples.json').open('x') as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
