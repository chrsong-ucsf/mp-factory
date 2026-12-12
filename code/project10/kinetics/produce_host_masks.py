"""Produce named native-grid organ masks and a lineage-bound pilot source audit."""
import argparse
import hashlib
import importlib.metadata
import json
import subprocess
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to

from project10.kinetics.replacement_tumors import sha

MODEL = Path('/mnt/scratch/user/chrsong/.totalsegmentator/nnunet/results/Dataset297_TotalSegmentator_total_3mm_1559subj')


def inventory(root, pattern):
    return {str(p.resolve()): sha(p) for p in sorted(root.rglob(pattern)) if p.is_file()}


def overlay_inventory(root):
    return {str(p.resolve()): sha(p) for p in sorted(root.rglob('*'))
            if p.is_file() and '__pycache__' not in p.parts and not p.name.endswith('.pyc')}


def validate_producer(record):
    if record.get('format') != 'totalsegmentator-native-binary-v1' or record.get('task') != 'total' or record.get('fast') is not True:
        raise ValueError('Unverified host producer contract')
    if record.get('producer_script_sha256') != sha(__file__):
        raise ValueError('Changed host producer script')
    expected = ['TotalSegmentator', '-i', record['source'], '-o', str(Path(record['masks']['liver']['path']).parent), '--fast', '--task', 'total', '--device', 'gpu']
    if record.get('command') != expected:
        raise ValueError('Unexpected host producer command')
    if not record.get('weights') or not record.get('software_files') or not record.get('overlay_files'):
        raise ValueError('Missing host producer implementation or weights')
    if overlay_inventory(Path(record['overlay'])) != record['overlay_files']:
        raise ValueError('Host producer overlay changed')
    if not any(p.endswith('checkpoint_final.pth') for p in record['weights']):
        raise ValueError('Missing model checkpoint')
    for path, digest in {**record['weights'], **record['software_files'], **record['overlay_files']}.items():
        if sha(path) != digest:
            raise ValueError('Host producer software or weights changed')
    if sha(record['source']) != record['source_sha256']:
        raise ValueError('Host producer source changed')
    if set(record['masks']) != {'liver', 'pancreas'}:
        raise ValueError('Missing named organ masks')
    for value in record['masks'].values():
        if sha(value['path']) != value['sha256']:
            raise ValueError('Host producer mask changed')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--previous-audit', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--count', type=int, default=2)
    p.add_argument('--overlay', type=Path, required=True)
    args = p.parse_args()
    previous = json.loads((args.previous_audit / 'config.json').read_text())
    records = [json.loads(line) for line in (args.previous_audit / 'candidates.jsonl').read_text().splitlines()]
    eligible = [x for x in records if x['status'] == 'audited'][:args.count]
    if len(eligible) != args.count or args.count <= 0:
        raise ValueError('Insufficient candidates')
    args.out.mkdir(parents=True, exist_ok=False)
    import totalsegmentator
    import nnunetv2
    modules = (Path(totalsegmentator.__file__).parent, Path(nnunetv2.__path__[0]))
    overlay = args.overlay.resolve()
    import urllib3, httpx, skimage
    for module in (urllib3, httpx, skimage, totalsegmentator):
        if not Path(module.__file__).resolve().is_relative_to(overlay):
            raise ValueError('Required overlay package not loaded from pinned overlay')
    overlay_files = overlay_inventory(overlay)
    if not overlay_files:
        raise ValueError('Empty dependency overlay')
    software = {}
    for module in modules:
        software.update(inventory(module, '*.py'))
    weights = {**inventory(MODEL, '*.json'), **inventory(MODEL, 'checkpoint_final.pth')}
    if not software or not any(x.endswith('checkpoint_final.pth') for x in weights):
        raise ValueError('Model or software missing')
    for record in eligible:
        if sha(record['source']) != record['source_sha256']:
            raise ValueError('Original source changed')
        folder = args.out / record['subject_id']
        folder.mkdir()
        command = ['TotalSegmentator', '-i', record['source'], '-o', str(folder.resolve()), '--fast', '--task', 'total', '--device', 'gpu']
        subprocess.run(command, check=True)
        masks = {}
        for organ in ('liver', 'pancreas'):
            path = (folder / (organ + '.nii.gz')).resolve()
            image = nib.load(path)
            values = np.asanyarray(image.dataobj)
            if values.ndim != 3 or not np.isin(values, (0, 1)).all():
                raise ValueError('Invalid binary organ output')
            masks[organ] = {'path': str(path), 'sha256': sha(path)}
        producer = {'format': 'totalsegmentator-native-binary-v1', 'task': 'total', 'fast': True,
                    'producer_script_sha256': sha(__file__),
                    'source': record['source'], 'source_sha256': record['source_sha256'], 'command': command,
                    'versions': {name: importlib.metadata.version(name) for name in ('TotalSegmentator', 'nnunetv2', 'urllib3', 'httpx', 'scikit-image')},
                    'overlay': str(overlay),
                    'overlay_files': overlay_files,
                    'software_files': software, 'weights': weights, 'masks': masks}
        validate_producer(producer)
        path = (folder / 'producer.json').resolve()
        path.write_text(json.dumps(producer, indent=2) + '\n')
        counts = {}
        for organ, label in (('liver', '5'), ('pancreas', '7')):
            img = nib.load(masks[organ]['path'])
            resampled = np.asanyarray(resample_from_to(img, (record['shape'], np.array(record['affine'])), order=0).dataobj)
            counts[label] = int((resampled == 1).sum())
        record.update(host_producer=str(path), host_producer_sha256=sha(path), host_voxels=counts,
                      liver_eligible=counts['5'] >= 200, pancreas_eligible=counts['7'] >= 200,
                      resampling='nearest-neighbor native binary organ masks to audited NCCT crop grid')
        record.pop('host_mask', None)
        record.pop('host_sha256', None)
    config = dict(previous, candidate_count=len(eligible), mask_schema='named binary native CT masks with producer lineage',
                  previous_audit_sha256=sha(args.previous_audit / 'candidates.jsonl'))
    (args.out / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    with (args.out / 'candidates.jsonl').open('x') as f:
        for row in eligible:
            f.write(json.dumps(row, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
