#!/usr/bin/env python3
"""Inventory candidate JHU CTs; identity and anatomical review remain pending."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCES = (ROOT / 'CancerVerse/CancerVerse', ROOT / 'CancerVerse_dbox',
           ROOT / 'JHU_data_radiologist_corrected', Path('/mnt/scratch/user/chrsong/CancerVerse_data'))


def literal_assignment(path, name):
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError(f'missing assignment: {name}')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def walk_source(root):
    """Yield files without following links, recording every coverage gap."""
    gaps = []
    def onerror(error):
        gaps.append({'kind': 'traversal_error', 'path': error.filename,
                     'error': type(error).__name__, 'errno': error.errno})

    def walk():
        for directory, dirs, files in os.walk(root, followlinks=False, onerror=onerror):
            parent = Path(directory)
            for name in list(dirs):
                path = parent / name
                if path.is_symlink():
                    gaps.append({'kind': 'skipped_directory_symlink', 'path': str(path),
                                 'target': str(path.resolve())})
                    dirs.remove(name)
            for name in files:
                path = parent / name
                if path.is_symlink():
                    gaps.append({'kind': 'skipped_file_symlink', 'path': str(path),
                                 'target': str(path.resolve())})
                    continue
                yield path
    return walk(), gaps


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    os.umask(0o077)
    out = args.out.resolve()
    allowed = (ROOT / 'results').resolve()
    if not out.is_relative_to(allowed):
        p.error('output must be under results/')
    out.mkdir(mode=0o700, parents=False, exist_ok=False)
    mapping = literal_assignment(ROOT / 'code/evaluation/evaluate_jhu_radiologist_gpu.py', 'PROPAGATION_MAP')
    annotation_root = ROOT / 'JHU_data_radiologist_corrected'
    # Include every corrected annotation even if it is absent from the propagation map.
    for ann in annotation_root.glob('*.seg.nrrd'):
        mapping.setdefault(ann.name.removesuffix('.seg.nrrd'), ann.name)
    candidates = {sid: [] for sid in mapping}
    source_status = []
    for root in SOURCES:
        exists = root.is_dir()
        status = {'root': str(root), 'available': exists, 'coverage_gaps': []}
        source_status.append(status)
        if not exists:
            continue
        paths, gaps = walk_source(root)
        for candidate in paths:
            for sid in mapping:
                if ((candidate.parent.name == sid and candidate.name in ('ct.nii.gz', 'img.nii.gz')) or
                    candidate.name in (f'{sid}.nii.gz', f'{sid}_ct.nii.gz')):
                    candidates[sid].append(candidate)
        status['coverage_gaps'] = gaps
    import nibabel as nib
    import nrrd
    rows = []
    for sid, annotation in sorted(mapping.items()):
        annotation_path = annotation_root / annotation
        record = {'scan': sid, 'annotation': str(annotation_path),
                  'annotation_type': 'direct' if annotation == f'{sid}.seg.nrrd' else 'propagated',
                  'annotation_exists': annotation_path.is_file(), 'candidates': [],
                  'identity_review': 'pending', 'laterality_landmark_review': 'pending'}
        if annotation_path.is_file():
            try:
                h = nrrd.read_header(str(annotation_path))
                record['annotation_sha256'] = sha(annotation_path)
                record['annotation_geometry'] = {k: str(h.get(k)) for k in ('sizes', 'space', 'space directions', 'space origin')}
            except Exception as e:
                record['annotation_error'] = type(e).__name__
        for path in candidates[sid]:
            candidate = {'path': str(path), 'identity_review': 'pending'}
            try:
                img = nib.load(str(path))
                candidate.update(sha256=sha(path), shape=list(img.shape), affine=img.affine.tolist(),
                                 orientation=list(nib.aff2axcodes(img.affine)))
            except Exception as e:
                candidate['error'] = type(e).__name__
            record['candidates'].append(candidate)
        rows.append(record)
    summary = {'scans': len(rows), 'direct': sum(r['annotation_type'] == 'direct' for r in rows),
               'propagated': sum(r['annotation_type'] == 'propagated' for r in rows),
               'scans_with_candidates': sum(bool(r['candidates']) for r in rows),
               'scans_without_candidates': sum(not r['candidates'] for r in rows),
               'annotation_missing': sum(not r['annotation_exists'] for r in rows),
               'identity_and_anatomical_review': 'pending', 'sources_unavailable': sum(not r['available'] for r in source_status),
               'coverage_gaps': sum(len(r['coverage_gaps']) for r in source_status),
               'search_complete': all(r['available'] and not r['coverage_gaps'] for r in source_status)}
    (out / 'restricted_inventory.json').write_text(json.dumps({'sources': source_status, 'rows': rows}, indent=2))
    (out / 'aggregate.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
