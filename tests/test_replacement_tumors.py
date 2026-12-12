import nibabel as nib
import numpy as np
import pytest

from code.project10.evaluation.verify_replacement_tumors import sha, verify_one


def test_independent_audit_detects_outside_change_and_input_drift(tmp_path, monkeypatch):
    import json
    from code.project10.kinetics import produce_host_masks
    monkeypatch.setattr(produce_host_masks, 'validate_producer', lambda record: None)
    # The verifier imports through project10; patch that module identity too.
    from project10.kinetics import produce_host_masks as production_module
    monkeypatch.setattr(production_module, 'validate_producer', lambda record: None)
    affine = np.eye(4)
    source = np.full((8, 8, 8), 50, dtype=np.float32)
    mask = np.zeros(source.shape, dtype=np.uint8)
    mask[1:5, 1:5, 1:5] = 1
    folder = tmp_path / 'a__hcc'
    folder.mkdir()
    host = tmp_path / 'host.nii.gz'
    source_path = tmp_path / 'source.nii.gz'
    nib.save(nib.Nifti1Image(np.ones(source.shape, dtype=np.uint8), affine), host)
    nib.save(nib.Nifti1Image(source, affine), source_path)
    def save(name, values):
        nib.save(nib.Nifti1Image(values, affine), folder / name)
    save('source_crop.nii.gz', source)
    save('mask.nii.gz', mask)
    for phase, value in [('ncct', 50), ('arterial', 100), ('venous', 80)]:
        vol = source.copy()
        vol[mask == 1] = value
        save(phase + '.nii.gz', vol)
    hashes = {p.name: sha(p) for p in folder.iterdir()}
    producer = tmp_path / 'producer.json'
    producer.write_text(json.dumps({'source': str(source_path), 'source_sha256': sha(source_path),
                                   'masks': {'liver': {'path': str(host)}}}))
    candidate = {'pair_id': 'a', 'source': str(source_path), 'source_sha256': sha(source_path),
                 'host_producer': str(producer), 'host_producer_sha256': sha(producer)}
    entry = {'candidate': candidate, 'pair_id': 'a', 'type': 'hcc', 'folder': 'a__hcc',
             'hashes': hashes, 'voxels': 64, 'volume_cc': 0.064,
             'means_hu': {'ncct': 50, 'arterial': 100, 'venous': 80}}
    class Crop:
        affine = np.eye(4)
        def __getitem__(self, key):
            return source / 2000
    dataset = [{'ncct': Crop()}]
    assert verify_one(tmp_path, entry, dataset, {'a': 0})['voxels'] == 64
    vol = np.full(source.shape, 50, dtype=np.float32)
    vol[mask == 1] = 100
    vol[0, 0, 0] = 51
    save('arterial.nii.gz', vol)
    entry['hashes']['arterial.nii.gz'] = sha(folder / 'arterial.nii.gz')
    with pytest.raises(ValueError, match='Outside-lesion'):
        verify_one(tmp_path, entry, dataset, {'a': 0})
    source_path.write_bytes(b'changed')
    with pytest.raises(ValueError, match='Changed or inconsistent source'):
        verify_one(tmp_path, entry, dataset, {'a': 0})


def test_host_producer_rejects_changed_weights_and_mask(tmp_path):
    from project10.kinetics.produce_host_masks import validate_producer, sha as digest
    from project10.kinetics import produce_host_masks
    files = {}
    for name in ('source', 'checkpoint_final.pth', 'software.py', 'liver.nii.gz', 'pancreas.nii.gz'):
        path = tmp_path / name
        path.write_bytes(name.encode())
        files[name] = str(path)
    overlay = tmp_path / 'overlay'
    overlay.mkdir()
    overlay_file = overlay / 'dependency.py'
    overlay_file.write_bytes(b'dependency')
    record = {'format': 'totalsegmentator-native-binary-v1', 'task': 'total', 'fast': True,
              'producer_script_sha256': digest(produce_host_masks.__file__),
              'source': files['source'], 'source_sha256': digest(files['source']),
              'weights': {files['checkpoint_final.pth']: digest(files['checkpoint_final.pth'])},
              'software_files': {files['software.py']: digest(files['software.py'])},
              'overlay': str(overlay), 'overlay_files': {str(overlay_file): digest(overlay_file)},
              'masks': {organ: {'path': files[organ + '.nii.gz'], 'sha256': digest(files[organ + '.nii.gz'])}
                        for organ in ('liver', 'pancreas')},
              'command': ['TotalSegmentator', '-i', files['source'], '-o', str(tmp_path),
                          '--fast', '--task', 'total', '--device', 'gpu']}
    validate_producer(record)
    (tmp_path / 'checkpoint_final.pth').write_bytes(b'changed')
    with pytest.raises(ValueError, match='software or weights changed'):
        validate_producer(record)


def test_pinned_ellipsoid_ignores_optional_backend(monkeypatch):
    from project10.kinetics import multiphase_tumor_kinetics as kinetics
    monkeypatch.setattr(kinetics, '_make_tumor_geometry', lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError()))
    host = np.ones((32, 32, 32), dtype=bool)
    one = kinetics.MultiPhaseTumorAugment(seed=5, size='small', geometry_backend='ellipsoid').sample_geometry(host).geo_mask
    two = kinetics.MultiPhaseTumorAugment(seed=5, size='small', geometry_backend='ellipsoid').sample_geometry(host).geo_mask
    assert one.any() and np.array_equal(one, two)
