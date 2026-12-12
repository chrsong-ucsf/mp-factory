import nibabel as nib
import numpy as np
import pytest

from code.project10.evaluation.verify_replacement_tumors import sha, verify_one


def test_independent_audit_detects_outside_change_and_input_drift(tmp_path):
    affine = np.eye(4)
    source = np.full((8, 8, 8), 50, dtype=np.float32)
    mask = np.zeros(source.shape, dtype=np.uint8)
    mask[1:5, 1:5, 1:5] = 1
    folder = tmp_path / 'a__hcc'
    folder.mkdir()
    host = tmp_path / 'host.nii.gz'
    source_path = tmp_path / 'source.nii.gz'
    nib.save(nib.Nifti1Image(np.full(source.shape, 5, dtype=np.uint8), affine), host)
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
    candidate = {'pair_id': 'a', 'source': str(source_path), 'source_sha256': sha(source_path),
                 'host_mask': str(host), 'host_sha256': sha(host)}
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
