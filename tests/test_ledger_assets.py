import hashlib

import pytest

from code.project10.training.ledger_assets import build_assets, image_evidence

np = pytest.importorskip('numpy')
nib = pytest.importorskip('nibabel')


def _save(path, data, affine=None):
    nib.save(nib.Nifti1Image(np.asarray(data, dtype=np.uint8),
                             np.eye(4) if affine is None else affine), str(path))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_asset_content_geometry_and_direct_reference_binding(tmp_path):
    ct_hash = _save(tmp_path / 'ct.nii.gz', np.ones((2, 2, 2)))
    mask_hash = _save(tmp_path / 'mask.nii.gz', [[[0, 1], [1, 2]], [[0, 0], [0, 0]]])
    weight_hash = hashlib.sha256(b'weights').hexdigest()
    (tmp_path / 'weights').write_bytes(b'weights')
    item = {'id': 'a', 'pair_id': 'p', 'path': 'mask.nii.gz', 'ct_path': 'ct.nii.gz',
            'expected_sha256': mask_hash, 'expected_ct_sha256': ct_hash,
            'producer': 'model', 'version': '1', 'task': 'gi',
            'label_dictionary': {'1': 'stomach'},
            'weights': {'path': 'weights', 'expected_sha256': weight_hash},
            'trusted': True, 'annotation_status': 'direct'}
    masks, refs, aggregate = build_assets({'masks': [item], 'references': [item]}, tmp_path,
                                           [{'pair_id': 'p', 'source_sha256': ct_hash}])
    assert masks[0]['image']['voxel_counts'] == {'0': 5, '1': 2, '2': 1}
    assert masks[0]['image']['support_voxels'] == 3
    assert masks[0]['weights']['hash_status'] == 'match'
    assert refs[0]['identity_binding'] == 'match'
    assert refs[0]['alignment'] == 'aligned'
    assert refs[0]['reference_status'] == 'trusted_direct'
    assert aggregate['trusted_direct_references'] == 1
    _save(tmp_path / 'mask.nii.gz', np.ones((2, 2, 2)))
    _, refs, aggregate = build_assets({'references': [item]}, tmp_path,
                                      [{'pair_id': 'p', 'source_sha256': ct_hash}])
    assert refs[0]['hash_status'] == 'mismatch'
    assert refs[0]['reference_status'] == 'unknown'
    assert aggregate['hash_mismatches'] == 1


def test_unknown_propagated_and_geometry_mismatch(tmp_path):
    ct_hash = _save(tmp_path / 'ct.nii.gz', np.ones((2, 2, 2)))
    affine = np.eye(4)
    affine[0, 3] = 4
    mask_hash = _save(tmp_path / 'mask.nii.gz', np.ones((2, 2, 2)), affine)
    item = {'pair_id': 'p', 'path': 'mask.nii.gz', 'ct_path': 'ct.nii.gz',
            'expected_sha256': mask_hash, 'trusted': True, 'annotation_status': 'direct'}
    _, refs, _ = build_assets({'references': [item]}, tmp_path,
                               [{'pair_id': 'p', 'source_sha256': ct_hash}])
    assert refs[0]['alignment'] == 'mismatch'
    assert refs[0]['reference_status'] == 'unknown'
    item['annotation_status'] = 'propagated'
    _, refs, _ = build_assets({'references': [item, {'path': 'missing'}]}, tmp_path, [])
    assert refs[0]['reference_status'] == 'propagated_not_direct'
    assert refs[1]['image']['image_status'] == 'missing'
    assert refs[1]['reference_status'] == 'unknown'
    assert image_evidence(tmp_path / 'missing')['sha256'] is None
