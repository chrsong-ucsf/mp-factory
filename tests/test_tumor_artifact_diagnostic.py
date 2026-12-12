import nibabel as nib
import numpy as np
import pytest

from code.project10.evaluation import diagnose_tumor_artifacts as diag
from code.project10.kinetics.generate_multiphase_tumors import reject_existing_outputs


def test_reports_independent_failures_and_passing_checks(tmp_path, monkeypatch):
    mask = np.zeros((4, 4, 4), dtype=np.uint8)
    mask[1:3, 1:3, 1:3] = 1
    row = dict(Pair_ID='a--b', Subject_ID='a', Tumor_Type='hcc', Organ='liver',
               Mask_File='a--b_hcc_mask.nii.gz', Tumor_Voxels='9', Tumor_Volume_cc='0.009',
               Ncct_Mean_HU='60', Arterial_Mean_HU='100', Venous_Mean_HU='80')
    nib.save(nib.Nifti1Image(mask, np.eye(4)), tmp_path / row['Mask_File'])
    for phase, value in [('ncct', 60), ('arterial', 101), ('venous', 83)]:
        nib.save(nib.Nifti1Image(mask * value, np.eye(4)), tmp_path / f'a--b_hcc_{phase}.nii.gz')
    host_path = tmp_path / 'host.nii.gz'
    host_path.write_bytes(b'host')
    host = np.ones_like(mask, dtype=bool)
    host[1, 1, 1] = False
    monkeypatch.setattr(diag, 'find_and_extract_host_parenchyma', lambda *args: (host, str(host_path)))
    result = diag.inspect(row, tmp_path, [tmp_path])
    assert result['checks']['identity'] and result['checks']['binary_nonempty']
    assert not result['checks']['voxel_count'] and not result['checks']['physical_volume']
    assert result['checks']['host_available'] and not result['checks']['containment']
    assert result['outside_host_voxels'] == 1
    assert result['checks']['arterial_geometry'] and result['checks']['arterial_intensity']
    assert not result['checks']['venous_intensity']


def test_generator_refuses_to_replace_prior_mask_or_worker_manifest(tmp_path):
    inputs = [tmp_path / 'case.nii.gz']
    reject_existing_outputs(inputs, tmp_path, ['hcc'], ['ncct', 'venous'], 0)
    existing = tmp_path / 'case_hcc_venous.nii.gz'
    existing.write_bytes(b'original')
    with pytest.raises(FileExistsError):
        reject_existing_outputs(inputs, tmp_path, ['hcc'], ['ncct', 'venous'], 0)
    assert existing.read_bytes() == b'original'
    existing.unlink()
    (tmp_path / 'tumor_manifest_worker_0.csv').write_text('original')
    with pytest.raises(FileExistsError):
        reject_existing_outputs(inputs, tmp_path, ['hcc'], ['ncct', 'venous'], 0)

