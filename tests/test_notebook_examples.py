"""Regression checks for algorithms used by the documentation notebooks."""

from pathlib import Path
import runpy

import nibabel as nib
import numpy as np
import pytest


EXAMPLES = Path(__file__).resolve().parents[1] / 'docs/examples'


def test_fcma_top_voxels_include_rank_zero_and_exclude_background(tmp_path):
    make_masks = runpy.run_path(str(
        EXAMPLES / 'fcma/FCMA_script/make_top_voxel_mask.py'))['make_masks']
    affine = np.diag([2., 3., 4., 1.])
    # Background and the best voxel both contain zero in FCMA's rank image.
    mask = np.array([0, 1, 1, 1, 0, 1], dtype=np.uint8).reshape(2, 3, 1)
    mask_path = tmp_path / 'mask.nii.gz'
    nib.save(nib.Nifti1Image(mask, affine), mask_path)
    for fold, values in enumerate([[0, 0, 1, 2, 0, 3], [0, 3, 2, 1, 0, 0]]):
        ranks = np.array(values, dtype=np.int32).reshape(mask.shape)
        nib.save(nib.Nifti1Image(ranks, affine),
                 tmp_path / f'fc_no{fold}_result_seq.nii.gz')
    output = tmp_path / 'top_2'
    make_masks(tmp_path, 2, output, mask_path)
    first = nib.load(output / 'fc_no0_result_seq_top2.nii.gz')
    np.testing.assert_array_equal(
        first.get_fdata().ravel(), [0, 1, 1, 0, 0, 0])
    np.testing.assert_array_equal(first.affine, affine)
    stacked = nib.load(output / 'all_top2.nii.gz').get_fdata()
    assert stacked.shape == (2, 3, 1, 2)
    np.testing.assert_array_equal(stacked.sum(axis=(0, 1, 2)), [2, 2])
    probability = nib.load(output / 'prop_top2.nii.gz').get_fdata()
    np.testing.assert_array_equal(probability.ravel(), [0, .5, .5, .5, 0, .5])
    with pytest.raises(ValueError, match='expected exactly 5 voxels'):
        make_masks(tmp_path, 5, output, mask_path)
