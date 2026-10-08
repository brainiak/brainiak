"""Create exactly N selected voxels per fold, without requiring FSL."""

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np


def make_masks(input_dir, voxel_number, output_dir, brain_mask_file):
    """Select zero-based ranks inside the brain mask, including rank zero."""
    if voxel_number < 1:
        raise ValueError("voxel_number must be positive")
    brain_mask = nib.load(brain_mask_file).get_fdata().astype(bool)
    paths = sorted(Path(input_dir).glob("*_seq.nii.gz"))
    if not paths:
        raise ValueError("No voxel selection results found")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    masks = []
    for path in paths:
        image = nib.load(path)
        ranks = image.get_fdata()
        selected = brain_mask & (ranks >= 0) & (ranks < voxel_number)
        if selected.sum() != voxel_number:
            raise ValueError(f"{path}: expected exactly {voxel_number} voxels")
        masks.append(selected.astype(np.uint8))
        prefix = path.name.removesuffix(".nii.gz")
        nib.save(nib.Nifti1Image(masks[-1], image.affine),
                 output_dir / f"{prefix}_top{voxel_number}.nii.gz")
    stacked = np.stack(masks, axis=-1)
    nib.save(nib.Nifti1Image(stacked, image.affine),
             output_dir / f"all_top{voxel_number}.nii.gz")
    nib.save(nib.Nifti1Image(stacked.mean(axis=-1), image.affine),
             output_dir / f"prop_top{voxel_number}.nii.gz")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir")
    parser.add_argument("voxel_number", type=int)
    parser.add_argument("output_dir")
    parser.add_argument("brain_mask")
    args = parser.parse_args()
    make_masks(args.input_dir, args.voxel_number, args.output_dir,
               args.brain_mask)
