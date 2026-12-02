#!/usr/bin/env bash
# Original simulated example data, pinned to a BrainIAK Aperture revision.
set -euo pipefail
base=https://raw.githubusercontent.com/brainiak/brainiak-aperture/78f29d66db8230400ea426517dc588c05e8ba38b/notebooks/fcma
mkdir -p simulated_data sim_info
files=(simulated_data/sim_epoch_file.npy sim_info/full_mask.nii.gz
       sim_info/ROI_A_mpfc.nii.gz sim_info/ROI_B_precuenus.nii.gz)
for subject in {0..7}; do
    files+=("simulated_data/sub_${subject}_sim_dat.nii.gz")
done
for file in "${files[@]}"; do
    if [[ ! -s "$file" ]]; then
        curl --fail --location --retry 3 --connect-timeout 30 --max-time 600 \
            "$base/$file" --output "$file.part"
        mv "$file.part" "$file"
    fi
done
