#!/usr/bin/env bash
# Backward-compatible entry point; mask construction no longer requires FSL.
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec python3 "$script_dir/make_top_voxel_mask.py" "$1" "$2" "$3" \
    "${4:-$script_dir/../sim_info/full_mask.nii.gz}"
