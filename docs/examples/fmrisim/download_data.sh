#!/usr/bin/env bash
# Reuse complete downloads and never mistake an interrupted transfer for data.
set -euo pipefail

# The notebook needs only this 63 MiB member of the multi-gigabyte archive.
if [[ -s Corr_MVPA/Participant_01_rest_run01.nii ]]; then
    exit 0
fi

download() {
    local filename=$1 url=$2
    if [[ ! -s "$filename" ]]; then
        echo "Downloading $filename"
        curl --fail --silent --show-error --location --retry 3 \
            --connect-timeout 30 --max-time 600 \
            "$url" --output "$filename.part"
        mv "$filename.part" "$filename"
    fi
}

download Corr_MVPA_archive.tar.gz \
    https://dataspace.princeton.edu/bitstream/88435/dsp01dn39x4181/2/Corr_MVPA_archive.tar.gz

if [[ ! -s Corr_MVPA/Participant_01_rest_run01.nii ]]; then
    mkdir -p Corr_MVPA
    tar -xOzf Corr_MVPA_archive.tar.gz \
        Corr_MVPA_Data_dataspace/Participant_01_rest_run01.nii \
        > Corr_MVPA/Participant_01_rest_run01.nii.part
    mv Corr_MVPA/Participant_01_rest_run01.nii.part \
        Corr_MVPA/Participant_01_rest_run01.nii
fi
