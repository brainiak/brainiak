#!/usr/bin/env bash
# Reuse complete downloads and never mistake an interrupted transfer for data.
set -euo pipefail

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

download RademakerEtAl2019_WM_S05_avgTime.npz \
    https://zenodo.org/records/4950267/files/RademakerEtAl2019_WM_S05_avgTime.npz
download AL61_Bilat-V1_attnContrast.mat \
    https://zenodo.org/records/4950267/files/AL61_Bilat-V1_attnContrast.mat
