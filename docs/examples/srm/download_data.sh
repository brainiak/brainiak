#!/usr/bin/env bash
set -euo pipefail
archive=brainiak-aperture-srm-data.tgz
if [[ ! -s "$archive" ]]; then
    curl --fail --location --retry 3 --connect-timeout 30 --max-time 3600 \
        "https://zenodo.org/records/4300825/files/$archive" --output "$archive.part"
    mv "$archive.part" "$archive"
fi
if [[ ! -f brainiak-aperture-srm-data/.extracted ]]; then
    tar -xzf "$archive"
    touch brainiak-aperture-srm-data/.extracted
fi
