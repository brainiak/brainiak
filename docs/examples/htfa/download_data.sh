#!/usr/bin/env bash
set -euo pipefail
mkdir -p data
if [[ ! -f data/Pieman2/.extracted ]]; then
    if [[ ! -s data/pieman.zip ]]; then
        curl --fail --location --retry 3 --connect-timeout 30 --max-time 900 \
            'https://drive.usercontent.google.com/download?id=1IBA39ZZjeGS1u_DvZdiw1AZZQMS3K5q0&export=download&confirm=t' \
            --output data/pieman.zip.part
        mv data/pieman.zip.part data/pieman.zip
    fi
    python3 - <<'PY'
from zipfile import ZipFile
with ZipFile('data/pieman.zip') as archive:
    archive.extractall('data')
PY
    touch data/Pieman2/.extracted
fi
