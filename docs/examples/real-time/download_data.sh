#!/usr/bin/env bash
# Fetch a reproducible rt-cloud checkout for this standalone tutorial.
set -euo pipefail
if [[ -n "${RTCLOUD_PATH:-}" ]]; then
    test -f "$RTCLOUD_PATH/rtCommon/projectServer.py"
    exit
fi
revision=00762e7d19dd34ad4df8d1172364f0ad2c1c0dbf
if [[ -d rt-cloud ]]; then
    if [[ -f rt-cloud/.brainiak-revision ]] && \
        [[ $(cat rt-cloud/.brainiak-revision) == "$revision-notebook1" ]]; then
        exit
    fi
    echo 'Existing rt-cloud directory: set RTCLOUD_PATH to use your own checkout' >&2
    exit 1
fi
curl --fail --silent --show-error --location --retry 3 \
    --connect-timeout 30 --max-time 600 \
    "https://codeload.github.com/brainiak/rt-cloud/tar.gz/$revision" \
    --output rt-cloud.tar.gz.part
stage=$(mktemp -d rt-cloud.XXXXXX)
trap 'rm -rf "$stage"' EXIT
tar -xzf rt-cloud.tar.gz.part -C "$stage" --strip-components=1
# The pinned upstream demo binds HTTP on every interface and hard-codes an
# OpenNeuro cache outside the notebook directory. Adapt only this private copy
# to loopback and the notebook's storage; no analysis code is modified.
python3 - "$stage" <<'PY'
from pathlib import Path
import sys
root = Path(sys.argv[1]) / 'rtCommon'
changes = {
    'webServer.py': (
        'Web.httpServer.listen(Web.httpPort)',
        'Web.httpServer.listen(Web.httpPort, address="127.0.0.1")'),
    'bidsInterface.py': (
        'OpenNeuroCache(cachePath="/tmp/openneuro")',
        'OpenNeuroCache(cachePath=os.path.join(os.getcwd(), "openneuro-cache"))'),
}
for name, (before, after) in changes.items():
    path = root / name
    source = path.read_text()
    if source.count(before) != 1:
        raise RuntimeError(f'Unexpected rt-cloud source: {name}')
    path.write_text(source.replace(before, after))
PY
printf '%s\n' "$revision-notebook1" > "$stage/.brainiak-revision"
mv "$stage" rt-cloud
rm rt-cloud.tar.gz.part
