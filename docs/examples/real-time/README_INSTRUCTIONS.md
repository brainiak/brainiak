# Running the real-time fMRI notebook

From a BrainIAK checkout, install the example and notebook-test dependencies:

```bash
uv sync --locked --extra dev --extra matnormal --extra examples
.venv/bin/jupyter notebook docs/examples/real-time/rtcloud_notebook.ipynb
```

The notebook runs `download_data.sh` to fetch rt-cloud revision
`00762e7d19dd34ad4df8d1172364f0ad2c1c0dbf` into a local `rt-cloud/` directory.
The script adapts that private copy to bind HTTP only to loopback and to store
its OpenNeuro cache beside the notebook. To use an existing compatible checkout,
set `RTCLOUD_PATH`; that checkout is used without modification.

The project server needs free localhost ports **8889** (HTTP) and **12345**
(RPC). Restart the notebook kernel between experiments to release its RPC
service. The final cell shuts down the web server and waits for the generator;
background generation failures are reported as notebook errors.

The notebook generates 200 synthetic DICOM volumes and trains/tests a classifier
through the real rt-cloud RPC interfaces. The synthetic DICOM files contain the
simulator's voxel array but lack scanner geometry, so the example reads them
with pydicom directly. The synthetic ROI is the union of the simulator's two
packaged masks. `dcm2niix` remains necessary for the script's real scanner-data
path, which is not exercised by this tutorial.

Each run stores its synthetic data in a fresh `simdata-*` directory beside the
notebook. Remove old directories after keeping any required results. When
running pytest with `--notebook-workdir`, all of this data and the rt-cloud
checkout stay under that work directory.

For automated execution:

```bash
.venv/bin/python -m pytest tests/test_notebooks.py --enable_notebook_tests \
    -k rtcloud --notebook-workdir /path/to/notebook-cache
```

The harness sets `BRAINIAK_NOTEBOOK_TEST=1`, which disables the two-second
real-time pacing while retaining all 200 volumes and the full classification
analysis. It checks RPC/server startup, data generation and classification;
iframe rendering and browser controls require an interactive browser.

To use those browser controls, install Node.js/npm and build rt-cloud's web
assets with `npm install` and `npm run build` in `rt-cloud/web`, following the
[rt-cloud installation guide](https://github.com/brainiak/rt-cloud#tutorial-rtcloud-installation--usage).
Then open `http://127.0.0.1:8889` and use the demonstration login (`test`/`test`).
