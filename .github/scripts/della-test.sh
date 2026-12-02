#!/usr/bin/env bash
# Run through della-run.py to bound local builds and tests.
set -euo pipefail
umask 077
: "${BRAINIAK_TEST_CPUS:?Run through della-run.py}"
: "${BRAINIAK_TEST_ROOT:?}"
: "${BRAINIAK_RUN_DIR:?}"
: "${DELLA_MODULES:?Set compiler and MPI modules for the current Della system}"

# Noninteractive shells do not automatically initialize environment modules.
# shellcheck source=/dev/null
source /etc/profile.d/modules.sh
module purge
read -r -a modules <<< "$DELLA_MODULES"
module load "${modules[@]}"
command -v uv mpicc mpiexec
export MPICC
MPICC=$(command -v mpicc)

export TMPDIR="$BRAINIAK_RUN_DIR/tmp"
export XDG_CACHE_HOME="$BRAINIAK_TEST_ROOT/cache"
export UV_CACHE_DIR="$XDG_CACHE_HOME/uv"
export UV_PYTHON_INSTALL_DIR="$BRAINIAK_TEST_ROOT/python"
export UV_PROJECT_ENVIRONMENT="$BRAINIAK_TEST_ROOT/venv"
export UV_PYTHON=3.12
export UV_LINK_MODE=copy
export JUPYTER_CONFIG_DIR="$BRAINIAK_RUN_DIR/jupyter/config"
export JUPYTER_DATA_DIR="$BRAINIAK_RUN_DIR/jupyter/data"
export JUPYTER_RUNTIME_DIR="$BRAINIAK_RUN_DIR/jupyter/runtime"
export IPYTHONDIR="$BRAINIAK_RUN_DIR/ipython"
export MPLCONFIGDIR="$BRAINIAK_RUN_DIR/matplotlib"
export NUMBA_CACHE_DIR="$BRAINIAK_TEST_ROOT/cache/numba"
export NILEARN_DATA="$BRAINIAK_TEST_ROOT/notebooks/nilearn_data"
export CUDA_VISIBLE_DEVICES=-1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1
export CMAKE_BUILD_PARALLEL_LEVEL="$BRAINIAK_TEST_CPUS" UV_CONCURRENT_BUILDS=1
export BRAINIAK_MPIEXEC="$GITHUB_WORKSPACE/.github/scripts/della-mpiexec.sh"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$JUPYTER_RUNTIME_DIR"

uv sync --locked --extra dev --extra matnormal --extra examples \
    --no-binary-package mpi4py --reinstall-package brainiak
python="$UV_PROJECT_ENVIRONMENT/bin/python"
export PATH="$UV_PROJECT_ENVIRONMENT/bin:$PATH"
"$python" -m ipykernel install --sys-prefix --name python3
"$python" -c 'import brainiak; from mpi4py import MPI; print(brainiak.__version__); print(MPI.Get_library_version())'

suite=${1:-smoke}
status=0
if [[ "$suite" == unit || "$suite" == all ]]; then
    "$python" -m pytest -v tests -m 'not notebook' \
        --mpiexec="$GITHUB_WORKSPACE/.github/scripts/della-mpiexec.sh" \
        --basetemp="$TMPDIR/pytest-unit" \
        --junitxml="$BRAINIAK_RUN_DIR/reports/unit.xml" \
        > "$BRAINIAK_RUN_DIR/reports/unit.log" 2>&1 || status=1
fi
if [[ "$suite" == smoke || "$suite" == notebooks || "$suite" == all ]]; then
    if [[ "$suite" != smoke ]]; then
        # Reuse the existing 2025 data cache without copying gigabytes or
        # overwriting its scripts. Link only known, nonempty input files.
        for dataset in \
            eventseg/Sherlock_AG_movie.npy eventseg/Sherlock_AG_recall.npy \
            fmrisim/Corr_MVPA_archive.tar.gz \
            fmrisim/Corr_MVPA/Participant_01_rest_run01.nii \
            iem/RademakerEtAl2019_WM_S05_avgTime.npz \
            iem/AL61_Bilat-V1_attnContrast.mat \
            isc/brainiak-aperture-isc-data.tgz \
            srm/brainiak-aperture-srm-data.tgz; do
            cached="$BRAINIAK_TEST_ROOT/brainiak-example-data/$dataset"
            target="$BRAINIAK_TEST_ROOT/notebooks/$dataset"
            if [[ -s "$cached" && ! -e "$target" && ! -L "$target" ]]; then
                mkdir -p "$(dirname "$target")"
                ln -s "$cached" "$target"
            fi
        done
    fi
    selection=()
    if [[ "$suite" == smoke ]]; then
        selection=(-k iem_synthetic_RF)
    fi
    "$python" -m pytest -v tests/test_notebooks.py --enable_notebook_tests \
        "${selection[@]}" --notebook-timeout=3600 \
        --notebook-workdir="$BRAINIAK_TEST_ROOT/notebooks" \
        --basetemp="$TMPDIR/pytest-notebooks" \
        --junitxml="$BRAINIAK_RUN_DIR/reports/notebooks.xml" \
        > "$BRAINIAK_RUN_DIR/reports/notebooks.log" 2>&1 || status=1
fi
exit "$status"
