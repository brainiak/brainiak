#!/usr/bin/env bash
# pytest's MPI plugin appends -n <ranks> and the Python command.
# Keep MPI on this node and preserve the launcher's inherited CPU affinity.
set -euo pipefail
: "${BRAINIAK_TEST_CPUS:?Run through della-run.py}"
if [[ ${1:-} != -n || ! ${2:-} =~ ^[12]$ || $2 -gt $BRAINIAK_TEST_CPUS ]]; then
    echo 'Della MPI tests must request at most two local ranks' >&2
    exit 2
fi
# The verified module is Open MPI. Disable scheduler discovery and network
# transports: both ranks communicate locally, without a SLURM allocation.
exec mpiexec --host "localhost:$BRAINIAK_TEST_CPUS" --bind-to none \
    --mca ras ^slurm --mca plm isolated --mca pml ob1 --mca btl self,vader "$@"
