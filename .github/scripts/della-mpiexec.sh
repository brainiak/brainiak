#!/usr/bin/env bash
# pytest's MPI plugin appends -n <ranks> and the Python command.
# The pytest controller runs in the batch shell, leaving allocation steps free.
set -euo pipefail
# Della's MpiDefault is unset; Open MPI 4.1.6 uses the site's PMIx v3 library.
exec srun --mpi=pmix --exclusive --cpus-per-task=1 --cpu-bind=cores "$@"
