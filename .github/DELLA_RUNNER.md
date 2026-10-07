# BrainIAK tests on Della

This is a proposed setup, not an installed runner. The workflow runs manually
and submits installation and tests to SLURM; della-rse only handles checkout,
submission, waiting, and uploading reports. No GPU is requested.

The previous `.github/workflows/della_notebooks.yml` was introduced by
`92793e0` (notebook testing, October 2023) and removed by `5321d4a` (November
2024). It ran on pull requests and delegated to `pr-check.sh`, which used
`salloc -t 03:00:00 -N 1 -n 16`. The replacement uses `sbatch --wait`, explicit
suite selection, bounded allocations, and `srun` for MPI unit tests.

Follow the [della-rse guide](https://github.com/PrincetonUniversity/della-rse),
its [systemd instructions](https://github.com/PrincetonUniversity/della-rse/blob/main/systemd.md),
and Princeton's [SLURM guidance](https://researchcomputing.princeton.edu/support/knowledge-base/slurm).

## Read-only inspection on October 7, 2026

SSH works with `ssh -o BatchMode=no della-rse`. The host runs RHEL 9.8.
`gcc/11 openmpi/gcc/4.1.6` loads successfully; the `cpu` partition is up and
`cses` is among dmturner's allocation accounts. Open MPI uses external PMIx,
SLURM provides `pmix_v3`, and `MpiDefault` is unset. The MPI wrapper therefore
specifies `--mpi=pmix`. These checks did not launch an MPI job.

The scratch root already exists and contains an old runner named `della8`,
configured for `brainiak/brainiak`, under `actions-runner/`. No Runner.Listener
process or GitHub runner user service was found. Leave this installation alone
when provisioning the new runner. The repository runner API returned no
currently registered runners, so its saved registration appears stale.
The old `brainiak-example-data/` holds about 16 GiB. Non-smoke runs link known
input files from that cache instead of downloading them again. Source scripts
and notebooks are refreshed separately. At inspection the scratch filesystem
reported 98% usage, so retain this reuse and check capacity before large runs.

`~/.local/bin/uv` exists (0.12.10) but is absent from the noninteractive PATH;
the proposed service adds it explicitly. `/etc/profile.d/modules.sh` exists.
User lingering is **disabled**, and `user@121609.service` delegates only
`memory pids`, not `cpu`. An administrator must enable CPU delegation and
lingering before activation. The service checks controller availability before
starting, rather than silently running without its CPU limit. Nothing was
created, installed, submitted, or changed on Della during this inspection.

## Storage and resources

All work and generated test data belong under
`/scratch/gpfs/CSES/dmturner/brainiak_tests/`:

| Path | Contents |
| --- | --- |
| `_work/` | Actions checkout, builds, and runner temporary files |
| `runs/<run-id>-<attempt>/` | SLURM log/job ID, pytest reports, temporary and Jupyter files |
| `notebooks/` | Copied notebooks, reusable datasets, executed notebooks |
| `brainiak-example-data/` | Existing data cache; known inputs are linked, not modified |
| `cache/`, `python/`, `venv/` | uv cache, managed Python, locked test environment |
| `tmp/` | Temporary files for the runner service |

Runner binaries and its diagnostic logs live in `~/actions-runner-brainiak`;
its work directory is on scratch. Scratch is not archival storage. A lost
cache can be recreated. GitHub retains uploaded reports for 14 days.

Only one workflow runs at a time across branches. A filesystem lock also
protects shared caches from a second launcher. There is no scheduled run or
parallel matrix. BLAS, OpenMP, and TensorFlow threads are limited to one.

| Suite | Tests | Allocation |
| --- | --- | --- |
| `smoke` (default) | Synthetic IEM notebook; no notebook downloads | 1 CPU, 8 GiB, 20 minutes |
| `notebooks` | All enabled documentation notebooks | 1 CPU, 32 GiB, 3 hours |
| `unit` | Package tests, including MPI tests | 2 CPUs, 32 GiB, 3 hours |
| `all` | Unit tests followed by enabled notebooks | 2 CPUs, 32 GiB, 3 hours total |

These are initial limits to validate, not measured Della requirements. The
Actions job timeout is 4 hours including queueing. Inspect `sacct`/jobstats after
initial runs before increasing limits. Builds happen in the same allocation;
BrainIAK is rebuilt each run to avoid stale native extensions in the reused
environment. MPI unit tests use two ranks; enabled notebooks run serially.

## Provisioning (not performed by preparing this branch)

1. Verify access and the current environment using read-only commands:

   ```bash
   ssh -o BatchMode=no della-rse
   hostname
   module avail
   sinfo -o '%P %a %l %D'
   sacctmgr -nP show assoc where user="$USER" format=Cluster,Account,Partition,QOS
   systemctl --user show -p ControlGroup
   ```

   Select a GCC-compatible compiler and MPI module pair supported on current
   Della compute nodes. Do not reuse the 2023 module versions blindly. Verify
   the site's module initialization path (`/etc/profile.d/modules.sh` in the
   batch script) and `srun` MPI defaults for that MPI module. Compute nodes need
   network access to download Python packages and notebook datasets.

2. Configure a GitHub environment called `della` with these variables:

   - `DELLA_MODULES`: `gcc/11 openmpi/gcc/4.1.6`, verified above.
   - `DELLA_PARTITION`: `cpu`, verified above.
   - `DELLA_ACCOUNT`: optional SLURM allocation account, e.g. `cses`.

   Limit environment deployment branches to trusted branches, initially
   `master`. Configure required reviewers if maintainers want a per-run gate.
   A manual dispatch tests the selected branch's exact workflow commit; there
   is no arbitrary checkout-ref input. The workflow must reach the default
   branch before it appears in the Actions manual-run UI.

3. Before registering a runner for this public repository, review
   [GitHub's self-hosted runner security guidance](https://docs.github.com/en/actions/concepts/runners/self-hosted-runners)
   and repository Actions policies. The manual trigger, labels, read-only
   token, and environment gate reduce exposure but do **not** isolate an
   account or prevent another workflow from targeting the runner. Require
   approval for outside-contributor workflows; do not approve unreviewed fork
   code onto the cluster. Where available, restrict the runner group to this
   workflow. Prefer a dedicated service account as the della-rse guide
   recommends, with only the storage/allocation access needed for tests.
   Coordinate access to the required dmturner scratch path if using one.

4. When ready to provision, create the new `_work`, `tmp`, and `cache`
   directories inside the existing scratch root with permissions appropriate
   for that account. Preserve its existing contents. Use the existing `uv` in
   `~/.local/bin`, a shared path visible on compute nodes. Install the Linux x64 GitHub
   Actions runner using the current download and checksum instructions at
   **Settings → Actions → Runners → New self-hosted runner**. Register it with
   the short-lived token from that page:

   ```bash
   cd ~/actions-runner-brainiak
   ./config.sh --url https://github.com/brainiak/brainiak \
       --name brainiak-della-rse --labels brainiak-della \
       --work /scratch/gpfs/CSES/dmturner/brainiak_tests/_work
   ```

   Enter the registration token at the prompt; do not save it in the repo.
   Install one runner only. Tools needed on the head node: Bash, Git, `uv`,
   `flock`, `sbatch`, and `scancel`. Compute nodes also need compiler/MPI
   modules, `srun`, `curl`, `wget`, and `tar`. `uv sync --locked` builds BrainIAK
   and mpi4py against that module environment with Python 3.12.
   If the compiler/MPI modules change later, stop the runner and recreate the
   venv and clear the cached mpi4py build before the next run.

5. Copy `della-runner.service` into `~/.config/systemd/user/`, then enable it
   using the guide's `systemctl --user daemon-reload` and
   `systemctl --user enable --now della-runner.service` commands. The service
   limits the local runner to 2 CPU equivalents and 4 GiB RAM. Ask the node
   administrator to confirm CPU/memory cgroup delegation and user lingering so
   the limits work and the service survives logout/reboot. Both need changes
   from the inspected configuration above. Verify the actual
   `cpu.max`/`memory.max` values in the service cgroup; unit settings alone do
   not prove enforcement. Stop the service if limits are not effective.

6. Manually dispatch **Della tests → smoke**, then inspect the reports and
   allocation accounting before trying `notebooks` or `all`. Stop/disable the
   runner with `systemctl --user disable --now della-runner.service` when no
   longer needed.

## Notebook behavior and local validation

Eleven notebooks are collected; six are enabled. Existing skips remain for
HTFA, FCMA, SRM, rt-cloud, and Matrix-normal. A green notebook job does not
claim coverage of those five notebooks. Notebook tests remain opt-in for
ordinary pytest runs.

The harness finds notebooks relative to the repository, uses the `python3`
kernel from the test environment, and runs each notebook from its directory.
An explicit work directory keeps downloaded and generated files out of the
checkout. Download scripts are run only for selected, enabled notebooks; they
reuse complete files and fail on HTTP/download errors. A failed transfer uses
a `.part` file. A failed notebook saves its partial execution beside the copied
source as `*.executed.ipynb`. The cached notebook directories must not be used
by concurrent pytest processes. Source notebooks/fixtures are refreshed each
run, while datasets and generated output remain until removed by the operator.

For local execution (using a local temp path, not Della scratch):

```bash
uv sync --locked --extra dev --extra matnormal --extra examples
# Install a local MPI runtime if one is not already available.
# On Linux, either build mpi4py against system MPI as CI does, or for local
# validation only: uv pip install mpich
.venv/bin/python -m ipykernel install --sys-prefix --name python3
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1
export CUDA_VISIBLE_DEVICES=-1
.venv/bin/python -m pytest tests/test_notebooks.py --enable_notebook_tests \
    -k iem_synthetic_RF --notebook-workdir /tmp/brainiak-notebooks
```

Omit `-k` to run all enabled notebooks, including dataset downloads. Use
`--notebook-timeout` to bound individual cells (default 3600 seconds, Della
1800). `--junitxml` now respects the requested destination. Run ordinary unit
tests with `PATH="$PWD/.venv/bin:$PATH" .venv/bin/python -m pytest tests -m 'not notebook'`.

## Cancellation and cleanup

The submission script cancels its own uniquely named job on exit, including
SIGINT/SIGTERM while queued. `sbatch --wait` propagates test failure to Actions.
After a runner crash or forced kill, inspect
`runs/<run-id>-<attempt>/reports/job-id.txt` and `squeue --me`; if still present,
use `scancel <job-id>`. The SLURM wall-time limit remains in force independently
of Actions. Do not cancel unrelated jobs.

Periodically inspect scratch usage with `du -sh` and, with the runner stopped
and no remaining allocation, remove old `runs/` directories after retaining
needed reports. Keep `notebooks/` datasets for reuse; remove that directory to
force a clean notebook run. No workflow automatically deletes other runs or
scratch contents.

## Local validation on October 7, 2026

Validated with Python 3.12, the locked dev/matnormal/examples dependencies,
MPICH from the local `mpich` wheel, and one thread per numerical library:

- Full unit run: **206 passed**, 11 notebook cases deselected. This exposed
  and then verified the fix for the MPI plugin's parent fixture teardown.
- Final focused regression run: **13 passed**, including all four suite
  resource profiles, failure propagation, cancellation while queued, cache
  locking, portable notebook kernels, and clean failure artifacts. This run
  includes the additional resource-profile cases added after the full run.
- All **six enabled notebooks passed**, combining the broad run with
  individual reruns. Five existing notebook skips remain as listed above.

| Notebook | Successful execution time (approximately) |
| --- | --- |
| Synthetic IEM | 6 seconds |
| IEM with experimental data | 29 seconds |
| fMRI simulation | 4 minutes 35 seconds |
| ISC | 4 minutes 12 seconds |
| BRSA | 16 minutes |
| Event segmentation | 14 minutes 27 seconds |

The first broad run used a 300-second per-cell limit, which was too short for
BRSA and event segmentation; both passed with the workflow's 1800-second
limit. ISC's slow public download was stopped and the existing Della archive
was copied locally for its successful rerun. The existing fMRI NIfTI file was
also copied locally, avoiding its much larger archive. These were read-only
transfers, not remote test runs.

`actionlint`, ShellCheck, flake8, mypy, reStructuredText lint, notebook-format
validation, and `git diff --check` passed. Offline checks also verified data
cache reuse, archive extraction, and download failure propagation. No workflow
was dispatched, no runner was registered or started, and no SLURM job was
submitted. Open MPI/PMIx execution and actual service limits still require the
initial Della smoke run after the administrator changes.
