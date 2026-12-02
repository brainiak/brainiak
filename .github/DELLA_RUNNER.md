# BrainIAK tests on della-rse

This is a proposed setup, not an installed runner. The manual workflow builds
and runs tests directly on della-rse, which is permitted for this CI workload.
The runner runs as a systemd user service under your account. Tests use the
direct launcher's CPU affinity, timeouts, and sampled memory budgets. No SLURM
allocation or CPU-controller delegation is required. No GPU is used.

The previous `.github/workflows/della_notebooks.yml` was introduced by
`92793e0` (October 2023) and removed by `5321d4a` (November 2024). It ran on pull
requests and used `salloc -t 03:00:00 -N 1 -n 16`. This replacement uses manual
suite selection and a bounded local launcher instead.

The [della-rse guide](https://github.com/PrincetonUniversity/della-rse)
recommends systemd for automatic restart and cgroups for resource control.
This setup follows its [systemd instructions](https://github.com/PrincetonUniversity/della-rse/blob/main/systemd.md)
and provides a ready-to-copy user service in `della-runner.service`.
On December 2, 2026, a read-only SSH check confirmed `Linger=yes` for
`dmturner` on della-rse. Once the runner is installed and its user service is
enabled, it can remain available after logout and start at boot without an
open login session. Enabling lingering was an additional setup recommendation;
the Della guide does not explicitly mention it.

## Read-only inspection on October 7–8, 2026

SSH works with `ssh -o BatchMode=no della-rse`. The host runs RHEL 9.8.
`gcc/11 openmpi/gcc/4.1.6` loads successfully. System Python 3.9.25 is available.
Open MPI's local `isolated`, `self`, and `vader` components
were verified with `ompi_info` without launching MPI ranks on Della.
The launcher uses Python's standard library; tests run
with uv-managed Python 3.12. `/etc/profile.d/modules.sh` exists.
`~/.local/bin/uv` exists (0.12.10) but is absent from the noninteractive PATH;
the systemd service adds it explicitly.

The scratch root already exists and contains an old runner named `della8`,
configured for `brainiak/brainiak`, under `actions-runner/`. No Runner.Listener
process or GitHub runner user service was found. Leave this installation alone
when provisioning the new runner. The repository runner API returned no
currently registered runners, so its saved registration appears stale.
The old `brainiak-example-data/` holds about 16 GiB. Non-smoke runs link known
input files from that cache instead of downloading them again. Source scripts
and notebooks are refreshed separately. At inspection the scratch filesystem
reported 98% usage, so retain this reuse and check capacity before large runs.

At this inspection, user lingering was disabled and the user service manager
delegated only `memory pids`. The prepared service does not require
CPU-controller delegation. No remote files were created or changed, and no
remote tests were run during inspection.

## Read-only recheck on December 2, 2026

SSH with `BatchMode=no` works. The scratch root is writable by `dmturner`;
the shared filesystem reports 86% usage and about 5.8 TiB available (this is
filesystem capacity, not a user or group quota check). All seven input files
listed for cache reuse, excluding the optional fMRI archive, are present and
nonempty. The old `actions-runner/` directory remains in place.

`gcc/11 openmpi/gcc/4.1.6` still loads; Python 3.9.25 and
`~/.local/bin/uv` 0.12.10 are available. The user manager reports `Linger=yes`.
There is no installed `della-runner.service` or `actions.runner.*` user unit,
and no runner listener, worker, or test supervisor was found for this account.

The session allows 64 logical CPUs. Load averages were approximately
57/56/48 when checked, so review current load before starting the smoke test.
No remote directories were created, service settings changed, or tests run.

Before publishing the PR, the branch was updated with `master`'s dependency
security updates, and boto3 was aligned with the newer locked botocore.
All 18 focused launcher, notebook harness, example-mask, and MPI teardown
regressions passed using the isolated file layout declared by the conda test
recipe. The synthetic IEM notebook also passed locally with the updated
dependencies. The full notebook results below are from October and have not
yet been repeated with the refreshed lock or on Della.

## Storage and resources

The user service unit is installed in `~/.config/systemd/user/`, and systemd
captures service output in the user journal. Runner state, work and generated
test data belong under
`/scratch/gpfs/CSES/dmturner/brainiak_tests/`:

| Path | Contents |
| --- | --- |
| `actions-runner-brainiak/` | New runner installation, registration and diagnostic logs |
| `_work/` | Actions checkout, builds, and runner temporary files |
| `runs/<run-id>-<attempt>/` | Launcher log, resource settings, pytest reports, temporary and Jupyter files |
| `notebooks/` | Copied notebooks, reusable datasets, executed notebooks |
| `brainiak-example-data/` | Existing data cache; known inputs are linked, not modified |
| `cache/`, `python/`, `venv/` | uv cache, managed Python, locked test environment |
| `tmp/` | Temporary files for the runner |

Scratch is not archival storage. A lost cache can be recreated. GitHub retains
uploaded reports for 14 days.

Only one workflow runs at a time across branches. A filesystem lock also
protects shared caches from a second launcher. There is no scheduled run or
parallel matrix. BLAS, OpenMP, and TensorFlow threads are limited to one.
Build parallelism is limited to the selected CPU count.

| Suite | Tests | CPU affinity | RSS budget | Wall time |
| --- | --- | --- | --- | --- |
| `smoke` (default) | Synthetic IEM notebook; no notebook downloads | 1 CPU | 8 GiB | 20 minutes |
| `notebooks` | All documentation notebooks | 2 CPUs | 32 GiB | 3 hours |
| `unit` | Package tests, including MPI tests | 2 CPUs | 32 GiB | 3 hours |
| `all` | Unit tests followed by enabled notebooks | 2 CPUs | 32 GiB | 3 hours total |

The launcher sets inherited Linux CPU affinity and lowers scheduling priority
with `nice`. By default it takes the first one or two CPUs in its allowed set;
set `DELLA_CPUS` to a comma-separated pair of logical CPU IDs to select another
pair. This does not reserve those CPUs, so choose IDs with other node users in
mind. MPI uses at most two ranks on localhost, with Open MPI rebinding disabled
to preserve inherited affinity. No batch scheduler or remote MPI hosts are used.

The launcher samples the aggregate resident memory of its descendants every
250 ms and stops the run if the budget is exceeded. Shared pages may be counted
more than once, and brief overshoots are possible. This is a memory guard,
**not a kernel-enforced cgroup memory limit**. Programs can change their own
CPU affinity; these controls are intended for trusted CI code.
The launcher bounds total installation/test time independently of the Actions
job's 4-hour timeout and disables core dumps. Its limits and sampled peak RSS
are recorded in `reports/limits.json` and `reports/run.log`.

These are initial budgets to validate on Della. BrainIAK is rebuilt each run
to avoid stale native extensions in the reused environment. Enabled notebooks
run serially. Review the first runs' memory usage and timing before changing
budgets.

## Provisioning (not performed by preparing this branch)

1. Verify access, modules, and available disk space:

   ```bash
   ssh -o BatchMode=no della-rse
   hostname
   module load gcc/11 openmpi/gcc/4.1.6
   command -v python3 systemctl mpicc mpiexec
   df -h /scratch/gpfs/CSES/dmturner/brainiak_tests
   ```

2. Configure a GitHub environment called `della` with these variables:

   - `DELLA_MODULES`: `gcc/11 openmpi/gcc/4.1.6`, verified above.
   - `DELLA_CPUS`: optional comma-separated CPU IDs, e.g. `2,3`. Use at least
     two IDs to support every suite; leave empty for the default selection.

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
   code onto the node. Where available, restrict the runner group to this
   workflow. Prefer a dedicated service account as the della-rse guide
   recommends, with access to the required scratch path.

4. When ready to provision, create the new directories inside the existing
   scratch root. Preserve its existing contents:

   ```bash
   umask 077
   export BRAINIAK_TEST_ROOT=/scratch/gpfs/CSES/dmturner/brainiak_tests
   mkdir -p "$BRAINIAK_TEST_ROOT"/{actions-runner-brainiak,_work,tmp,cache}
   cd "$BRAINIAK_TEST_ROOT/actions-runner-brainiak"
   ```

   Install the Linux x64 GitHub Actions runner here using the current download
   and checksum instructions at **Settings → Actions → Runners → New
   self-hosted runner**. Register it using the short-lived token from that page:

   ```bash
   ./config.sh --url https://github.com/brainiak/brainiak \
       --name brainiak-della-rse --labels brainiak-della \
       --work /scratch/gpfs/CSES/dmturner/brainiak_tests/_work
   ```

   Enter the token at the prompt; do not save it in the repo. Install one runner
   only. Tools needed: Bash, Git, Python 3.9+, systemd, `uv`, compiler/Open MPI
   modules, `curl`, `wget`, and `tar`. `uv sync --locked` builds BrainIAK and
   mpi4py against the module environment with Python 3.12. If compiler/MPI
   modules change, stop the runner and recreate the venv and clear the cached
   mpi4py build before the next run.

5. From a checkout of this branch on della-rse, install and start the user
   service. The runner and scratch directories from step 4 must already exist:

   ```bash
   mkdir -p ~/.config/systemd/user
   cp .github/della-runner.service ~/.config/systemd/user/della-runner.service
   systemctl --user daemon-reload
   systemctl --user enable --now della-runner.service
   systemctl --user status della-runner.service
   ```

   The service sets the scratch paths, adds `~/.local/bin` to `PATH`, lowers
   scheduling priority, and restarts the listener if it exits. Resource
   controls for builds and tests remain in `della-run.py`; the service does
   not require CPU-controller delegation.

   `enable --now` starts the runner immediately and enables it for future
   user-manager starts. With lingering now enabled for this account, the user
   manager persists after logout and starts at boot. A login session no longer
   needs to remain open for the runner.

   View logs or restart the service with:

   ```bash
   journalctl --user -u della-runner.service -f
   systemctl --user restart della-runner.service
   ```

   Cancel any active workflow and let cleanup finish before restarting or
   stopping the service. Stop and disable it when no longer needed:

   ```bash
   systemctl --user disable --now della-runner.service
   ```

6. Manually dispatch **Della tests → smoke** and inspect the reports before
   trying `notebooks` or `all`. The smoke run exercises installation and an
   actual notebook kernel. The `unit` suite also validates two-rank Open MPI
   execution on the node.

## Notebook behavior and local validation

All eleven documentation notebooks are enabled. Notebook tests remain opt-in
for ordinary pytest runs. The notebook suite
includes FCMA's two-rank MPI subprocesses, so it uses two CPUs even though
notebooks execute serially and numerical-library threads are limited to one.

The harness finds notebooks relative to the repository, uses the `python3`
kernel from the test environment, and runs each notebook from its directory.
An explicit work directory keeps downloaded and generated files out of the
checkout. Download scripts are run only for selected, enabled notebooks; they
reuse complete files and fail on HTTP/download errors. A failed transfer uses
a `.part` file. A failed notebook saves its partial execution beside the copied
source as `*.executed.ipynb`. The cached notebook directories must not be used
by concurrent pytest processes. Source notebooks/fixtures are refreshed each
run, while datasets and generated output remain until removed by the operator.

FCMA downloads its original simulated data from a pinned BrainIAK Aperture
revision. Its mask generation uses nibabel and includes the highest-ranked
voxel (rank zero), without requiring FSL. MPI subprocess output is saved in
the executed notebook, and failed subprocesses fail the test.

HTFA uses the notebook's existing debug configuration (three subjects per
condition, ten factors, three local/global iterations). CI refits the model
on every run and refreshes the animations. SRM uses its original full dataset
and analysis. Their input archives are approximately 2.7 GiB and 9.3 GiB,
respectively; extraction needs additional storage. Reuse the old SRM archive
via the cache link above. The notebooks do not require a multi-rank Jupyter
kernel.

The real-time notebook downloads a pinned rt-cloud revision into its work
directory. The managed checkout binds HTTP to loopback and stores its data
cache under that directory. It needs free local ports 8889 and 12345. CI runs
all 200 synthetic DICOM volumes through the real RPC service and classifier,
without the interactive two-second pacing. Browser controls and iframe
rendering are not tested. Each run creates a fresh `simdata-*` directory;
include these directories in periodic scratch cleanup. See the
[real-time instructions](../docs/examples/real-time/README_INSTRUCTIONS.md).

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
`--notebook-timeout` to bound individual cells (3600 seconds by default and on
Della, allowing time for HTFA fitting). The launcher still bounds the entire
suite to three hours. `--junitxml` respects the requested destination. Run ordinary unit
tests with `PATH="$PWD/.venv/bin:$PATH" .venv/bin/python -m pytest tests -m 'not notebook'`.

## Cancellation and cleanup

The local launcher handles SIGINT, SIGTERM and SIGHUP. On completion,
cancellation, timeout, or excess sampled RSS it terminates its descendants,
including detached notebook kernels. Linux child subreaping keeps orphaned
kernels attached to the supervisor for cleanup; processes that ignore SIGTERM
are killed after a short grace period. Test failures propagate to Actions.

A forcibly killed supervisor cannot run cleanup. After a runner crash or
SIGKILL, inspect your remaining test processes before restarting; terminate
only processes belonging to that run. GitHub's normal orphan-process cleanup
is an additional backstop when its worker remains alive. The systemd service's
`KillMode=control-group` also cleans up all remaining workers and kernels when
the service stops, including processes in separate sessions.

Periodically inspect scratch usage with `du -sh` and, with the runner stopped
and no tests remaining, remove old `runs/` directories after retaining needed
reports. Keep `notebooks/` datasets for reuse; remove that directory to force
a clean notebook run. No workflow automatically deletes other runs or scratch
contents.

## Local validation on October 7, 2026

Validated with Python 3.12, the locked dev/matnormal/examples dependencies,
MPICH from the local `mpich` wheel, and one thread per numerical library:

- Full unit run: **206 passed**, 11 notebook cases deselected. This exposed
  and then verified the fix for the MPI plugin's parent fixture teardown.
- Earlier focused regression run: **13 passed** for the original SLURM
  launcher and notebook harness. The direct launcher is validated separately
  below.
- All **six enabled notebooks passed**, combining the broad run with
  individual reruns. Five notebook skips remained at that point.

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
submitted. These results precede the switch to direct execution on della-rse.

## Direct launcher validation on October 8, 2026

- Launcher and notebook harness regression tests: **16 passed**. They exercise
  actual inherited affinity, all four resource profiles, exit status, cache
  locking, CPU selection, timeout, memory termination, and cleanup of an
  orphaned kernel that creates its own session and ignores SIGTERM.
- Synthetic IEM notebook through the direct supervisor: **passed**, with
  approximately 0.95 GiB peak sampled aggregate RSS, restricted to one CPU.
- Two local Open MPI 4.1.8 ranks through the same supervisor and MPI wrapper:
  **passed** a collective communication check; both retained the selected
  two-CPU affinity. This used a separate temporary local environment, leaving
  the repository test environment unchanged.
- `actionlint`, ShellCheck, flake8, mypy, reStructuredText lint, and
  `git diff --check`: **passed**.
- Restored systemd user service: **passed** local `systemd-analyze --user
  verify`, substituting a local placeholder executable because the Della
  runner path does not exist on the workstation. This checks the unit without
  installing or starting a service.

No runner was installed or started on Della. The site-specific build and test
environment still needs its first smoke run, followed by `unit` to validate
the site's Open MPI 4.1.6 build.

## Previously disabled notebooks: local validation on October 8, 2026

The five remaining skips were removed after local execution with Python 3.12
and the locked dependencies. The six previously enabled notebooks retain the
October 7 results above; the entire eleven-notebook suite was not rerun as one
job for this change.

| Notebook | Validation |
| --- | --- |
| FCMA | Full notebook passed with MPICH and with Open MPI 4.1.8; the latter took about 9 minutes on two CPUs. Includes eight voxel-selection folds and 24 classification runs. |
| Matrix-normal | Three complete executions passed; the two-CPU launcher run took about 90 seconds. |
| Real-time rt-cloud | Complete 200-volume experiment passed, including RPC startup, data generation, training and classification; about 77 seconds through the launcher. |
| SRM | Full 40-subject notebook passed through the launcher in about 4 minutes 15 seconds, including archive extraction. |
| HTFA | Fresh fitting completed in 27 minutes 15 seconds. After fixing a nodes-only plotting error, the full notebook passed in about 2 minutes using that freshly fitted model, including both kinds of animation. CI always refits. |

FCMA, Matrix-normal, rt-cloud, and SRM were exercised with local Open MPI
through the direct supervisor, using two CPUs and a 32 GiB sampled RSS budget.
HTFA was exercised with local MPICH and one numerical-library thread.
Executed notebooks and datasets are under `/tmp/brainiak-notebooks/` on the
workstation. SRM's 9.3 GiB archive was copied from the existing Della cache;
this was a read-only transfer. HTFA's data was downloaded from its public
source. No remote tests were run and no remote configuration was changed.

The focused runner, notebook harness, and FCMA mask regressions passed
**17 tests**. Notebook-format validation, flake8, mypy, reStructuredText lint,
ShellCheck, actionlint, locked dependency validation, and `git diff --check`
passed. The release-note draft was checked with
`towncrier build --version=100 --draft`; `run-checks.sh` still uses an obsolete
top-level Towncrier invocation.
