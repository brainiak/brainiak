#!/usr/bin/env bash
# Submit exactly one bounded allocation. This script runs on della-rse.
set -euo pipefail
umask 077

suite=${1:-smoke}
case "$suite" in
    smoke) walltime=00:20:00; memory=8G; tasks=1 ;;
    notebooks) walltime=03:00:00; memory=32G; tasks=1 ;;
    unit|all) walltime=03:00:00; memory=32G; tasks=2 ;;
    *) echo "Unknown test suite: $suite" >&2; exit 2 ;;
esac
: "${BRAINIAK_TEST_ROOT:?}"
: "${GITHUB_RUN_ID:?}"
: "${GITHUB_RUN_ATTEMPT:?}"
: "${DELLA_PARTITION:?Set an approved CPU partition}"
export BRAINIAK_RUN_DIR="$BRAINIAK_TEST_ROOT/runs/$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT"
mkdir -p "$BRAINIAK_RUN_DIR/reports"

# Prevent a second runner/manual invocation from sharing the notebook cache.
exec 9>"$BRAINIAK_TEST_ROOT/run.lock"
flock -n 9 || { echo 'Another Della test run holds the lock' >&2; exit 1; }

job_name="brainiak-$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT"
submit_pid=
cleanup() {
    # Stop the waiting/submitting client before cancelling, so it cannot
    # continue submitting after this shell has handled a cancellation.
    if [[ -n "$submit_pid" ]] && kill -0 "$submit_pid" 2>/dev/null; then
        kill -TERM "$submit_pid" 2>/dev/null || true
    fi
    # Also cancels a pending job; cancellation must not leave cluster work behind.
    scancel --quiet --user="$USER" --name="$job_name" || true
    if [[ -n "$submit_pid" ]]; then
        wait "$submit_pid" 2>/dev/null || true
    fi
    if [[ -f "$BRAINIAK_RUN_DIR/reports/slurm.log" ]]; then
        tail -n 100 "$BRAINIAK_RUN_DIR/reports/slurm.log"
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

args=(--parsable --wait --job-name="$job_name" --nodes=1 --ntasks="$tasks"
      --cpus-per-task=1 --mem="$memory" --time="$walltime"
      --partition="$DELLA_PARTITION" --chdir="$GITHUB_WORKSPACE"
      --output="$BRAINIAK_RUN_DIR/reports/slurm.log"
      --error="$BRAINIAK_RUN_DIR/reports/slurm.log" --export=ALL)
if [[ -n "${DELLA_ACCOUNT:-}" ]]; then
    args+=(--account="$DELLA_ACCOUNT")
fi
# Wait asynchronously so Bash handles cancellation immediately while queued.
sbatch "${args[@]}" .github/scripts/della-test.sh "$suite" \
    > "$BRAINIAK_RUN_DIR/reports/job-id.txt" &
submit_pid=$!
wait "$submit_pid"
