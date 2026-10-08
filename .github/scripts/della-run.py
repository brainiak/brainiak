#!/usr/bin/env python3
"""Supervise one local Della test run using only Python's standard library.

CPU affinity is inherited by builds, MPI ranks and notebook kernels. Aggregate
RSS is sampled, so the memory budget is a termination threshold, not a cgroup
hard limit. Linux subreaping lets cleanup find orphaned notebook kernels,
including those that create their own sessions.
"""

import argparse
import ctypes
import fcntl
import json
import logging
import os
from pathlib import Path
import resource
import signal
import subprocess
import time


# CPUs, RSS budget in GiB, wall time in seconds (including installation).
PROFILES = {
    "smoke": (1, 8, 20 * 60),
    "notebooks": (1, 32, 3 * 60 * 60),
    "unit": (2, 32, 3 * 60 * 60),
    "all": (2, 32, 3 * 60 * 60),
}
LOG = logging.getLogger("della-run")


def descendants(parent):
    """Find descendants, including children launched from worker threads."""
    found = set()
    pending = [parent]
    while pending:
        pid = pending.pop()
        for children in Path(f"/proc/{pid}/task").glob("*/children"):
            try:
                pids = {int(value) for value in children.read_text().split()}
            except (FileNotFoundError, ProcessLookupError):
                continue
            pending.extend(pids - found)
            found.update(pids)
    return found


def send(pid, signum):
    try:
        os.kill(pid, signum)
    except ProcessLookupError:
        pass


def cleanup():
    """Terminate our descendants, including kernels in separate sessions."""
    parent = os.getpid()
    pids = descendants(parent)
    for pid in pids:
        send(pid, signal.SIGTERM)
    deadline = time.monotonic() + 2
    while descendants(parent) and time.monotonic() < deadline:
        # Reap adopted children, including any command already waited by Popen.
        try:
            while os.waitpid(-1, os.WNOHANG)[0]:
                pass
        except ChildProcessError:
            return
        time.sleep(0.05)
    # Stop parents before the final scan so they cannot spawn more children.
    stopped = set()
    while True:
        remaining = descendants(parent) - stopped
        if not remaining:
            break
        for pid in remaining:
            send(pid, signal.SIGSTOP)
        stopped.update(remaining)
    for pid in stopped:
        send(pid, signal.SIGKILL)
    deadline = time.monotonic() + 1
    while time.monotonic() < deadline:
        try:
            if not os.waitpid(-1, os.WNOHANG)[0]:
                time.sleep(0.05)
        except ChildProcessError:
            break


def supervise(command, *, cpus, memory_bytes, wall_seconds, env):
    """Return the command status, 124 for timeout, or 137 for excess RSS."""
    # PR_SET_CHILD_SUBREAPER: detached descendants reparent here, not to init.
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(36, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "Cannot enable child subreaping")
    os.sched_setaffinity(0, cpus)
    os.nice(10)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    interrupted = 0

    def stop(signum, _frame):
        nonlocal interrupted
        interrupted = 128 + signum

    for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(signum, stop)
    deadline = time.monotonic() + wall_seconds
    peak_rss = 0
    page_size = os.sysconf("SC_PAGE_SIZE")
    try:
        process = subprocess.Popen(command, env=env, start_new_session=True)
        while True:
            if interrupted:
                return interrupted
            status = process.poll()
            if status is not None:
                return status if status >= 0 else 128 - status
            if time.monotonic() >= deadline:
                LOG.error("Wall time limit exceeded")
                return 124
            rss = 0
            for pid in descendants(os.getpid()):
                try:
                    rss += int(Path(f"/proc/{pid}/statm").read_text()
                               .split()[1]) * page_size
                except (FileNotFoundError, ProcessLookupError):
                    continue
            peak_rss = max(peak_rss, rss)
            if rss > memory_bytes:
                LOG.error("Memory budget exceeded: %.2f GiB", rss / 2**30)
                return 137
            time.sleep(0.25)
    finally:
        cleanup()
        LOG.info("Peak sampled aggregate RSS: %.2f GiB", peak_rss / 2**30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=PROFILES, nargs="?", default="smoke")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="%(levelname)s: %(message)s")
    root = Path(os.environ["BRAINIAK_TEST_ROOT"]).resolve(strict=True)
    run_id = os.environ["GITHUB_RUN_ID"]
    attempt = os.environ["GITHUB_RUN_ATTEMPT"]
    if not run_id.isdecimal() or not attempt.isdecimal():
        parser.error("Run ID and attempt must be numeric")
    count, gib, seconds = PROFILES[args.suite]
    available = os.sched_getaffinity(0)
    requested = os.environ.get("DELLA_CPUS", "")
    try:
        candidates = ({int(cpu) for cpu in requested.split(",")} if requested
                      else available)
    except ValueError:
        parser.error("DELLA_CPUS must be comma-separated numeric CPU IDs")
    if not candidates <= available or len(candidates) < count:
        parser.error("DELLA_CPUS must provide enough CPUs in current affinity")
    cpus = sorted(candidates)[:count]

    # Acquire before creating reports or touching the shared environment/cache.
    with (root / "run.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            LOG.error("Another Della test run holds the lock")
            return 1
        run_dir = root / "runs" / f"{run_id}-{attempt}"
        reports = run_dir / "reports"
        reports.mkdir(parents=True, exist_ok=True)
        logging.getLogger().addHandler(
            logging.FileHandler(reports / "run.log"))
        (reports / "limits.json").write_text(json.dumps({
            "suite": args.suite, "cpus": cpus,
            "rss_budget_gib": gib, "wall_seconds": seconds,
        }, indent=2) + "\n")
        env = dict(os.environ, BRAINIAK_RUN_DIR=str(run_dir),
                   BRAINIAK_TEST_CPUS=str(count))
        script = Path(__file__).with_name("della-test.sh")
        LOG.info("Running %s on CPUs %s; RSS budget %s GiB; timeout %ss",
                 args.suite, cpus, gib, seconds)
        result = supervise(["bash", str(script), args.suite], cpus=cpus,
                           memory_bytes=gib * 2**30, wall_seconds=seconds,
                           env=env)
        LOG.info("Test command exit status: %s", result)
        return result


if __name__ == "__main__":
    os.umask(0o077)
    raise SystemExit(main())
