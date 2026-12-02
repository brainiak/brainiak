"""Exercise the direct Della launcher locally, without datasets or SSH."""

import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time

import pytest


LAUNCHER = (Path(__file__).resolve().parents[1]
            / ".github/scripts/della-run.py")
MPI_WRAPPER = LAUNCHER.with_name("della-mpiexec.sh")
pytestmark = pytest.mark.skipif(sys.platform != "linux",
                                reason="Della launcher uses Linux /proc")


@pytest.fixture
def runner(tmp_path):
    launcher = tmp_path / "della-run.py"
    launcher.write_text(LAUNCHER.read_text())
    script = tmp_path / "della-test.sh"
    script.write_text(f"exec {shlex.quote(sys.executable)} "
                      f"{shlex.quote(str(tmp_path / 'child.py'))}\n")
    (tmp_path / "child.py").write_text('''
import json, os, pathlib, resource, sys
root = pathlib.Path(os.environ['BRAINIAK_TEST_ROOT'])
(root / 'child.json').write_text(json.dumps({
    'cpus': sorted(os.sched_getaffinity(0)),
    'count': os.environ['BRAINIAK_TEST_CPUS'],
    'nice': os.nice(0),
    'core_limit': resource.getrlimit(resource.RLIMIT_CORE),
}))
sys.exit(int(os.environ.get('TEST_STATUS', '0')))
''')
    env = dict(os.environ, BRAINIAK_TEST_ROOT=str(tmp_path),
               GITHUB_RUN_ID="123", GITHUB_RUN_ATTEMPT="2", DELLA_CPUS="")
    return launcher, env


@pytest.mark.parametrize("status", [0, 7])
@pytest.mark.parametrize("suite,count,gib,seconds", [
    ("smoke", 1, 8, 1200),
    ("notebooks", 2, 32, 10800),
    ("unit", 2, 32, 10800),
    ("all", 2, 32, 10800),
])
def test_exit_status_and_limits(runner, status, suite, count, gib, seconds):
    launcher, env = runner
    if len(os.sched_getaffinity(0)) < count:
        pytest.skip("Not enough local CPUs for this profile")
    env["TEST_STATUS"] = str(status)
    result = subprocess.run([sys.executable, str(launcher), suite], env=env,
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == status, result.stderr
    root = launcher.parent
    child = json.loads((root / "child.json").read_text())
    limits = json.loads((root / "runs/123-2/reports/limits.json").read_text())
    assert child["cpus"] == limits["cpus"]
    assert len(child["cpus"]) == count
    assert child["count"] == str(count)
    assert child["nice"] >= 10
    assert child["core_limit"] == [0, 0]
    assert limits["rss_budget_gib"] == gib
    assert limits["wall_seconds"] == seconds


def wait_for_file(path, process):
    deadline = time.monotonic() + 5
    while not path.exists():
        assert process.poll() is None, process.communicate()
        assert time.monotonic() < deadline, f"Child did not create {path}"
        time.sleep(0.02)


def test_cancel_reaps_detached_kernel_and_releases_lock(runner):
    launcher, env = runner
    root = launcher.parent
    # Orphan a detached kernel that ignores SIGTERM to exercise SIGKILL.
    kernel = ("import os, pathlib, signal, time; "
              "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
              f"pathlib.Path({str(root / 'kernel.pid')!r})"
              ".write_text(str(os.getpid())); time.sleep(60)")
    spawner = ("import subprocess, sys; "
               f"subprocess.Popen([sys.executable, '-c', {kernel!r}], "
               "start_new_session=True)")
    (root / "child.py").write_text(
        "import subprocess, sys, time\n"
        f"subprocess.run([sys.executable, '-c', {spawner!r}], check=True)\n"
        "time.sleep(60)\n")
    process = subprocess.Popen([sys.executable, str(launcher), "smoke"],
                               env=env, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE)
    kernel_pid = None
    try:
        wait_for_file(root / "kernel.pid", process)
        kernel_pid = int((root / "kernel.pid").read_text())
        second = subprocess.run([sys.executable, str(launcher), "smoke"],
                                env=env, capture_output=True, timeout=5)
        assert second.returncode == 1
        assert b"holds the lock" in second.stderr
        process.send_signal(signal.SIGTERM)
        process.communicate(timeout=8)
        assert process.returncode == 143
        assert not Path(f"/proc/{kernel_pid}").exists()
        (root / "child.py").write_text("pass\n")
        retry = subprocess.run([sys.executable, str(launcher), "smoke"],
                               env=env, capture_output=True, timeout=5)
        assert retry.returncode == 0, retry.stderr
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
        if kernel_pid and Path(f"/proc/{kernel_pid}").exists():
            os.kill(kernel_pid, signal.SIGKILL)


@pytest.mark.parametrize("memory_bytes,wall_seconds,status", [
    (1024**3, 2, 124),
    (16 * 1024**2, 10, 137),
])
def test_timeout_and_memory_guard(
        tmp_path, memory_bytes, wall_seconds, status):
    child = ("import os, pathlib, time; "
             "data = bytearray(32 * 1024**2); "
             f"pathlib.Path({str(tmp_path / 'pid')!r})"
             ".write_text(str(os.getpid())); time.sleep(60)")
    command = [sys.executable, "-c", child]
    supervisor = (
        "import os, runpy; "
        f"run = runpy.run_path({str(LAUNCHER)!r}); "
        f"raise SystemExit(run['supervise']({command!r}, "
        "cpus=[min(os.sched_getaffinity(0))], "
        f"memory_bytes={memory_bytes}, wall_seconds={wall_seconds}, "
        "env=os.environ))")
    result = subprocess.run([sys.executable, "-c", supervisor],
                            capture_output=True, text=True, timeout=8)
    assert result.returncode == status, result.stderr
    pid = int((tmp_path / "pid").read_text())
    assert not Path(f"/proc/{pid}").exists()


def test_explicit_cpu_selection(runner):
    launcher, env = runner
    selected = max(os.sched_getaffinity(0))
    env["DELLA_CPUS"] = str(selected)
    result = subprocess.run([sys.executable, str(launcher), "smoke"],
                            env=env, capture_output=True, timeout=5)
    assert result.returncode == 0, result.stderr
    child = json.loads((launcher.parent / "child.json").read_text())
    assert child["cpus"] == [selected]
    for invalid in (str(selected + 1), "not-a-cpu"):
        env["DELLA_CPUS"] = invalid
        result = subprocess.run([sys.executable, str(launcher), "smoke"],
                                env=env, capture_output=True, timeout=5)
        assert result.returncode == 2


def test_mpi_stays_local_and_rejects_excess_ranks(tmp_path):
    fake_mpi = tmp_path / "mpiexec"
    fake_mpi.write_text(f"#!{sys.executable}\n"
                        "import json, sys\n"
                        "print(json.dumps(sys.argv[1:]))\n")
    fake_mpi.chmod(0o755)
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}",
               BRAINIAK_TEST_CPUS="2")
    result = subprocess.run(["bash", str(MPI_WRAPPER), "-n", "2", "python"],
                            env=env, capture_output=True, text=True, timeout=5)
    assert result.returncode == 0, result.stderr
    args = json.loads(result.stdout)
    assert args[args.index("--host") + 1] == "localhost:2"
    assert args[args.index("--bind-to") + 1] == "none"
    assert args[-3:] == ["-n", "2", "python"]
    for count in ("3", "64", ""):
        result = subprocess.run(["bash", str(MPI_WRAPPER), "-n", count],
                                env=env, capture_output=True, timeout=5)
        assert result.returncode == 2
