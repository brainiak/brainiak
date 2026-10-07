"""Exercise SLURM submission without contacting a cluster or using scratch."""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest


SUBMIT = (Path(__file__).resolve().parents[1]
          / ".github/scripts/della-submit.sh")


@pytest.fixture
def cluster(tmp_path):
    if sys.platform != "linux":
        pytest.skip("Della launcher requires Linux and flock")
    bindir = tmp_path / "bin"
    bindir.mkdir()
    for name, body in {
        "sbatch": '''
import json, os, pathlib, sys, time
root = pathlib.Path(os.environ['BRAINIAK_TEST_ROOT'])
(root / 'submission.json').write_text(json.dumps(sys.argv[1:]))
print('12345', flush=True)
if os.environ.get('WAIT_FOR_CANCEL'):
    deadline = time.monotonic() + 10
    while not (root / 'cancel.json').exists():
        if time.monotonic() > deadline:
            sys.exit(99)
        time.sleep(0.02)
sys.exit(int(os.environ.get('BATCH_STATUS', '0')))
''',
        "scancel": '''
import json, os, pathlib, sys
root = pathlib.Path(os.environ['BRAINIAK_TEST_ROOT'])
(root / 'cancel.json').write_text(json.dumps(sys.argv[1:]))
''',
    }.items():
        executable = bindir / name
        executable.write_text(f"#!{sys.executable}\n{body}")
        executable.chmod(0o755)
    return dict(os.environ, PATH=f"{bindir}:{os.environ['PATH']}",
                BRAINIAK_TEST_ROOT=str(tmp_path), GITHUB_RUN_ID="123",
                GITHUB_RUN_ATTEMPT="2",
                GITHUB_WORKSPACE=str(SUBMIT.parents[2]),
                DELLA_PARTITION="test-cpu", USER="test-user")


@pytest.mark.parametrize("status", [0, 7])
@pytest.mark.parametrize("suite,tasks,memory,walltime", [
    ("smoke", 1, "8G", "00:20:00"),
    ("notebooks", 1, "32G", "03:00:00"),
    ("unit", 2, "32G", "03:00:00"),
    ("all", 2, "32G", "03:00:00"),
])
def test_batch_exit_status_and_limits(
        cluster, status, suite, tasks, memory, walltime):
    cluster["BATCH_STATUS"] = str(status)
    result = subprocess.run(["bash", str(SUBMIT), suite], env=cluster,
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == status, result.stderr
    root = Path(cluster["BRAINIAK_TEST_ROOT"])
    args = json.loads((root / "submission.json").read_text())
    assert "--wait" in args
    assert f"--ntasks={tasks}" in args
    assert f"--time={walltime}" in args
    assert f"--mem={memory}" in args
    assert "--partition=test-cpu" in args
    assert (root / "runs/123-2/reports/job-id.txt").read_text() == "12345\n"


def test_cancel_pending_job(cluster):
    cluster["WAIT_FOR_CANCEL"] = "1"
    root = Path(cluster["BRAINIAK_TEST_ROOT"])
    process = subprocess.Popen(["bash", str(SUBMIT), "smoke"], env=cluster,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        deadline = time.monotonic() + 5
        while not (root / "submission.json").exists():
            assert time.monotonic() < deadline, "Submission did not start"
            time.sleep(0.02)
        # A second invocation must not use the shared notebook cache.
        second = subprocess.run(["bash", str(SUBMIT), "smoke"], env=cluster,
                                capture_output=True, timeout=5)
        assert second.returncode == 1
        process.send_signal(signal.SIGTERM)
        process.communicate(timeout=5)
        assert process.returncode == 143
        cancel = json.loads((root / "cancel.json").read_text())
        assert "--name=brainiak-123-2" in cancel
        assert "--user=test-user" in cancel
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
