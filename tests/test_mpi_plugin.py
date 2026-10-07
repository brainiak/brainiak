"""Parent fixtures must be torn down across ordinary/MPI test boundaries."""

import os
from pathlib import Path
import subprocess
import sys


def test_teardown_after_mpi_item(tmp_path):
    (tmp_path / "conftest.py").write_text('''
from tests import pytest_mpiexec_plugin as plugin

# Exercise the parent's protocol without requiring an MPI launch. Child
# execution/report replay does not touch the parent's fixture stack.
def pytest_configure(config):
    plugin.mpi_runtest = lambda item: None
''')
    (tmp_path / "test_first.py").write_text('''
import pytest
from pathlib import Path

@pytest.fixture(scope="module", autouse=True)
def resource():
    yield
    Path("finalized").touch()

def test_local():
    pass

@pytest.mark.mpiexec(n=2)
def test_mpi():
    pass
''')
    (tmp_path / "test_next.py").write_text('''
from pathlib import Path

def test_after_mpi():
    assert Path("finalized").exists()
''')
    repo = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=str(repo))
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "tests.pytest_mpiexec_plugin",
         "-q", "test_first.py", "test_next.py"],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "2 passed" in result.stdout
