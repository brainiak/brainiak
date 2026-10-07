"""Execute documentation notebooks, optionally in a separate directory."""

from pathlib import Path
import shutil
import subprocess

import nbformat
import pytest
from testbook import testbook


EXAMPLES = Path(__file__).resolve().parents[1] / "docs" / "examples"
SKIPS = {
    "htfa": "MPI notebook execution is not yet supported",
    "fcma": "MPI notebook execution is not yet supported",
    "srm": "MPI notebook execution is not yet supported",
    "real-time": "Requires a running rt-cloud server",
    "matnormal": "Matrix-normal notebook is flaky, disabled for now",
}


def notebook_cases():
    for path in sorted(EXAMPLES.rglob("*.ipynb")):
        if (".ipynb_checkpoints" in path.parts
                or path.name.endswith(".executed.ipynb")):
            continue
        relative = path.relative_to(EXAMPLES)
        reason = SKIPS.get(relative.parts[0])
        marks = [pytest.mark.skip(reason=reason)] if reason else []
        yield pytest.param(path, id=relative.as_posix(), marks=marks)


@pytest.mark.notebook
@pytest.mark.parametrize("notebook_file", list(notebook_cases()))
def test_notebook(notebook_file, request, monkeypatch):
    work_root = request.config.getoption("--notebook-workdir")
    if work_root:
        # Keep relative fixtures beside their notebook. Reusing this directory
        # also reuses downloads; callers must serialize access to it.
        workdir = (Path(work_root).resolve()
                   / notebook_file.parent.relative_to(EXAMPLES))
        if workdir != notebook_file.parent:
            shutil.copytree(notebook_file.parent, workdir, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns(
                                ".ipynb_checkpoints", "*.executed.ipynb"))
    else:
        workdir = notebook_file.parent

    monkeypatch.chdir(workdir)
    download = workdir / "download_data.sh"
    if download.exists():
        subprocess.run(["bash", str(download)], check=True, timeout=900)

    # Ignore kernelspec names saved from a contributor's local environment.
    # The runner installs python3's kernelspec in the test environment.
    notebook = nbformat.read(workdir / notebook_file.name, as_version=4)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
            cell.metadata.pop("execution", None)
    with testbook(notebook, kernel_name="python3",
                  timeout=request.config.getoption(
                      "--notebook-timeout")) as tb:
        try:
            tb.execute()
        finally:
            # Include partially executed notebooks when a cell fails.
            output = workdir / (notebook_file.stem + ".executed.ipynb")
            nbformat.write(tb.nb, output)
