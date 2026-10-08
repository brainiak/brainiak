"""Regression checks for notebook discovery, isolation, and failure reports."""

from pathlib import Path
from types import SimpleNamespace

import nbformat
from nbclient.exceptions import CellExecutionError
import pytest

from tests import test_notebooks as notebooks


def test_discovery_outside_repo(tmp_path, monkeypatch):
    examples = tmp_path / "examples"
    (examples / "iem").mkdir(parents=True)
    (examples / "srm").mkdir()
    (examples / "real-time/rt-cloud/docs").mkdir(parents=True)
    (examples / "iem/.ipynb_checkpoints").mkdir()
    for name in ("iem/iem.ipynb", "srm/SRM.ipynb",
                 "iem/iem.executed.ipynb",
                 "real-time/rt-cloud/docs/dependency.ipynb",
                 "iem/.ipynb_checkpoints/iem-checkpoint.ipynb"):
        (examples / name).touch()
    monkeypatch.setattr(notebooks, "EXAMPLES", examples)
    monkeypatch.chdir(tmp_path)
    cases = list(notebooks.notebook_cases())
    assert [case.id for case in cases] == ["iem/iem.ipynb", "srm/SRM.ipynb"]
    assert all(not case.marks for case in cases)
    assert all(Path(case.values[0]).is_absolute() for case in cases)


@pytest.mark.parametrize("fail", [False, True])
def test_kernel_workdir_and_saved_output(tmp_path, monkeypatch, fail):
    source = tmp_path / "source"
    example = source / "example"
    example.mkdir(parents=True)
    path = example / "example.ipynb"
    (example / "fixture.txt").write_text("fixture")
    code = (
        "from pathlib import Path\n"
        "assert Path('fixture.txt').read_text() == 'fixture'\n"
        "Path('generated.txt').write_text('result')\n"
        + ("raise ValueError('expected failure')" if fail else "print('ok')")
    )
    nb = nbformat.v4.new_notebook(
        cells=[nbformat.v4.new_code_cell(code), nbformat.v4.new_code_cell(
            "print('fresh')", execution_count=42,
            outputs=[nbformat.v4.new_output(
                "stream", name="stdout", text="stale output")])],
        metadata={"kernelspec": {
            "name": "nonexistent-contributor-kernel",
            "display_name": "Old local kernel", "language": "python",
        }},
    )
    nbformat.write(nb, path)
    original = path.read_bytes()
    workdir = tmp_path / "work"
    options = {"--notebook-workdir": str(workdir), "--notebook-timeout": 30}
    request = SimpleNamespace(config=SimpleNamespace(getoption=options.get))
    monkeypatch.setattr(notebooks, "EXAMPLES", source)
    cwd = Path.cwd()
    with monkeypatch.context() as execution_patch:
        if fail:
            with pytest.raises(CellExecutionError, match="expected failure"):
                notebooks.test_notebook(path, request, execution_patch)
        else:
            notebooks.test_notebook(path, request, execution_patch)
    assert Path.cwd() == cwd
    assert path.read_bytes() == original
    assert not (example / "generated.txt").exists()
    assert (workdir / "example/generated.txt").read_text() == "result"
    executed = nbformat.read(workdir / "example/example.executed.ipynb", 4)
    assert executed.cells[0].execution_count == 1
    assert executed.cells[0].outputs[-1].output_type == (
        "error" if fail else "stream")
    if fail:
        assert executed.cells[1].execution_count is None
        assert executed.cells[1].outputs == []
    else:
        assert executed.cells[1].outputs[0].text == "fresh\n"
