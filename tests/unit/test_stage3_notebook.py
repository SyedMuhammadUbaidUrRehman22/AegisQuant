"""The Stage 3 evaluation notebook must stay valid without Jupyter installed."""

import json
from pathlib import Path
from typing import Any

NOTEBOOK = Path(__file__).resolve().parents[2] / "notebooks" / "stage_3_regime_evaluation.ipynb"


def _notebook() -> dict[str, Any]:
    payload: dict[str, Any] = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return payload


def _source(cell: dict[str, Any]) -> str:
    source = cell["source"]
    return "".join(source) if isinstance(source, list) else str(source)


def _code_cells() -> list[dict[str, Any]]:
    return [cell for cell in _notebook()["cells"] if cell["cell_type"] == "code"]


def test_notebook_is_nbformat_4_without_stored_outputs() -> None:
    notebook = _notebook()
    assert notebook["nbformat"] == 4
    assert notebook["nbformat_minor"] >= 5
    assert notebook["metadata"]["kernelspec"]["language"] == "python"
    ids = [cell["id"] for cell in notebook["cells"]]
    assert len(ids) == len(set(ids))
    assert {cell["cell_type"] for cell in notebook["cells"]} == {"markdown", "code"}
    for cell in _code_cells():
        assert cell["outputs"] == []
        assert cell["execution_count"] is None


def test_every_code_cell_compiles() -> None:
    cells = _code_cells()
    assert cells
    for number, cell in enumerate(cells, start=1):
        source = _source(cell)
        assert not any(line.lstrip().startswith(("%", "!")) for line in source.splitlines())
        compile(source, f"{NOTEBOOK.name}#code-{number}", "exec")


def test_notebook_uses_the_report_module_and_guards_plotting() -> None:
    code = "\n".join(_source(cell) for cell in _code_cells())
    assert "from regime_detection.evaluation.report import" in code
    assert "report_tables(report)" in code
    plotting = next(_source(cell) for cell in _code_cells() if "matplotlib" in _source(cell))
    assert plotting.startswith("try:\n    import matplotlib.pyplot as plt\nexcept ImportError:")
    text = "\n".join(_source(cell) for cell in _notebook()["cells"])
    assert "not labelled ground truth" in text
