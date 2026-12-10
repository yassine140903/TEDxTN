"""Tests for src.notebook_tools and for the safety flags of the notebooks. No torch needed."""

import json
from pathlib import Path

import pytest

from src import notebook_tools as nt

REPO = Path(__file__).resolve().parent.parent
NOTEBOOKS = ("01_Tunisian_ASR.ipynb", "02_Speech_to_Text_Translation.ipynb")


def test_code_of_finds_functions_classes_and_constants_without_docstrings():
    code, first, last = nt.code_of("src/ctc_text.py", "greedy_decode")
    assert code.startswith("def greedy_decode(") and '"""' not in code and code.rstrip().endswith("return out")
    assert (REPO / "src/ctc_text.py").read_text(encoding="utf-8").splitlines()[first - 1].startswith("def greedy_decode")
    assert last > first
    assert nt.code_of("src/whisper.py", "SpeechCollator")[0].startswith("class SpeechCollator")
    assert nt.code_of("scripts/nllb_finetune.py", "RECIPE")[0].startswith("RECIPE = {")


def test_code_of_slice_is_unindented():
    code, _, _ = nt.code_of("scripts/w2vbert_finetune.py", "main", start="# ---- vocabulary", stop="cfg = model.config")
    assert code.startswith("# ---- vocabulary") and "ctc.load_model(" in code and "cfg = model.config" not in code


def test_code_of_fails_on_an_unknown_name_or_marker():
    with pytest.raises(KeyError):
        nt.code_of("src/ctc_text.py", "nope")
    with pytest.raises(KeyError):
        nt.code_of("src/ctc_text.py", "greedy_decode", start="nope")
    with pytest.raises(KeyError):
        nt.code_of("src/ctc_text.py", "greedy_decode", stop="nope")


def test_launcher_runs_only_when_enabled(capsys):
    nt.Launcher(False)("-c", "import sys; sys.exit(3)")
    assert capsys.readouterr().out.startswith("non exécuté : python -c")
    nt.Launcher(True)("-c", "print('hello')")
    assert "hello" in capsys.readouterr().out
    with pytest.raises(RuntimeError):
        nt.Launcher(True)("-c", "import sys; sys.exit(3)")


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_notebook_flags_are_off(name):
    cells = json.loads((REPO / name).read_text(encoding="utf-8"))["cells"]
    lines = "".join("".join(c["source"]) + "\n" for c in cells if c["cell_type"] == "code").splitlines()
    for flag in ("RUN_TRAINING", "RUN_DEMO"):
        values = [line.split("=")[1].split("#")[0].strip() for line in lines if line.startswith(f"{flag} =")]
        assert values == ["False"], flag
