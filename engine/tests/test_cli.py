from pathlib import Path

import pytest

from minillm.__main__ import main

MODEL = Path(__file__).parents[2] / "models" / "Qwen2.5-0.5B-Instruct"


@pytest.mark.skipif(not MODEL.exists(), reason="run `make hf-model` first")
def test_shows_likely_next_tokens(capsys):
    main(["--model", str(MODEL), "The capital of France is"])
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 5
    assert "' Paris'" in lines[0]


def test_rejects_an_empty_prompt():
    with pytest.raises(SystemExit):
        main([""])
