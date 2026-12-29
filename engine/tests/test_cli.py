import pytest

from minillm import __main__ as cli


def test_shows_likely_next_tokens(capsys, monkeypatch, model, model_dir):
    monkeypatch.setattr(cli, "load_model", lambda _: model)  # already in memory
    cli.main(["--model", str(model_dir), "The capital of France is"])
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 5
    assert "' Paris'" in lines[0]


def test_rejects_an_empty_prompt():
    with pytest.raises(SystemExit):
        cli.main([""])
