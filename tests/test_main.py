import pytest

import main


def test_no_command_shows_the_help(capsys):
    assert main.main([]) == 0
    output = capsys.readouterr().out
    assert "regression" in output
    assert "python main.py app" in output


@pytest.mark.parametrize("typed", ["\x96\x83\x96regression", "\u200fregression", "regression"])
def test_invisible_characters_before_a_command_are_ignored(typed, tmp_path):
    figure = tmp_path / "figure.png"
    assert main.main([typed, "--save", str(figure)]) == 0
    assert figure.exists()


def test_unknown_command_is_still_an_error():
    with pytest.raises(SystemExit):
        main.main(["unknown"])
