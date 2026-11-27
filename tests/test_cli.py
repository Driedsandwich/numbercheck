import json

from numbercheck.cli import main


def test_cli_check_json(capsys):
    assert main(["check", "In 2020, life expectancy in Japan was 84.6 years.", "--method", "tfidf"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out[0]["status"] == "consistent" and out[0]["indicator_id"] == "SP.DYN.LE00.IN"


def test_cli_check_no_claim(capsys):
    main(["check", "Japan is an island country.", "--method", "tfidf"])
    assert json.loads(capsys.readouterr().out)[0]["status"] == "unknown"


def test_cli_find(capsys):
    main(["find", "unemployment rate", "--method", "tfidf", "-k", "2"])
    out = json.loads(capsys.readouterr().out)
    assert len(out) == 2 and out[0]["indicator_id"] == "SL.UEM.TOTL.ZS"
