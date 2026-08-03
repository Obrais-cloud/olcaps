import json
from argparse import Namespace

from olcaps.cli import CapResult, ModelCaps, _host, cmd_scan


def test_model_caps_score_and_lookup() -> None:
    caps = ModelCaps(
        model="llama3.2:3b",
        caps=[
            CapResult("vision", True),
            CapResult("embeddings", False),
            CapResult("code", None),
        ],
    )

    assert caps.score == 1
    assert caps.total == 3
    assert caps.get("vision") == caps.caps[0]
    assert caps.get("missing") is None


def test_host_prefers_argument_then_environment(monkeypatch) -> None:
    monkeypatch.setenv("OLLAMA_HOST", "http://fleet.local:11434")

    assert _host(Namespace(host="http://explicit.local:11434")) == "http://explicit.local:11434"
    assert _host(Namespace(host=None)) == "http://fleet.local:11434"


def test_json_scan_does_not_include_progress_output(monkeypatch, capsys) -> None:
    result = ModelCaps(model="llama3.2:3b", caps=[CapResult("vision", True)])
    monkeypatch.setattr("olcaps.cli.scan_model", lambda *_args, **_kwargs: result)

    cmd_scan(
        Namespace(
            host="http://localhost:11434",
            model=result.model,
            caps=None,
            json=True,
        )
    )

    captured = capsys.readouterr()
    assert json.loads(captured.out)[0]["model"] == result.model
    assert "Probing" not in captured.out
    assert captured.err == ""
