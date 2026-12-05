import json
from pathlib import Path

from paper_lens.cli import main
from paper_lens.defaults import SHIPPED_DEFAULTS

HISTORICAL_PROTOCOL = Path(__file__).parents[1] / "eval" / "protocol-production-v8-main.json"


def test_historical_rerank_sonnet_protocol_fails_dense_haiku_parity(capsys):
    assert main(["qualification-parity", "--protocol", str(HISTORICAL_PROTOCOL)]) == 1
    report = json.loads(capsys.readouterr().out)
    mismatches = {item["field"]: item for item in report["mismatches"]}
    assert mismatches["candidate_config.mode"] == {
        "field": "candidate_config.mode",
        "kind": "value_mismatch",
        "expected": "dense",
        "actual": "rerank",
    }
    assert mismatches["candidate_config.review_model"] == {
        "field": "candidate_config.review_model",
        "kind": "value_mismatch",
        "expected": "claude-haiku-5.5",
        "actual": "claude-sonnet-5.5",
    }


def test_matching_synthetic_protocol_passes_machine_readable_parity(tmp_path, capsys):
    protocol = json.loads(HISTORICAL_PROTOCOL.read_text("utf-8"))
    protocol["candidate_config"].update(SHIPPED_DEFAULTS.protocol_material_settings())
    candidate = tmp_path / "matching-protocol.json"
    candidate.write_text(json.dumps(protocol), encoding="utf-8")

    assert main(["qualification-parity", "--protocol", str(candidate)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["matches"] is True
    assert report["mismatches"] == []
    assert report["candidate"] == SHIPPED_DEFAULTS.protocol_material_settings()
