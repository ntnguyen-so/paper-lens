import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "summarize_accounting", Path(__file__).parents[1] / "tools" / "summarize-accounting.py"
)
assert spec and spec.loader
accounting = importlib.util.module_from_spec(spec)
spec.loader.exec_module(accounting)


def test_accounting_deduplicates_receipts_and_exposes_unknown_costs(tmp_path):
    receipt = {"session_id": "first", "usage": [{"inputTokens": 10, "outputTokens": 2}]}
    path = tmp_path / "run.json"
    path.write_text(json.dumps({"result": receipt, "error": {"receipt": receipt}}))
    summary = accounting.summarize([tmp_path])
    assert summary["observed_sessions"] == 1
    assert summary["observed_inferences"] == 1
    assert summary["reported_tokens"] == {"inputTokens": 10, "outputTokens": 2}
    assert summary["inferences_missing_nano_aiu"] == 1
    assert summary["usd_cost"] is None
    other = tmp_path / "conflicting.json"
    other.write_text(json.dumps({"session_id": "first", "usage": [{"inputTokens": 11}]}))
    with pytest.raises(ValueError, match="Conflicting usage"):
        accounting.summarize([tmp_path])
    with pytest.raises(FileNotFoundError):
        accounting.summarize([tmp_path / "missing.jsonl"])
