import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

spec = importlib.util.spec_from_file_location(
    "measure_retrieval", Path(__file__).parents[1] / "tools" / "measure-retrieval.py"
)
assert spec and spec.loader
latency = importlib.util.module_from_spec(spec)
spec.loader.exec_module(latency)


def test_latency_keeps_warmups_separate_and_retains_failures(tmp_path, monkeypatch):
    class Index:
        calls = 0
        closed = False

        def __init__(self, _database):
            pass

        def stats(self):
            return {"indexed_papers": 3}

        def search(self, question, *, mode, limit):
            self.calls += 1
            assert question == "A development question"
            assert mode == "bm25" and limit == 8
            if self.calls == 2:
                raise RuntimeError("Observed retrieval failure")
            return [SimpleNamespace(chunk=SimpleNamespace(id="chunk"))]

        def close(self):
            Index.closed = True

    monkeypatch.setattr(latency, "RetrievalIndex", Index)
    cases = tmp_path / "cases.jsonl"
    cases.write_text(
        json.dumps({"id": "dev", "split": "dev", "question": "A development question"})
        + "\n"
        + json.dumps({"id": "test", "split": "test", "question": "Never timed"}),
        encoding="utf-8",
    )
    output = tmp_path / "run"
    summary = latency.measure(
        database=tmp_path / "db",
        cases_path=cases,
        output=output,
        modes=["bm25"],
        warmups=1,
        requests=3,
    )
    assert summary["bm25"]["successful_requests"] == 2
    assert summary["bm25"]["failed_requests"] == 1
    rows = [json.loads(line) for line in (output / "results.jsonl").read_text().splitlines()]
    assert [row["warmup"] for row in rows] == [True, False, False, False]
    assert rows[1]["error"]["message"] == "Observed retrieval failure"
    assert Index.closed
    with pytest.raises(FileExistsError):
        latency.measure(
            database=tmp_path / "db",
            cases_path=cases,
            output=output,
            modes=["bm25"],
            warmups=1,
            requests=1,
        )
