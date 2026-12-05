import importlib.util
import json
from pathlib import Path

import pytest

from paper_lens.retrieval import connect, initialize

spec = importlib.util.spec_from_file_location(
    "snapshot_corpus", Path(__file__).parents[1] / "tools" / "snapshot-corpus.py"
)
assert spec and spec.loader
snapshots = importlib.util.module_from_spec(spec)
spec.loader.exec_module(snapshots)


def test_snapshot_identity_tracks_evidence_and_preserves_partial_counts(tmp_path):
    database = tmp_path / "corpus.postgres"
    initialize(database)
    with connect(database) as connection:
        connection.execute(
            "INSERT INTO papers VALUES (?,?,NULL)",
            (
                "paper",
                json.dumps({"id": "paper", "status": "parsed", "abstract": "Metadata abstract"}),
            ),
        )
        connection.execute(
            "INSERT INTO chunks VALUES (?,?,?)",
            ("chunk", "paper", json.dumps({"text": "Source passage"})),
        )
        connection.execute("INSERT INTO provenance VALUES (?,?)", ("chunk", "[[1,2]]"))
    before_path = tmp_path / "before.json"
    before = snapshots.snapshot(database, before_path)
    again = snapshots.snapshot(database, tmp_path / "again.json")
    assert before["corpus_sha256"] == again["corpus_sha256"]
    assert before["statuses"] == {"parsed": 1}
    exported = before_path.read_text(encoding="utf-8")
    assert "Source passage" not in exported
    assert "Metadata abstract" not in exported
    with connect(database) as connection:
        connection.execute(
            "UPDATE chunks SET payload=?", (json.dumps({"text": "Changed evidence"}),)
        )
    after = snapshots.snapshot(database, tmp_path / "after.json")
    assert before["corpus_sha256"] != after["corpus_sha256"]
    with pytest.raises(FileExistsError):
        snapshots.snapshot(database, before_path)
    with connect(database) as connection:
        connection.execute(
            "INSERT INTO papers VALUES (?,?,NULL)",
            ("pending", json.dumps({"id": "pending", "status": "discovered"})),
        )
    parsed = snapshots.snapshot(database, tmp_path / "parsed.json", parsed_only=True)
    with connect(database) as connection:
        connection.execute(
            "UPDATE papers SET payload=? WHERE id='pending'",
            (json.dumps({"id": "pending", "status": "downloaded"}),),
        )
    changed_download = snapshots.snapshot(
        database, tmp_path / "changed-download.json", parsed_only=True
    )
    assert parsed["metadata_records"] == 1
    assert parsed["corpus_sha256"] == changed_download["corpus_sha256"]
