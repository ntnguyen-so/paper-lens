import importlib.util
import json
import sqlite3
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "snapshot_corpus", Path(__file__).parents[1] / "tools" / "snapshot-corpus.py"
)
assert spec and spec.loader
snapshots = importlib.util.module_from_spec(spec)
spec.loader.exec_module(snapshots)


def test_snapshot_identity_tracks_evidence_and_preserves_partial_counts(tmp_path):
    database = tmp_path / "corpus.sqlite"
    connection = sqlite3.connect(database)
    connection.executescript(
        "CREATE TABLE papers(id TEXT,payload TEXT);"
        "CREATE TABLE chunks(id TEXT,paper_id TEXT,payload TEXT);"
        "CREATE TABLE provenance(chunk_id TEXT,blocks TEXT);"
        "CREATE TABLE corpus_meta(key TEXT,value TEXT);"
    )
    connection.execute(
        "INSERT INTO papers VALUES (?,?)",
        ("paper", json.dumps({"id": "paper", "status": "parsed", "abstract": "Metadata abstract"})),
    )
    connection.execute(
        "INSERT INTO chunks VALUES (?,?,?)",
        ("chunk", "paper", json.dumps({"text": "Source passage"})),
    )
    connection.execute("INSERT INTO provenance VALUES (?,?)", ("chunk", "[[1,2]]"))
    connection.commit()
    before_path = tmp_path / "before.json"
    before = snapshots.snapshot(database, before_path)
    again = snapshots.snapshot(database, tmp_path / "again.json")
    assert before["corpus_sha256"] == again["corpus_sha256"]
    assert before["statuses"] == {"parsed": 1}
    exported = before_path.read_text(encoding="utf-8")
    assert "Source passage" not in exported
    assert "Metadata abstract" not in exported
    connection.execute("UPDATE chunks SET payload=?", (json.dumps({"text": "Changed evidence"}),))
    connection.commit()
    after = snapshots.snapshot(database, tmp_path / "after.json")
    assert before["corpus_sha256"] != after["corpus_sha256"]
    with pytest.raises(FileExistsError):
        snapshots.snapshot(database, before_path)
    connection.execute(
        "INSERT INTO papers VALUES (?,?)",
        ("pending", json.dumps({"id": "pending", "status": "discovered"})),
    )
    connection.commit()
    parsed = snapshots.snapshot(database, tmp_path / "parsed.json", parsed_only=True)
    connection.execute(
        "UPDATE papers SET payload=? WHERE id='pending'",
        (json.dumps({"id": "pending", "status": "downloaded"}),),
    )
    connection.commit()
    changed_download = snapshots.snapshot(
        database, tmp_path / "changed-download.json", parsed_only=True
    )
    assert parsed["metadata_records"] == 1
    assert parsed["corpus_sha256"] == changed_download["corpus_sha256"]
    connection.close()
