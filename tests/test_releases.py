import hashlib
import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from uuid import uuid4

import numpy as np
import psycopg
import pytest
from psycopg import sql

from paper_lens import releases
from paper_lens.models import Chunk, Paper
from paper_lens.releases import (
    ReleaseError,
    ReleaseIndex,
    activate_release,
    create_release,
    list_releases,
    resolve_active,
    rollback_release,
    verify_release,
)
from paper_lens.retrieval import (
    build_embeddings,
    connect,
    database_target,
    initialize,
    snapshot_path,
)


class Encoder:
    paper_lens_identity = {
        "repository": "test/encoder",
        "revision": "fixture",
        "artifacts": {"model": {"sha256": hashlib.sha256(b"weights").hexdigest(), "bytes": 7}},
    }

    def embed(self, texts, **kwargs):
        return [[1.0, 0.0] for _ in texts]


@pytest.fixture
def workspace():
    root = Path(__file__).parents[1] / "data" / "index" / f"test-release-{uuid4().hex}"
    root.mkdir(parents=True)
    database = root / "source.postgres"
    initialize(database)
    paper = Paper(id="p", title="Study", source_url="https://example.org/p", status="parsed")
    chunk = Chunk(
        id="c",
        paper_id=paper.id,
        title=paper.title,
        text="Evidence passage",
        source_url=paper.source_url,
        page_start=1,
        page_end=1,
    )
    with connect(database) as db:
        db.execute("INSERT INTO papers VALUES (?,?,NULL)", (paper.id, paper.model_dump_json()))
        db.execute(
            "INSERT INTO chunks VALUES (?,?,?)", (chunk.id, paper.id, chunk.model_dump_json())
        )
        db.execute("INSERT INTO chunks_fts VALUES (?,?,?,?)", ("c", "Study", "", chunk.text))
    build_embeddings(database, encoder=Encoder())
    try:
        yield root / "releases", database
    finally:
        shutil.rmtree(root)


def test_transaction_snapshot_and_rollback_keep_immutable_versions(workspace):
    root, database = workspace
    target = database_target(database)
    with psycopg.connect(target.dsn) as writer:
        writer.execute(
            sql.SQL("SET search_path TO {},public").format(sql.Identifier(target.schema))
        )
        writer.execute("INSERT INTO corpus_meta VALUES ('committed','transaction content')")
        writer.commit()
        writer.execute("INSERT INTO corpus_meta VALUES ('uncommitted','must not appear')")
        first = create_release(root, database, release_id="first", activate=True)
        with connect(first.database) as db:
            assert db.execute("SELECT value FROM corpus_meta WHERE key='committed'").fetchone()
            assert not db.execute(
                "SELECT value FROM corpus_meta WHERE key='uncommitted'"
            ).fetchone()
        writer.rollback()
    before = first.manifest["corpus_signature"]
    second = create_release(root, database, release_id="second", activate=True)
    assert resolve_active(root).database == second.database
    assert rollback_release(root).database == first.database
    assert verify_release(root, "first").manifest["corpus_signature"] == before
    assert first.vectors == first.database.vectors
    assert first.provenance["encoder_identity"]["fingerprint"]
    assert [item["release_id"] for item in list_releases(root)] == ["first", "second"]
    with pytest.raises(ReleaseError, match="already exists"):
        create_release(root, database, release_id="first")


@pytest.mark.parametrize("damage", ["signature", "identity", "vectors", "database", "missing"])
def test_invalid_artifacts_never_publish_or_change_active(workspace, damage):
    root, database = workspace
    create_release(root, database, release_id="safe", activate=True)
    if damage == "database":
        with connect(database) as db:
            db.execute("DELETE FROM chunks WHERE id='c'")
    elif damage == "missing":
        snapshot_path(database).unlink()
    else:
        path = snapshot_path(database)
        with np.load(path, allow_pickle=False) as data:
            manifest = json.loads(str(data["manifest"]))
            vectors = np.array(data["vectors"])
        if damage == "signature":
            manifest["signature"] = "0" * 64
        elif damage == "identity":
            manifest["encoder_identity"]["artifacts"]["model"]["sha256"] = "invalid"
        else:
            vectors[0, 0] = float("nan")
        with path.open("wb") as stream:
            np.savez(stream, vectors=vectors, manifest=json.dumps(manifest))
    with pytest.raises(ReleaseError):
        create_release(root, database, release_id="bad", activate=True)
    assert resolve_active(root).release_id == "safe"
    assert not (root / "bad").exists()
    assert not list(root.glob(".building-*"))


@pytest.mark.parametrize("artifact", ["database", "corpus.vectors.npz", "manifest.json"])
def test_tampering_fails_closed_and_explicit_rollback_recovers(workspace, artifact):
    root, database = workspace
    create_release(root, database, release_id="safe", activate=True)
    damaged = create_release(root, database, release_id="damaged", activate=True)
    if artifact == "database":
        with connect(damaged.database) as db:
            db.execute("UPDATE chunks SET payload='{}' WHERE id='c'")
    else:
        path = damaged.vectors.parent / artifact
        path.write_bytes(path.read_bytes() + b"tamper")
    with pytest.raises(ReleaseError):
        resolve_active(root)
    assert not next(item for item in list_releases(root) if item["release_id"] == "damaged")[
        "valid"
    ]
    assert rollback_release(root, "safe").release_id == "safe"


@pytest.mark.parametrize(
    "pointer",
    [
        None,
        "[]",
        "{broken",
        '{"version":1,"release_id":"../escape"}',
        '{"version":1,"release_id":"safe","manifest_sha256":"' + "0" * 64 + '"}',
    ],
)
def test_invalid_or_missing_active_pointer_is_not_a_legacy_fallback(workspace, pointer):
    root, database = workspace
    create_release(root, database, release_id="safe")
    if pointer is not None:
        (root / "active.json").write_text(pointer)
    with pytest.raises(ReleaseError):
        resolve_active(root)


def test_interrupted_pointer_replacement_preserves_active(workspace, monkeypatch):
    root, database = workspace
    create_release(root, database, release_id="first", activate=True)
    create_release(root, database, release_id="second")

    def crash(*args):
        raise OSError("simulated failure before replace")

    with monkeypatch.context() as patch:
        patch.setattr(releases.os, "replace", crash)
        with pytest.raises(OSError):
            activate_release(root, "second")
    assert resolve_active(root).release_id == "first"
    assert verify_release(root, "second")
    assert not list(root.glob(".active-*.json"))


def test_source_changed_during_backup_cannot_publish_mismatched_vectors(workspace, monkeypatch):
    root, database = workspace
    create_release(root, database, release_id="safe", activate=True)
    original_copy = releases.shutil.copyfile

    def raced_copy(source, destination):
        # A concurrent index build can atomically replace the source NPZ at any point.
        with connect(database) as db:
            row = db.execute("SELECT payload FROM chunks WHERE id='c'").fetchone()
            chunk = Chunk.model_validate_json(row[0]).model_copy(
                update={"text": "Changed evidence"}
            )
            db.execute("UPDATE chunks SET payload=? WHERE id='c'", (chunk.model_dump_json(),))
        build_embeddings(database, encoder=Encoder(), force=True)
        return original_copy(source, destination)

    monkeypatch.setattr(releases.shutil, "copyfile", raced_copy)
    with pytest.raises(ReleaseError, match="snapshot"):
        create_release(root, database, release_id="raced", activate=True)
    assert resolve_active(root).release_id == "safe"
    assert not (root / "raced").exists()


def test_untracked_release_files_are_rejected(workspace):
    root, database = workspace
    release = create_release(root, database, release_id="safe", activate=True)
    (release.vectors.parent / "unexpected.tmp").write_bytes(b"unexpected")
    with pytest.raises(ReleaseError, match="unexpected"):
        resolve_active(root)


def test_concurrent_activation_keeps_coherent_reader_and_previous(workspace):
    root, database = workspace
    for name in ("first", "second", "third"):
        create_release(root, database, release_id=name)
    activate_release(root, "first")

    def activate(name):
        activate_release(root, name)
        resolved = resolve_active(root)
        assert resolved.vectors.parent.name == resolved.release_id

    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(activate, ["second", "third"] * 4))
    pointer = json.loads((root / "active.json").read_text())
    assert {pointer["release_id"], pointer["previous"]} == {"second", "third"}
    assert rollback_release(root).release_id == pointer["previous"]


def test_process_crash_releases_activation_lock(workspace):
    root, database = workspace
    create_release(root, database, release_id="safe", activate=True)
    script = (
        "import os,sys; from pathlib import Path; "
        "from paper_lens.releases import _activation_lock; "
        "lock=_activation_lock(Path(sys.argv[1])); lock.__enter__(); os._exit(23)"
    )
    result = subprocess.run([sys.executable, "-c", script, str(root)], timeout=15, check=False)
    assert result.returncode == 23
    assert activate_release(root, "safe").release_id == "safe"
    assert resolve_active(root).release_id == "safe"


@pytest.mark.parametrize("release_id", ["../evil", "a/b", r"a\b", "x' OR 1=1", "", ".", ".."])
def test_release_ids_never_become_paths_or_sql(workspace, release_id):
    root, database = workspace
    with pytest.raises(ReleaseError):
        create_release(root, database, release_id=release_id)


def test_manager_verifies_once_then_uses_cheap_stamps_across_proxy_calls(workspace, monkeypatch):
    root, database = workspace
    create_release(root, database, release_id="first", activate=True)
    original = releases.verify_release
    verified = []

    def verify(*args, **kwargs):
        verified.append(args[1])
        return original(*args, **kwargs)

    monkeypatch.setattr(releases, "verify_release", verify)
    with ReleaseIndex(root) as manager:
        assert manager.stats()["chunks"] == 1
        assert manager.search("Evidence", mode="lexical")[0].chunk.id == "c"
        assert manager.retrieve("Evidence", mode="lexical").hits[0].chunk.id == "c"
        assert manager.list_papers()[0].id == "p"
        assert manager.list_chunks()[0].id == "c"
        assert manager.get_chunk("c").text == "Evidence passage"
        with ThreadPoolExecutor(max_workers=4) as executor:
            assert list(executor.map(lambda _: manager.stats()["chunks"], range(8))) == [1] * 8
        with manager.snapshot() as pinned:
            assert pinned.release_provenance["release_id"] == "first"
            provenance = pinned.release_provenance
            provenance["files"].clear()
            assert pinned.release_provenance["files"]
        assert verified == ["first"]


def test_held_snapshot_survives_hot_activation_rollback_and_archived_citation(workspace):
    root, database = workspace
    create_release(root, database, release_id="first", activate=True)
    with ReleaseIndex(root) as manager:
        with manager.snapshot() as held:
            assert held.get_chunk("c").text == "Evidence passage"
            with connect(database) as db:
                original = Chunk.model_validate_json(
                    db.execute("SELECT payload FROM chunks WHERE id='c'").fetchone()[0]
                )
                changed = original.model_copy(update={"id": "c2", "text": "Updated measurements"})
                db.execute("DELETE FROM chunks")
                db.execute("DELETE FROM chunks_fts")
                db.execute(
                    "INSERT INTO chunks VALUES (?,?,?)",
                    (
                        changed.id,
                        changed.paper_id,
                        changed.model_dump_json(),
                    ),
                )
                db.execute(
                    "INSERT INTO chunks_fts VALUES (?,?,?,?)",
                    (
                        changed.id,
                        changed.title,
                        changed.section,
                        changed.text,
                    ),
                )
            build_embeddings(database, encoder=Encoder(), force=True)
            create_release(root, database, release_id="second", activate=True)
            assert manager.get_chunk("c") is None
            assert manager.search("Updated", mode="lexical")[0].chunk.id == "c2"
            assert held.search("Evidence", mode="lexical")[0].chunk.id == "c"
            assert held.release_provenance["release_id"] == "first"
            assert rollback_release(root).release_id == "first"
            assert manager.get_chunk("c").text == "Evidence passage"
            assert manager.get_chunk("c2") is None
            assert manager.get_chunk("c2", release_id="second").text == "Updated measurements"
            with manager.snapshot("second") as archived:
                assert archived.release_provenance["release_id"] == "second"
                assert archived.get_chunk("c") is None


@pytest.mark.parametrize("damage", ["json", "missing", "manifest_hash"])
def test_cached_manager_never_falls_back_when_pointer_becomes_invalid(workspace, damage):
    root, database = workspace
    create_release(root, database, release_id="safe", activate=True)
    with ReleaseIndex(root) as manager, manager.snapshot() as held:
        assert manager.stats()["chunks"] == 1
        path = root / "active.json"
        if damage == "missing":
            path.unlink()
        elif damage == "json":
            path.write_text("{bad")
        else:
            pointer = json.loads(path.read_text())
            pointer["manifest_sha256"] = "0" * 64
            path.write_text(json.dumps(pointer))
        with pytest.raises(ReleaseError):
            manager.stats()
        assert held.get_chunk("c").id == "c"
        assert manager.get_chunk("c", release_id="safe").id == "c"


def test_manager_rejects_tampered_cached_artifacts_and_new_active_release(workspace):
    root, database = workspace
    first = create_release(root, database, release_id="first", activate=True)
    second = create_release(root, database, release_id="second")
    with ReleaseIndex(root) as manager, manager.snapshot() as held:
        assert held.stats()["chunks"] == 1
        activate_release(root, "second")
        second.vectors.write_bytes(second.vectors.read_bytes() + b"tamper")
        with pytest.raises(ReleaseError, match="checksum"):
            manager.stats()
        assert held.get_chunk("c").id == "c"
        with connect(first.database) as db:
            db.execute("UPDATE chunks SET payload='{}' WHERE id='c'")
        with pytest.raises(ReleaseError, match="Pinned release artifacts changed"):
            held.get_chunk("c")
        with pytest.raises(ReleaseError, match="checksum"):
            manager.get_chunk("c", release_id="first")


def test_cache_retains_two_idle_entries_and_never_evicts_borrowed_index(workspace, monkeypatch):
    root, database = workspace
    for number in range(6):
        create_release(root, database, release_id=f"r{number}")
    manager = ReleaseIndex(root)
    held = manager.snapshot("r0")
    entry = held._entry
    closed = []
    original_close = entry.index.close

    def close():
        closed.append(True)
        original_close()

    monkeypatch.setattr(entry.index, "close", close)
    try:
        held.stats()
        for number in range(1, 6):
            with manager.snapshot(f"r{number}") as pinned:
                assert pinned.stats()["chunks"] == 1
            assert sum(not item.references for item in manager._entries.values()) <= 2
        assert "r0" in manager._entries
        assert len(manager._entries) == 3
        assert not closed
        manager.close()
        assert not closed
        with pytest.raises(ReleaseError, match="closed"):
            manager.snapshot("r0")
        assert held.get_chunk("c").id == "c"
        held.close()
        held.close()
        assert closed == [True]
        assert not manager._entries
    finally:
        held.close()
        manager.close()


def test_snapshot_close_only_releases_its_own_reference(workspace):
    root, database = workspace
    create_release(root, database, release_id="safe", activate=True)
    with ReleaseIndex(root) as manager:
        first = manager.snapshot()
        with manager.snapshot() as second:
            first.close()
            first.close()
            with pytest.raises(ReleaseError, match="snapshot is closed"):
                first.stats()
            assert second.get_chunk("c").id == "c"
            assert manager.get_chunk("c").id == "c"
        assert manager.stats()["chunks"] == 1


def test_close_during_worker_call_defers_release_without_blocking_shutdown(workspace, monkeypatch):
    root, database = workspace
    create_release(root, database, release_id="safe", activate=True)
    manager = ReleaseIndex(root)
    held = manager.snapshot()
    entered, finish = Event(), Event()
    original_get = held._entry.index.get_chunk
    original_close = held._entry.index.close
    closed = []

    def blocked_get(chunk_id):
        entered.set()
        assert finish.wait(10)
        return original_get(chunk_id)

    def close():
        closed.append(True)
        original_close()

    monkeypatch.setattr(held._entry.index, "get_chunk", blocked_get)
    monkeypatch.setattr(held._entry.index, "close", close)
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(held.get_chunk, "c")
            try:
                assert entered.wait(5)
                held.close()
                manager.close()
                assert not closed
            finally:
                finish.set()
            assert future.result(timeout=10).id == "c"
        assert closed == [True]
    finally:
        finish.set()
        held.close()
        manager.close()
