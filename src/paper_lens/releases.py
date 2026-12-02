"""Verified corpus/vector bundles; only the small active pointer is replaceable."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import re
import shutil
import sqlite3
import threading
import time
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import closing, contextmanager
from copy import deepcopy
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from paper_lens.models import Chunk, Paper, RetrievalResult, SearchHit
from paper_lens.retrieval import MODEL, IndexUnavailable, RetrievalIndex, snapshot_path


class ReleaseError(IndexUnavailable):
    """A release cannot safely be published or consumed."""


@dataclass(frozen=True)
class ResolvedRelease:
    release_id: str
    database: Path
    vectors: Path
    manifest: dict[str, Any]

    @property
    def provenance(self) -> dict[str, Any]:
        return {
            "release_id": self.release_id,
            "corpus_signature": self.manifest["corpus_signature"],
            "encoder_identity": self.manifest["snapshot"]["encoder_identity"],
            "files": self.manifest["files"],
        }


def _id(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", value):
        raise ReleaseError("Invalid release ID: use 1-96 ASCII letters, digits, _ or -")
    return value


def _digest(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {"sha256": digest.hexdigest(), "bytes": path.stat().st_size}


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ReleaseError(f"Expected JSON object: {path.name}")
    return value


def _write(path: Path, value: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, sort_keys=True, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _sync_directory(path: Path) -> None:
    # Windows does not expose directory fsync; replace is still atomic on the same volume.
    if os.name != "nt":
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _validate_artifacts(database: Path) -> dict[str, Any]:
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        if db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
            raise ReleaseError("Corpus SQLite integrity check failed")
    index = RetrievalIndex(database, model=MODEL)
    try:
        corpus = index._corpus()
        if not corpus.chunks:
            raise ReleaseError("Cannot release an empty corpus")
        index._load_vectors(corpus.chunks, signature=corpus.signature)
        return dict(index._manifest)
    finally:
        index.close()


def verify_release(root: str | Path, release_id: str) -> ResolvedRelease:
    """Verify checksums, SQLite integrity and retrieval's existing snapshot contract."""
    try:
        directory = Path(root).resolve() / _id(release_id)
        if (
            directory.is_symlink()
            or not directory.is_dir()
            or directory.resolve().parent != Path(root).resolve()
        ):
            raise ReleaseError("Release directory missing or symlinked")
        for name in ("manifest.json", "corpus.sqlite", "corpus.vectors.npz"):
            if (directory / name).is_symlink():
                raise ReleaseError("Release artifacts must not be symlinks")
        if {path.name for path in directory.iterdir()} != {
            "manifest.json",
            "corpus.sqlite",
            "corpus.vectors.npz",
        }:
            raise ReleaseError("Release contains unexpected artifacts or SQLite sidecars")
        manifest = _json(directory / "manifest.json")
        if manifest.get("version") != 1 or manifest.get("release_id") != release_id:
            raise ReleaseError("Invalid release manifest version or identity")
        database = directory / "corpus.sqlite"
        vectors = snapshot_path(database)
        files = {path.name: _digest(path) for path in (database, vectors)}
        if manifest.get("files") != files:
            raise ReleaseError("Release artifact checksum mismatch")
        snapshot = _validate_artifacts(database)
        if (
            manifest.get("snapshot") != snapshot
            or manifest.get("corpus_signature") != snapshot["signature"]
            or files != {path.name: _digest(path) for path in (database, vectors)}
        ):
            raise ReleaseError("Release manifest does not match corpus/vector identity")
        return ResolvedRelease(release_id, database, vectors, manifest)
    except ReleaseError:
        raise
    except (OSError, ValueError, TypeError, KeyError, sqlite3.Error, IndexUnavailable) as error:
        raise ReleaseError(f"Invalid release {release_id!r}: {error}") from error


def create_release(
    root: str | Path,
    database: str | Path,
    *,
    release_id: str | None = None,
    vectors: str | Path | None = None,
    activate: bool = False,
) -> ResolvedRelease:
    """Online-backup SQLite, copy its NPZ, validate, then publish without overwriting."""
    root = Path(root).resolve()
    source = Path(database).resolve()
    source_vectors = Path(vectors).resolve() if vectors else snapshot_path(source)
    release_id = _id(release_id if release_id is not None else uuid4().hex)
    if not source.is_file() or not source_vectors.is_file():
        raise ReleaseError("Source database and vector snapshot must both exist")
    root.mkdir(parents=True, exist_ok=True)
    target = root / release_id
    if target.exists():
        raise ReleaseError("Release already exists; artifacts are never overwritten")
    staging = root / f".building-{uuid4().hex}"
    staging.mkdir()
    try:
        destination = staging / "corpus.sqlite"
        with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as src:
            with closing(sqlite3.connect(destination)) as dst:
                src.backup(dst)
                dst.execute("PRAGMA journal_mode=DELETE")
        shutil.copyfile(source_vectors, snapshot_path(destination))
        snapshot = _validate_artifacts(destination)
        manifest = {
            "version": 1,
            "release_id": release_id,
            "created_at": datetime.now(UTC).isoformat(),
            "corpus_signature": snapshot["signature"],
            "snapshot": snapshot,
            "files": {
                path.name: _digest(path) for path in (destination, snapshot_path(destination))
            },
        }
        _write(staging / "manifest.json", manifest)
        for path in (destination, snapshot_path(destination)):
            with path.open("r+b") as stream:
                os.fsync(stream.fileno())
        _sync_directory(staging)
        staging.rename(target)
        _sync_directory(root)
    except (OSError, ValueError, sqlite3.Error, IndexUnavailable) as error:
        raise ReleaseError(f"Release publication failed: {error}") from error
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    result = verify_release(root, release_id)
    if activate:
        return activate_release(root, release_id)
    return result


@contextmanager
def _activation_lock(root: Path) -> Iterator[None]:
    # OS-owned locks release automatically after a process crash; no stale lock eviction.
    with (root / ".activation.lock").open("a+b") as stream:
        stream.seek(0, os.SEEK_END)
        if not stream.tell():
            stream.write(b"\0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            msvcrt = importlib.import_module("msvcrt")

            deadline = time.monotonic() + 30
            while True:
                try:
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as error:
                    if time.monotonic() >= deadline:
                        raise ReleaseError("Timed out acquiring release activation lock") from error
                    time.sleep(0.02)
        else:
            fcntl = importlib.import_module("fcntl")
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _read_pointer(root: Path) -> dict[str, Any]:
    try:
        if (root / "active.json").is_symlink():
            raise ReleaseError("Active pointer must not be a symlink")
        pointer = _json(root / "active.json")
        _id(pointer["release_id"])
        if pointer.get("version") != 1:
            raise ReleaseError("Invalid active pointer version")
        previous = pointer.get("previous")
        if previous is not None:
            _id(previous)
        if not re.fullmatch(r"[a-f0-9]{64}", pointer.get("manifest_sha256", "")):
            raise ReleaseError("Invalid active manifest checksum")
        return pointer
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ReleaseError(f"Invalid or missing active pointer: {error}") from error


def resolve_active(root: str | Path) -> ResolvedRelease:
    """Resolve once per reader/request; never mix paths from separate pointer reads."""
    root = Path(root).resolve()
    pointer = _read_pointer(root)
    result = verify_release(root, pointer["release_id"])
    if _digest(result.database.parent / "manifest.json")["sha256"] != pointer["manifest_sha256"]:
        raise ReleaseError("Active release manifest checksum mismatch")
    return result


def _activate(root: Path, release_id: str, previous: str | None) -> ResolvedRelease:
    result = verify_release(root, release_id)
    temporary = root / f".active-{uuid4().hex}.json"
    try:
        _write(
            temporary,
            {
                "version": 1,
                "release_id": release_id,
                "previous": previous,
                "manifest_sha256": _digest(result.database.parent / "manifest.json")["sha256"],
            },
        )
        os.replace(temporary, root / "active.json")
        _sync_directory(root)
    finally:
        temporary.unlink(missing_ok=True)
    return result


def activate_release(root: str | Path, release_id: str) -> ResolvedRelease:
    root = Path(root).resolve()
    _id(release_id)
    if not root.is_dir():
        raise ReleaseError("Release root missing")
    with _activation_lock(root):
        current = resolve_active(root).release_id if (root / "active.json").exists() else None
        return _activate(
            root,
            release_id,
            current
            if current != release_id
            else (_read_pointer(root).get("previous") if current else None),
        )


def rollback_release(root: str | Path, release_id: str | None = None) -> ResolvedRelease:
    """Rollback to the previous active release, or an explicitly verified retained release."""
    root = Path(root).resolve()
    if not root.is_dir():
        raise ReleaseError("Release root missing")
    with _activation_lock(root):
        pointer = _read_pointer(root)
        target = release_id if release_id is not None else pointer.get("previous")
        if target is None:
            raise ReleaseError("No previous release available for rollback")
        # Explicit rollback remains possible when the currently active artifacts are damaged.
        return _activate(root, _id(target), pointer["release_id"])


def list_releases(root: str | Path) -> list[dict[str, Any]]:
    """List retained bundles, reporting corruption rather than concealing invalid releases."""
    root = Path(root).resolve()
    if not root.exists():
        return []
    results = []
    for path in sorted(root.iterdir()):
        if not path.is_dir() or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", path.name):
            continue
        try:
            release = verify_release(root, path.name)
            results.append({"release_id": path.name, "valid": True, **release.provenance})
        except ReleaseError as error:
            results.append({"release_id": path.name, "valid": False, "error": str(error)})
    return results


def _file_stamp(path: Path) -> tuple[int, ...]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size


def _bundle_stamp(root: Path, release_id: str) -> tuple[tuple[int, ...], ...]:
    directory = root / _id(release_id)
    if directory.is_symlink() or directory.resolve().parent != root:
        raise ReleaseError("Release directory missing or symlinked")
    names = ("manifest.json", "corpus.sqlite", "corpus.vectors.npz")
    if {path.name for path in directory.iterdir()} != set(names):
        raise ReleaseError("Release contains unexpected artifacts or SQLite sidecars")
    if any((directory / name).is_symlink() for name in names):
        raise ReleaseError("Release artifacts must not be symlinks")
    return tuple(_file_stamp(directory / name) for name in names)


@dataclass
class _ReleaseEntry:
    release: ResolvedRelease
    index: RetrievalIndex
    stamp: tuple[tuple[int, ...], ...]
    manifest_sha256: str
    references: int = 0


class _IndexAPI:
    """Keep the regular retrieval API identical for managers and pinned readers."""

    def _call(self, name: str, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    def stats(self) -> dict:
        return self._call("stats")

    def search(self, *args: Any, **kwargs: Any) -> list[SearchHit]:
        return self._call("search", *args, **kwargs)

    def retrieve(self, *args: Any, **kwargs: Any) -> RetrievalResult:
        return self._call("retrieve", *args, **kwargs)

    def list_papers(self, limit: int = 50, offset: int = 0) -> list[Paper]:
        return self._call("list_papers", limit=limit, offset=offset)

    def list_chunks(self, *args: Any, **kwargs: Any) -> list[Chunk]:
        return self._call("list_chunks", *args, **kwargs)

    def get_chunk(self, chunk_id: str) -> Chunk | None:
        return self._call("get_chunk", chunk_id)


class ReleaseSnapshot(_IndexAPI):
    """One reference-counted immutable corpus, pinned across a complete evidence gather."""

    def __init__(self, owner: ReleaseIndex, entry: _ReleaseEntry):
        self._owner = owner
        self._entry = entry
        self._closed = False
        self._inflight = 0
        self._lock = threading.RLock()

    def _ensure_open(self) -> None:
        if self._closed:
            raise ReleaseError("Release snapshot is closed")

    @property
    def release_provenance(self) -> dict[str, Any]:
        with self._lock:
            self._ensure_open()
            return deepcopy(self._entry.release.provenance)

    @property
    def database(self) -> Path:
        return self._entry.release.database

    @property
    def model(self) -> str:
        return self._entry.index.model

    def _call(self, name: str, *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            self._ensure_open()
            self._inflight += 1
        try:
            self._owner._assert_unchanged(self._entry)
            result = getattr(self._entry.index, name)(*args, **kwargs)
            self._owner._assert_unchanged(self._entry)
            return result
        finally:
            with self._lock:
                self._inflight -= 1
                if self._closed and not self._inflight:
                    self._owner._release(self._entry)

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                if not self._inflight:
                    self._owner._release(self._entry)

    def __enter__(self) -> ReleaseSnapshot:
        self._ensure_open()
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


class ReleaseIndex(_IndexAPI):
    """Hot activation with cheap stat checks and at most two idle cached indexes.

    Full hashing/SQLite/vector validation happens only on cache admission or artifact
    changes. Borrowed snapshots never follow active.json and are never evicted.
    close() prevents new borrows, then drains existing borrows without interrupting them.
    """

    def __init__(self, root: str | Path, **index_options: Any):
        self.root = Path(root).resolve()
        self._index_options = index_options
        self._entries: OrderedDict[str, _ReleaseEntry] = OrderedDict()
        self._pointer_stamp: tuple[int, ...] | None = None
        self._pointer: dict[str, Any] | None = None
        self._closed = False
        self._lock = threading.RLock()

    def _active(self) -> tuple[dict[str, Any], tuple[int, ...]]:
        path = self.root / "active.json"
        if path.is_symlink():
            raise ReleaseError("Active pointer must not be a symlink")
        for _ in range(3):
            before = _file_stamp(path)
            if before == self._pointer_stamp and self._pointer is not None:
                return self._pointer, before
            pointer = _read_pointer(self.root)
            if _file_stamp(path) == before:
                return pointer, before
        raise ReleaseError("Active pointer changed repeatedly; retry the request")

    def _entry(self, release_id: str, expected_manifest: str | None) -> _ReleaseEntry:
        stamp = _bundle_stamp(self.root, release_id)
        entry = self._entries.get(release_id)
        if entry is None or entry.stamp != stamp:
            release = verify_release(self.root, release_id)
            manifest_sha256 = _digest(release.database.parent / "manifest.json")["sha256"]
            if _bundle_stamp(self.root, release_id) != stamp:
                raise ReleaseError("Release artifacts changed during verification; retry")
            if entry is not None and entry.manifest_sha256 != manifest_sha256:
                raise ReleaseError("Cached immutable release manifest changed")
            if expected_manifest is not None and manifest_sha256 != expected_manifest:
                raise ReleaseError("Active release manifest checksum mismatch")
            if entry is None:
                entry = _ReleaseEntry(
                    release,
                    RetrievalIndex(release.database, **self._index_options),
                    stamp,
                    manifest_sha256,
                )
                self._entries[release_id] = entry
            else:
                # Changed filesystem metadata is safe only when verified bytes are identical.
                entry.stamp = stamp
        if expected_manifest is not None and entry.manifest_sha256 != expected_manifest:
            raise ReleaseError("Active release manifest checksum mismatch")
        return entry

    def snapshot(self, release_id: str | None = None) -> ReleaseSnapshot:
        """Borrow active or archived release; caller must close, ideally in finally."""
        with self._lock:
            if self._closed:
                raise ReleaseError("Release index is closed")
            try:
                if release_id is None:
                    pointer, pointer_stamp = self._active()
                    selected, expected = pointer["release_id"], pointer["manifest_sha256"]
                else:
                    pointer, pointer_stamp = None, None
                    selected, expected = _id(release_id), None
                entry = self._entry(selected, expected)
                entry.references += 1
                self._entries.move_to_end(selected)
                if pointer is not None:
                    self._pointer, self._pointer_stamp = pointer, pointer_stamp
                self._evict()
                return ReleaseSnapshot(self, entry)
            except ReleaseError:
                raise
            except (OSError, ValueError, TypeError, KeyError) as error:
                raise ReleaseError(f"Cannot resolve release snapshot: {error}") from error

    def _assert_unchanged(self, entry: _ReleaseEntry) -> None:
        try:
            if _bundle_stamp(self.root, entry.release.release_id) != entry.stamp:
                raise ReleaseError("Pinned release artifacts changed; refusing mixed corpus")
        except OSError as error:
            raise ReleaseError("Pinned release artifacts missing or inaccessible") from error

    def _evict(self) -> None:
        idle = [key for key, entry in self._entries.items() if not entry.references]
        for key in idle if self._closed else idle[:-2]:
            self._entries.pop(key).index.close()

    def _release(self, entry: _ReleaseEntry) -> None:
        with self._lock:
            entry.references -= 1
            self._entries.move_to_end(entry.release.release_id)
            self._evict()

    def _call(self, name: str, *args: Any, **kwargs: Any) -> Any:
        with self.snapshot() as pinned:
            return getattr(pinned, name)(*args, **kwargs)

    def get_chunk(self, chunk_id: str, release_id: str | None = None) -> Chunk | None:
        with self.snapshot(release_id) as pinned:
            return pinned.get_chunk(chunk_id)

    @property
    def database(self) -> Path:
        with self.snapshot() as pinned:
            return pinned.database

    @property
    def model(self) -> str:
        return self._index_options.get("model", MODEL)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._evict()

    def __enter__(self) -> ReleaseIndex:
        if self._closed:
            raise ReleaseError("Release index is closed")
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
