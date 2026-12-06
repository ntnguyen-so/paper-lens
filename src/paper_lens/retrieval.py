"""PostgreSQL lexical retrieval and an explicitly versioned, exact cosine snapshot."""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4
from zipfile import BadZipFile

import numpy as np
import psycopg
from psycopg import sql

from paper_lens.corpus_policy import corpus_build_profile
from paper_lens.models import (
    Chunk,
    ContentKind,
    ExtractionQuality,
    Paper,
    RetrievalResult,
    SearchHit,
    TableStructure,
)

if TYPE_CHECKING:
    from fastembed import TextEmbedding
    from tokenizers import Tokenizer

MODEL = "BAAI/bge-small-en-v1.5"
ENCODER_REPOSITORY = "Qdrant/bge-small-en-v1.5-onnx-Q"
ENCODER_REVISION = "aa8f8b060edb00e03bfdd08813a2949946c8ba55"
ENCODER_FILES = (
    "model_optimized.onnx",
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
)
SNAPSHOT_VERSION = 2
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
RERANKER = "Xenova/ms-marco-MiniLM-L-6-v2"
RERANKER_REVISION = "a09144355adeed5f58c8ed011d209bf8ee5a1fec"
RERANKER_FILES = (
    "onnx/model.onnx",
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
)
CONTEXT_DIRECT_LIMIT = 8
CONTEXT_EXPANSION_LIMIT = 8
_RETRIEVAL_STOPWORDS = {
    "and",
    "are",
    "based",
    "did",
    "does",
    "for",
    "from",
    "has",
    "have",
    "here",
    "how",
    "into",
    "that",
    "the",
    "their",
    "they",
    "this",
    "used",
    "using",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
}
_RETRIEVAL_TERM_ALIASES = {
    "approach": "method",
    "approaches": "method",
    "architecture": "method",
    "architectures": "method",
    "baseline": "comparison",
    "baselines": "comparison",
    "compare": "comparison",
    "compared": "comparison",
    "comparisons": "comparison",
    "model": "method",
    "models": "method",
    "system": "method",
    "systems": "method",
}


class IndexUnavailable(RuntimeError):
    """The requested retrieval stage has no valid local artifact."""


LEXICAL_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "by",
    "did",
    "do",
    "does",
    "for",
    "from",
    "had",
    "has",
    "have",
    "how",
    "in",
    "is",
    "of",
    "on",
    "or",
    "that",
    "the",
    "these",
    "this",
    "those",
    "to",
    "was",
    "were",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
}


def lexical_text(value: str) -> str:
    """Return PostgreSQL-safe derived search text without changing canonical payloads."""
    return value.replace("\x00", " ")


def _lexical_tokens(value: str) -> list[str]:
    clean = lexical_text(value)
    collapsed = [
        re.sub(r"[^\w]", "", match.group(0))
        for match in re.finditer(r"\b[\w]+(?:[-./][\w]+)+\b", clean, flags=re.UNICODE)
    ]
    derived = f"{clean} {' '.join(collapsed)}" if collapsed else clean
    tokens = list(dict.fromkeys(re.findall(r"[^\W_]+", derived, flags=re.UNICODE)))
    informative = [token for token in tokens if token.casefold() not in LEXICAL_STOPWORDS]
    return (informative or tokens)[:64]


@dataclass(frozen=True)
class DatabaseTarget:
    dsn: str
    schema: str
    vectors: Path


def _schema(value: str) -> str:
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,62}", value):
        raise ValueError("PostgreSQL schema must be a lowercase SQL identifier")
    return value


def database_target(database: str | Path | DatabaseTarget) -> DatabaseTarget:
    if isinstance(database, DatabaseTarget):
        return database
    value = str(database)
    if value.startswith(("postgresql://", "postgres://")) or "=" in value:
        dsn = value
        schema = _schema(os.getenv("PAPER_LENS_SCHEMA") or "paper_lens")
        vectors = Path(os.getenv("PAPER_LENS_VECTORS", "data/index/corpus.vectors.npz"))
        return DatabaseTarget(dsn, schema, vectors)
    environment_dsn = os.getenv("PAPER_LENS_DATABASE_URL")
    if not environment_dsn:
        raise ValueError("PAPER_LENS_DATABASE_URL is required")
    path = Path(database).resolve()
    digest = hashlib.sha256(str(path).encode()).hexdigest()[:20]
    return DatabaseTarget(environment_dsn, f"paper_lens_{digest}", path.with_suffix(".vectors.npz"))


class Connection:
    def __init__(self, raw: psycopg.Connection):
        self.raw = raw
        self.dirty = False

    @staticmethod
    def _query(statement: str) -> str:
        return statement.replace("?", "%s")

    def execute(self, statement: str, parameters: Any = ()) -> psycopg.Cursor:
        if statement.lstrip().split(None, 1)[0].upper() in {
            "INSERT",
            "UPDATE",
            "DELETE",
            "TRUNCATE",
            "ALTER",
            "CREATE",
            "DROP",
        }:
            self.dirty = True
        query = self._query(statement)
        if not parameters:
            return self.raw.execute(query)
        return self.raw.execute(query, parameters)

    def executemany(self, statement: str, parameters: Any) -> None:
        self.dirty = True
        with self.raw.cursor() as cursor:
            cursor.executemany(self._query(statement), parameters)

    def commit(self) -> None:
        self.raw.commit()

    def rollback(self) -> None:
        self.raw.rollback()

    def close(self) -> None:
        self.raw.close()


@contextmanager
def connect(database: str | Path | DatabaseTarget) -> Iterator[Connection]:
    target = database_target(database)
    raw = psycopg.connect(target.dsn)
    try:
        raw.execute(
            sql.SQL("SET LOCAL search_path TO {}, public").format(sql.Identifier(target.schema))
        )
        wrapper = Connection(raw)
        yield wrapper
        if wrapper.dirty:
            raw.execute("UPDATE corpus_generation SET generation=generation+1 WHERE singleton")
        raw.commit()
    except Exception:
        raw.rollback()
        raise
    finally:
        raw.close()


def initialize(database: str | Path | DatabaseTarget) -> None:
    target = database_target(database)
    with psycopg.connect(target.dsn) as connection:
        connection.execute(
            sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(target.schema))
        )
        connection.execute(
            sql.SQL("SET LOCAL search_path TO {}, public").format(sql.Identifier(target.schema))
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS papers (
                id TEXT PRIMARY KEY, payload TEXT NOT NULL, parse_key TEXT);
            CREATE TABLE IF NOT EXISTS chunks (
                id TEXT PRIMARY KEY, paper_id TEXT NOT NULL, payload TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS chunks_paper ON chunks(paper_id);
            CREATE TABLE IF NOT EXISTS chunks_fts (
                id TEXT PRIMARY KEY REFERENCES chunks(id) ON UPDATE CASCADE ON DELETE CASCADE,
                title TEXT NOT NULL,
                section TEXT NOT NULL,
                text TEXT NOT NULL,
                search_document TSVECTOR GENERATED ALWAYS AS (
                    setweight(to_tsvector('simple', coalesce(title, '')), 'A') ||
                    setweight(to_tsvector('simple', coalesce(section, '')), 'B') ||
                    setweight(to_tsvector('simple', coalesce(text, '')), 'C')
                ) STORED);
            CREATE INDEX IF NOT EXISTS chunks_fts_search
                ON chunks_fts USING GIN(search_document);
            CREATE TABLE IF NOT EXISTS provenance (
                chunk_id TEXT PRIMARY KEY, blocks TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS corpus_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS corpus_generation (
                singleton BOOLEAN PRIMARY KEY DEFAULT TRUE CHECK(singleton),
                generation BIGINT NOT NULL DEFAULT 1);
            INSERT INTO corpus_generation(singleton,generation) VALUES(TRUE,1)
            ON CONFLICT(singleton) DO NOTHING;
            """
        )


def embedding_text(chunk: Chunk) -> str:
    return f"{chunk.title}\n{chunk.section}\n{chunk.text}".strip()


def corpus_signature(chunks: list[Chunk]) -> str:
    value = "\n".join(chunk.model_dump_json() for chunk in chunks)
    return hashlib.sha256(value.encode()).hexdigest()


def snapshot_path(database: str | Path | DatabaseTarget) -> Path:
    return database_target(database).vectors


def _chunks(database: str | Path | DatabaseTarget) -> list[Chunk]:
    with connect(database) as db:
        return [
            Chunk.model_validate_json(row[0])
            for row in db.execute("SELECT payload FROM chunks ORDER BY id")
        ]


@dataclass(frozen=True)
class _CorpusCache:
    chunks: list[Chunk]
    by_id: dict[str, Chunk]
    signature: str
    generation: tuple[int, int, int]
    extraction: dict[str, ExtractionQuality]
    reading_order: dict[str, int]
    content_kinds: dict[str, tuple[ContentKind, ...]]
    table_structures: dict[str, TableStructure]


class _PinnedEncoder:
    def __init__(self, backend: TextEmbedding, identity: dict):
        self._backend = backend
        self.model = backend.model
        self.paper_lens_identity = identity

    def embed(self, texts: list[str], **kwargs: Any) -> Any:
        return self._backend.embed(texts, **kwargs)


def _model_directory(repository: str, revision: str, files: tuple[str, ...]) -> Path:
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    cache = Path("data") / "index" / "models"

    def resolve(*, local_only: bool) -> str:
        path = snapshot_download(
            repo_id=repository,
            revision=revision,
            cache_dir=str(cache),
            allow_patterns=list(files),
            max_workers=1,
            local_files_only=local_only,
        )
        if not isinstance(path, str):
            raise IndexUnavailable("Pinned model resolution did not return a local directory")
        return path

    try:
        directory = resolve(local_only=True)
    except LocalEntryNotFoundError:
        directory = resolve(local_only=False)
    root = Path(directory)
    if not all((root / name).is_file() for name in files):
        root = Path(resolve(local_only=False))
    return root


def _artifact_identity(root: Path, repository: str, revision: str, files: tuple[str, ...]) -> dict:
    artifacts = {}
    for name in files:
        path = root / name
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        artifacts[name] = {"sha256": digest.hexdigest(), "bytes": path.stat().st_size}
    return {"repository": repository, "revision": revision, "artifacts": artifacts}


def load_encoder(model: str = MODEL, threads: int = 2) -> Any:
    from fastembed import TextEmbedding

    if model != MODEL:
        raise IndexUnavailable(f"No pinned artifact definition for {model}")
    root = _model_directory(ENCODER_REPOSITORY, ENCODER_REVISION, ENCODER_FILES)
    encoder = TextEmbedding(
        model_name=model,
        threads=threads,
        cache_dir=str(Path("data") / "index" / "models"),
        specific_model_path=str(root),
        local_files_only=True,
    )
    _tokenizer(encoder).no_truncation()
    identity = _artifact_identity(root, ENCODER_REPOSITORY, ENCODER_REVISION, ENCODER_FILES)
    return _PinnedEncoder(encoder, identity)


def _checked_identity(value: Any) -> dict:
    if not isinstance(value, dict):
        raise IndexUnavailable("Encoder requires an explicit paper_lens_identity artifact record")
    repository, revision = value.get("repository"), value.get("revision")
    artifacts = value.get("artifacts")
    if (
        not isinstance(repository, str)
        or not repository
        or not isinstance(revision, str)
        or not revision
        or not isinstance(artifacts, dict)
        or not artifacts
    ):
        raise IndexUnavailable("Invalid encoder artifact identity; rebuild the index")
    for name, artifact in artifacts.items():
        if (
            not isinstance(name, str)
            or not isinstance(artifact, dict)
            or not isinstance(artifact.get("sha256"), str)
            or not re.fullmatch(r"[a-f0-9]{64}", artifact["sha256"])
            or not isinstance(artifact.get("bytes"), int)
            or artifact["bytes"] < 0
        ):
            raise IndexUnavailable("Invalid encoder artifact hashes; rebuild the index")
    identity = {"repository": repository, "revision": revision, "artifacts": artifacts}
    fingerprint = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    if value.get("fingerprint", fingerprint) != fingerprint:
        raise IndexUnavailable("Encoder artifact fingerprint is corrupt; rebuild the index")
    return {**identity, "fingerprint": fingerprint}


def encoder_identity(encoder: Any) -> dict:
    """Injected encoders must explicitly identify their weights/tokenizer/config artifacts."""
    return _checked_identity(getattr(encoder, "paper_lens_identity", None))


def _tokenizer(encoder: Any) -> Tokenizer:
    from tokenizers import Tokenizer

    tokenizer = getattr(getattr(encoder, "model", None), "tokenizer", None)
    if not isinstance(tokenizer, Tokenizer):
        raise IndexUnavailable("Encoder backend has no supported token-counting interface")
    return tokenizer


def token_count(encoder: Any, text: str) -> int:
    return len(_tokenizer(encoder).encode(text).ids)


def _rerank_scores(reranker: Any, query: str, documents: list[str]) -> tuple[list[float], int]:
    if not hasattr(reranker, "model"):
        scores = list(reranker.rerank(query, documents))
        return [float(score) for score in scores], len(documents)

    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_str(_tokenizer(reranker).to_str())
    tokenizer.no_truncation()
    query_ids = tokenizer.encode(query, add_special_tokens=False).ids
    pair_overhead = len(tokenizer.encode(query, "", add_special_tokens=True).ids) - len(query_ids)
    window_size = 512 - len(query_ids) - pair_overhead
    if window_size <= 0:
        raise ValueError("Query exceeds the reranker's 512-token pair limit")

    windows: list[str] = []
    owners: list[int] = []
    for owner, document in enumerate(documents):
        document_ids = tokenizer.encode(document, add_special_tokens=False).ids
        if not document_ids:
            windows.append("")
            owners.append(owner)
            continue
        start = 0
        while start < len(document_ids):
            low, high = start + 1, min(len(document_ids), start + window_size)
            fitted: tuple[int, str] | None = None
            while low <= high:
                end = (low + high) // 2
                window = tokenizer.decode(document_ids[start:end])
                encoded = tokenizer.encode(query, window)
                if not encoded.overflowing and len(encoded.ids) <= 512:
                    fitted = end, window
                    low = end + 1
                else:
                    high = end - 1
            if fitted is None:
                raise IndexUnavailable("Reranker tokenizer could not preserve its token bound")
            end, window = fitted
            windows.append(window)
            owners.append(owner)
            if end >= len(document_ids):
                break
            overlap = min(64, max(1, (end - start) // 4))
            start = max(start + 1, end - overlap)

    window_scores = [float(score) for score in reranker.rerank(query, windows)]
    if len(window_scores) != len(windows) or not np.isfinite(window_scores).all():
        raise IndexUnavailable("Reranker returned invalid window scores")
    scores = [float("-inf")] * len(documents)
    for owner, score in zip(owners, window_scores, strict=True):
        scores[owner] = max(scores[owner], score)
    return scores, len(windows)


def _normalize(matrix: Any) -> np.ndarray:
    result = np.asarray(matrix, dtype=np.float32)
    if result.ndim != 2 or not np.isfinite(result).all():
        raise IndexUnavailable("Embedding matrix must be finite and two-dimensional")
    norms = np.linalg.norm(result, axis=1, keepdims=True)
    if np.any(norms <= 0):
        raise IndexUnavailable("Embedding matrix contains zero vectors")
    return result / norms


def _section_key(chunk: Chunk) -> str:
    return re.sub(r"\s*/\s*paragraph\s+\d+\s*$", "", chunk.section, flags=re.I).casefold()


def _retrieval_terms(text: str) -> set[str]:
    return {
        _RETRIEVAL_TERM_ALIASES.get(term, re.sub(r"s$", "", term))
        for term in re.findall(r"[^\W_]+", text.casefold(), flags=re.UNICODE)
        if len(term) > 2 and term not in _RETRIEVAL_STOPWORDS
    }


def _section_root(chunk: Chunk) -> str:
    return _section_key(chunk).split(" ::: ", 1)[0]


def _expand_scoped_dense_context(
    result: list[SearchHit],
    *,
    query: str,
    selected: dict[str, Chunk],
    reading_order: dict[str, int],
    dense_scores: dict[str, float],
    candidate_limit: int,
) -> tuple[list[SearchHit], dict]:
    """Use extra scoped slots for query-matched section continuity and outline coverage."""
    if len(result) <= CONTEXT_DIRECT_LIMIT or candidate_limit <= CONTEXT_DIRECT_LIMIT:
        return result, {}
    ordered_chunks = sorted(
        (chunk for chunk in selected.values() if chunk.id in reading_order),
        key=lambda chunk: reading_order[chunk.id],
    )
    chunks_by_section: dict[str, list[Chunk]] = {}
    chunks_by_root: dict[str, list[Chunk]] = {}
    for chunk in ordered_chunks:
        chunks_by_section.setdefault(_section_key(chunk), []).append(chunk)
        chunks_by_root.setdefault(_section_root(chunk), []).append(chunk)
    original_ids = [hit.chunk.id for hit in result]
    expanded = [hit.model_copy(deep=True) for hit in result[:CONTEXT_DIRECT_LIMIT]]
    included = {hit.chunk.id for hit in expanded}
    promoted: list[str] = []
    query_terms = _retrieval_terms(query)
    expansion_limit = min(candidate_limit, CONTEXT_DIRECT_LIMIT + CONTEXT_EXPANSION_LIMIT)
    anchors = [
        hit
        for hit in result
        if _retrieval_terms(_section_key(hit.chunk)) & query_terms and hit.chunk.id in reading_order
    ]

    def add(chunk: Chunk) -> bool:
        if chunk.id in included:
            return False
        expanded.append(
            SearchHit(
                chunk=chunk,
                score=dense_scores[chunk.id],
                scores={"dense": dense_scores[chunk.id]},
                reading_order=reading_order[chunk.id],
            )
        )
        included.add(chunk.id)
        promoted.append(chunk.id)
        return len(expanded) >= expansion_limit

    matched_sections: list[str] = []
    for anchor in anchors:
        section = _section_key(anchor.chunk)
        if section not in matched_sections:
            matched_sections.append(section)
        anchor_position = reading_order[anchor.chunk.id]
        for chunk in sorted(
            chunks_by_section.get(section, []),
            key=lambda chunk: (
                abs(reading_order[chunk.id] - anchor_position),
                reading_order[chunk.id],
            ),
        ):
            if add(chunk):
                break
        if len(expanded) >= expansion_limit:
            break

    matched_roots: list[str] = []
    if len(expanded) < expansion_limit:
        result_ranks = {hit.chunk.id: rank for rank, hit in enumerate(result, 1)}
        for anchor in anchors:
            root = _section_root(anchor.chunk)
            if root in matched_roots:
                continue
            matched_roots.append(root)
            sections: dict[str, list[Chunk]] = {}
            for chunk in chunks_by_root.get(root, []):
                sections.setdefault(_section_key(chunk), []).append(chunk)
            for section_chunks in sorted(
                sections.values(),
                key=lambda chunks: min(
                    (result_ranks.get(chunk.id, candidate_limit + 1) for chunk in chunks),
                    default=candidate_limit + 1,
                ),
            ):
                if add(section_chunks[0]):
                    break
            if len(expanded) >= expansion_limit:
                break
    for hit in result[CONTEXT_DIRECT_LIMIT:]:
        if hit.chunk.id not in included:
            expanded.append(hit.model_copy(deep=True))
            included.add(hit.chunk.id)
        if len(expanded) >= candidate_limit:
            break
    expanded = expanded[:candidate_limit]
    for rank, hit in enumerate(expanded, 1):
        contextual_score = 1 / (60 + rank)
        hit.scores["dense_context"] = contextual_score
        hit.score = contextual_score
    expanded_ids = {hit.chunk.id for hit in expanded}
    return expanded, {
        "policy": "single_scoped_paper_query_matched_section_outline",
        "direct_limit": CONTEXT_DIRECT_LIMIT,
        "expansion_limit": CONTEXT_EXPANSION_LIMIT,
        "matched_sections": matched_sections,
        "matched_roots": matched_roots,
        "promoted_ids": promoted,
        "displaced_ids": [chunk_id for chunk_id in original_ids if chunk_id not in expanded_ids],
    }


def build_embeddings(
    database: str | Path | DatabaseTarget,
    *,
    model: str = MODEL,
    encoder: Any = None,
    force: bool = False,
    previous_database: str | Path | DatabaseTarget | None = None,
) -> dict:
    """Publish one atomic NPZ containing vectors, ordered IDs and corpus fingerprint."""
    chunks = _chunks(database)
    if not chunks:
        raise IndexUnavailable("No parsed chunks; parse permitted PDFs first")
    path = snapshot_path(database)
    signature = corpus_signature(chunks)
    encoder = encoder if encoder is not None else load_encoder(model)
    identity = encoder_identity(encoder)
    if path.exists() and not force:
        index = RetrievalIndex(database, model=model)
        try:
            index._load_vectors(chunks, signature=signature)
            if index._manifest["encoder_identity"] == identity:
                return {"status": "unchanged", "chunks": len(chunks), "path": str(path)}
        except (IndexUnavailable, OSError, ValueError):
            pass
        finally:
            index.close()
    texts = [embedding_text(chunk) for chunk in chunks]
    if hasattr(encoder, "model"):
        if any(token_count(encoder, text) > 512 for text in texts):
            raise ValueError("Chunk exceeds the encoder's 512-token input limit; reparse")
    reuse: dict[str, Any] | None = None
    if previous_database is None:
        matrix = _normalize(list(encoder.embed(texts, batch_size=32)))
    else:
        previous = RetrievalIndex(previous_database, model=model)
        try:
            previous_corpus = previous._corpus()
            old_matrix = previous._load_vectors(
                previous_corpus.chunks, signature=previous_corpus.signature
            )
            if previous._manifest["encoder_identity"] != identity:
                raise IndexUnavailable("Cannot reuse vectors from different encoder artifacts")
            positions = {
                hashlib.sha256(embedding_text(chunk).encode()).digest(): position
                for position, chunk in enumerate(previous_corpus.chunks)
            }
            matrix = np.empty((len(chunks), old_matrix.shape[1]), dtype=np.float32)
            new_positions = []
            for position, text in enumerate(texts):
                old = positions.get(hashlib.sha256(text.encode()).digest())
                if (
                    old is not None
                    and embedding_text(previous_corpus.chunks[old]) == texts[position]
                ):
                    matrix[position] = old_matrix[old]
                else:
                    new_positions.append(position)
            if new_positions:
                encoded = _normalize(
                    list(
                        encoder.embed(
                            [texts[position] for position in new_positions], batch_size=32
                        )
                    )
                )
                if encoded.shape != (len(new_positions), old_matrix.shape[1]):
                    raise IndexUnavailable("Incremental embeddings changed dimension or row count")
                matrix[new_positions] = encoded
            previous._assert_generation(previous_corpus)
            reuse = {
                "previous_signature": previous_corpus.signature,
                "reused_chunks": len(chunks) - len(new_positions),
                "embedded_chunks": len(new_positions),
            }
        finally:
            previous.close()
    if matrix.shape[0] != len(chunks) or matrix.shape[1] < 1:
        raise IndexUnavailable("Encoder returned an unexpected number or dimension of vectors")
    manifest = {
        "version": SNAPSHOT_VERSION,
        "model": model,
        "dimension": matrix.shape[1],
        "signature": signature,
        "chunk_ids": [chunk.id for chunk in chunks],
        "encoder_identity": identity,
    }
    if reuse is not None:
        manifest["reuse"] = reuse
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.part")
    try:
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, vectors=matrix, manifest=json.dumps(manifest))
            stream.flush()
            os.fsync(stream.fileno())
        # Refuse publication if another process changed the corpus during the build.
        if corpus_signature(_chunks(database)) != signature:
            raise IndexUnavailable("Corpus changed during embedding; retry the index command")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return {
        "status": "built",
        "chunks": len(chunks),
        "version": SNAPSHOT_VERSION,
        "model": model,
        "dimension": matrix.shape[1],
        "signature": signature,
        "path": str(path),
        "encoder_identity": identity,
        "reuse": reuse,
    }


class RetrievalIndex:
    def __init__(
        self,
        database: str | Path | DatabaseTarget,
        *,
        model: str = MODEL,
        encoder: Any = None,
        reranker: Any = None,
        threads: int = 2,
        candidate_limit: int = 50,
    ):
        if not 1 <= candidate_limit <= 200:
            raise ValueError("Candidate limit must be between 1 and 200")
        self.database = database_target(database)
        self.model = model
        self._encoder = encoder
        self._reranker = reranker
        self.threads = threads
        self.candidate_limit = candidate_limit
        self._reranker_identity: dict | None = None
        self._lock = threading.RLock()
        self._vectors: np.ndarray | None = None
        self._manifest: dict = {}
        self._stamp: tuple | None = None
        self._encoder_identity: dict | None = None
        self._cache: _CorpusCache | None = None

    def close(self) -> None:
        with self._lock:
            self._cache = None
            self._vectors = None
            self._manifest = {}
            self._stamp = None
            self._encoder = None
            self._encoder_identity = None
            self._reranker = None
            self._reranker_identity = None

    def _generation(self) -> tuple[int, int, int]:
        with connect(self.database) as db:
            generation = db.execute(
                "SELECT generation FROM corpus_generation WHERE singleton"
            ).fetchone()
            papers = db.execute("SELECT COUNT(*) FROM papers").fetchone()
            chunks = db.execute("SELECT COUNT(*) FROM chunks").fetchone()
        if generation is None or papers is None or chunks is None:
            raise IndexUnavailable("PostgreSQL corpus metadata is unavailable")
        return int(generation[0]), int(papers[0]), int(chunks[0])

    def _corpus(self) -> _CorpusCache:
        with self._lock:
            generation = self._generation()
            if self._cache is None or self._cache.generation != generation:
                with connect(self.database) as db:
                    chunks = [
                        Chunk.model_validate_json(row[0])
                        for row in db.execute("SELECT payload FROM chunks ORDER BY id")
                    ]
                    extraction = {}
                    for key, payload in db.execute(
                        "SELECT key,value FROM corpus_meta WHERE key LIKE 'parse:%'"
                    ):
                        try:
                            report = json.loads(payload)
                            if not isinstance(report, dict):
                                raise ValueError("Extraction report must be an object")
                            if report.get("qualification") is not None:
                                extraction[key.removeprefix("parse:")] = ExtractionQuality(
                                    parser=report["parser"],
                                    paper_qualification=report["qualification"],
                                    warnings=report.get("extraction_flags", []),
                                )
                        except (ValueError, KeyError, TypeError) as error:
                            raise IndexUnavailable(
                                "Invalid source extraction qualification"
                            ) from error
                    locator_keys: dict[str, tuple[int, float, int]] = {}
                    content_kinds: dict[str, tuple[ContentKind, ...]] = {}
                    table_structures: dict[str, TableStructure] = {}
                    for chunk_id, payload in db.execute("SELECT chunk_id,blocks FROM provenance"):
                        try:
                            blocks = json.loads(payload)
                            first = blocks[0] if isinstance(blocks, list) and blocks else None
                            if isinstance(blocks, list):
                                observed: list[ContentKind] = []
                                for source_block in blocks:
                                    if not isinstance(source_block, dict):
                                        continue
                                    kind = source_block.get("kind")
                                    if kind in {"text", "table", "figure_caption"}:
                                        observed.append(kind)
                                kinds = tuple(dict.fromkeys(observed))
                                if kinds:
                                    content_kinds[chunk_id] = kinds
                                table_block = next(
                                    (
                                        source_block
                                        for source_block in blocks
                                        if isinstance(source_block, dict)
                                        and source_block.get("kind") == "table"
                                    ),
                                    None,
                                )
                                if isinstance(table_block, dict):
                                    try:
                                        table_structures[chunk_id] = TableStructure(
                                            caption=table_block.get("caption"),
                                            header=table_block["header"],
                                            rows=table_block["rows"],
                                            columns=table_block["columns"],
                                            data_row_start=table_block[
                                                "table_data_row_start"
                                            ],
                                            data_row_end=table_block["table_data_row_end"],
                                            selected_columns=table_block[
                                                "table_selected_columns"
                                            ],
                                            header_repeated=table_block[
                                                "table_header_repeated"
                                            ],
                                            column_sliced=table_block[
                                                "table_column_sliced"
                                            ],
                                        )
                                    except (KeyError, TypeError, ValueError):
                                        pass
                            if isinstance(first, dict):
                                page, block = first.get("page"), first.get("block")
                                if isinstance(page, int) and isinstance(block, int):
                                    bbox = first.get("bbox")
                                    top = (
                                        float(bbox[1])
                                        if isinstance(bbox, list)
                                        and len(bbox) == 4
                                        and isinstance(bbox[1], int | float)
                                        else float(block)
                                    )
                                    locator_keys[chunk_id] = (page, top, block)
                        except (TypeError, ValueError):
                            continue
                reading_order: dict[str, int] = {}
                chunks_by_paper: dict[str, list[Chunk]] = {}
                for chunk in chunks:
                    chunks_by_paper.setdefault(chunk.paper_id, []).append(chunk)
                for paper_chunks in chunks_by_paper.values():
                    paper_chunks.sort(
                        key=lambda chunk: (
                            locator_keys.get(
                                chunk.id,
                                (
                                    chunk.page_start or 1_000_000_000,
                                    1_000_000_000.0,
                                    1_000_000_000,
                                ),
                            ),
                            chunk.id,
                        )
                    )
                    reading_order.update(
                        {chunk.id: position for position, chunk in enumerate(paper_chunks)}
                    )
                cache = _CorpusCache(
                    chunks=chunks,
                    by_id={chunk.id: chunk for chunk in chunks},
                    signature=corpus_signature(chunks),
                    generation=generation,
                    extraction=extraction,
                    reading_order=reading_order,
                    content_kinds=content_kinds,
                    table_structures=table_structures,
                )
                if self._generation() != generation:
                    self._cache = None
                    raise IndexUnavailable("Corpus changed while loading; retry the request")
                self._cache = cache
            return self._cache

    def _assert_generation(self, corpus: _CorpusCache) -> None:
        with self._lock:
            if self._generation() != corpus.generation:
                self._cache = None
                raise IndexUnavailable("Corpus changed during retrieval; retry the request")

    def get_chunk(self, chunk_id: str) -> Chunk | None:
        with connect(self.database) as db:
            row = db.execute("SELECT payload FROM chunks WHERE id=?", (chunk_id,)).fetchone()
        return Chunk.model_validate_json(row[0]) if row else None

    def list_papers(self, limit: int = 50, offset: int = 0) -> list[Paper]:
        with connect(self.database) as db:
            rows = db.execute(
                "SELECT payload FROM papers ORDER BY id LIMIT ? OFFSET ?",
                (max(0, min(limit, 10000)), max(0, offset)),
            )
            return [Paper.model_validate_json(row[0]) for row in rows]

    def list_chunks(
        self,
        *,
        paper_id: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[Chunk]:
        clause, params = (" WHERE paper_id=?", [paper_id]) if paper_id is not None else ("", [])
        with connect(self.database) as db:
            rows = db.execute(
                "SELECT payload FROM chunks"
                + clause
                + " ORDER BY paper_id,(payload::jsonb->>'page_start')::INTEGER "
                "NULLS LAST,id LIMIT ? OFFSET ?",
                [*params, max(0, min(limit, 1000)), max(0, offset)],
            )
            return [Chunk.model_validate_json(row[0]) for row in rows]

    def stats(self) -> dict:
        corpus = self._corpus()
        with connect(self.database) as db:
            count_row = db.execute("SELECT count(*) FROM chunks").fetchone()
            indexed_row = db.execute("SELECT count(DISTINCT paper_id) FROM chunks").fetchone()
            if count_row is None or indexed_row is None:
                raise IndexUnavailable("PostgreSQL corpus counts are unavailable")
            count = count_row[0]
            indexed = indexed_row[0]
            papers = [
                Paper.model_validate_json(row[0])
                for row in db.execute("SELECT payload FROM papers")
            ]
            extra: dict[str, str] = dict(db.execute("SELECT key,value FROM corpus_meta"))
        self._assert_generation(corpus)
        statuses: dict[str, int] = {}
        topics: dict[str, int] = {}
        years: dict[str, int] = {}
        for paper in papers:
            statuses[paper.status] = statuses.get(paper.status, 0) + 1
            topics[paper.topic] = topics.get(paper.topic, 0) + 1
            years[paper.published[:4]] = years.get(paper.published[:4], 0) + 1
        try:
            self._load_vectors(corpus.chunks, signature=corpus.signature)
            dense = "ready"
        except (IndexUnavailable, OSError, ValueError) as error:
            dense = str(error)
        return {
            "papers": len(papers),
            "indexed_papers": indexed,
            "chunks": count,
            "statuses": statuses,
            "topics": topics,
            "years": years,
            "dense": dense,
            "model": self.model,
            "corpus_build": corpus_build_profile(),
            "encoder_identity": deepcopy(self._manifest.get("encoder_identity"))
            if dense == "ready"
            else None,
            "database": "postgresql",
            "vectors": str(snapshot_path(self.database)),
            "metadata": {
                "table": "corpus_meta",
                "paper_records": sum(key.startswith("paper:") for key in extra),
                "download_records": sum(key.startswith("download:") for key in extra),
                "parse_reports": sum(key.startswith("parse:") for key in extra),
                "selection_rule": json.loads(extra.get("selection_rule", "{}")),
            },
            "errors": [
                {"id": paper.id, "status": paper.status, "error": paper.error}
                for paper in papers
                if paper.error
            ][:50],
        }

    def _load_vectors(
        self,
        chunks: list[Chunk],
        *,
        signature: str | None = None,
    ) -> np.ndarray:
        path = snapshot_path(self.database)
        with self._lock:
            try:
                stat = path.stat()
            except FileNotFoundError as error:
                raise IndexUnavailable("Dense snapshot missing; run the index command") from error
            signature = signature if signature is not None else corpus_signature(chunks)
            stamp = (
                stat.st_dev,
                stat.st_ino,
                stat.st_mtime_ns,
                stat.st_ctime_ns,
                stat.st_size,
                signature,
            )
            if self._vectors is not None and stamp == self._stamp:
                return self._vectors
            try:
                with np.load(path, allow_pickle=False) as data:
                    manifest = json.loads(str(data["manifest"]))
                    vectors = np.array(data["vectors"], dtype=np.float32)
                expected = [chunk.id for chunk in chunks]
                identity = _checked_identity(manifest["encoder_identity"])
                if (
                    manifest["version"] != SNAPSHOT_VERSION
                    or manifest["model"] != self.model
                    or manifest["signature"] != signature
                    or manifest["chunk_ids"] != expected
                    or manifest["encoder_identity"] != identity
                    or vectors.ndim != 2
                    or vectors.shape != (len(chunks), manifest["dimension"])
                    or manifest["dimension"] < 1
                    or not np.isfinite(vectors).all()
                    or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4)
                ):
                    raise ValueError("manifest or matrix mismatch")
                current = path.stat()
                if (
                    current.st_dev,
                    current.st_ino,
                    current.st_mtime_ns,
                    current.st_ctime_ns,
                    current.st_size,
                ) != stamp[:-1]:
                    raise ValueError("snapshot changed while loading")
            except (KeyError, ValueError, OSError, TypeError, EOFError, BadZipFile) as error:
                raise IndexUnavailable(f"Invalid dense snapshot; rebuild index: {error}") from error
            self._manifest, self._vectors, self._stamp = manifest, vectors, stamp
            return vectors

    def search(
        self,
        query: str,
        *,
        mode: str = "bm25",
        limit: int = 8,
        paper_ids: list[str] | None = None,
    ) -> list[SearchHit]:
        return self.retrieve(query, mode=mode, limit=limit, paper_ids=paper_ids).hits

    def _lexical_candidates(
        self,
        query: str,
        *,
        allowed: set[str] | None,
        limit: int,
    ) -> list[tuple[str, float]]:
        # Quote each alphanumeric token, never pass user FTS operators or punctuation.
        tokens = _lexical_tokens(query)
        if not tokens or allowed == set():
            return []
        expression = " | ".join(tokens)
        clause, params = "", [expression]
        parameters: list[Any] = params
        if allowed is not None:
            clause = " AND c.paper_id = ANY(?)"
            parameters.append(sorted(allowed))
        with connect(self.database) as db:
            rows = db.execute(
                "WITH query AS (SELECT to_tsquery('simple', ?) AS value) "
                "SELECT f.id,ts_rank_cd(f.search_document,query.value,32) AS rank "
                "FROM chunks_fts f JOIN chunks c ON c.id=f.id CROSS JOIN query "
                "WHERE f.search_document @@ query.value"
                + clause
                + " ORDER BY rank DESC,f.id LIMIT ?",
                [*parameters, limit],
            )
            return [(row[0], float(row[1])) for row in rows]

    def retrieve(
        self,
        query: str,
        *,
        mode: str = "bm25",
        limit: int = 8,
        paper_ids: list[str] | None = None,
    ) -> RetrievalResult:
        started = time.perf_counter()
        if mode == "lexical":
            mode = "bm25"
        if mode not in {"bm25", "dense", "hybrid", "rerank"}:
            raise ValueError(f"Unknown retrieval mode: {mode}")
        if not query.strip() or limit <= 0:
            return RetrievalResult(hits=[])
        limit = min(limit, 50)
        candidates = max(limit, self.candidate_limit)
        timings: dict[str, float] = {}
        corpus = self._corpus()
        chunks = corpus.chunks
        allowed = set(paper_ids) if paper_ids is not None else None
        selected = (
            corpus.by_id
            if allowed is None
            else {chunk.id: chunk for chunk in chunks if chunk.paper_id in allowed}
        )
        lists: list[tuple[str, list[tuple[str, float]]]] = []
        dense_scores: dict[str, float] = {}
        if mode != "dense":
            before = time.perf_counter()
            lexical = self._lexical_candidates(query, allowed=allowed, limit=candidates)
            self._assert_generation(corpus)
            lists.append(("bm25", lexical))
            timings["bm25_seconds"] = time.perf_counter() - before
        if mode != "bm25":
            before = time.perf_counter()
            matrix = self._load_vectors(chunks, signature=corpus.signature)
            with self._lock:
                if self._encoder is None:
                    try:
                        self._encoder = load_encoder(self.model, self.threads)
                    except Exception as error:
                        raise IndexUnavailable(f"Dense encoder unavailable: {error}") from error
                if self._encoder_identity is None:
                    self._encoder_identity = encoder_identity(self._encoder)
                if self._encoder_identity != self._manifest["encoder_identity"]:
                    raise IndexUnavailable(
                        "Dense encoder artifacts differ from snapshot; rebuild index"
                    )
                text = QUERY_PREFIX + query
                if hasattr(self._encoder, "model"):
                    encoded = _tokenizer(self._encoder).encode(text)
                    if encoded.overflowing or len(encoded.ids) > 512:
                        raise ValueError(
                            "Query exceeds the encoder's 512-token limit or would be truncated"
                        )
                try:
                    vector = _normalize(list(self._encoder.embed([text])))[0]
                except Exception as error:
                    raise IndexUnavailable(f"Dense encoding failed: {error}") from error
            if vector.shape != (matrix.shape[1],):
                raise IndexUnavailable("Query embedding dimension differs from snapshot")
            indices = [i for i, chunk in enumerate(chunks) if chunk.id in selected]
            # einsum avoids an unbounded threaded BLAS pool for this matrix-vector reduction.
            scores = np.einsum("ij,j->i", matrix[indices], vector, optimize=False)
            dense_scores = {
                chunks[index].id: float(scores[position]) for position, index in enumerate(indices)
            }
            order = sorted(
                range(len(indices)), key=lambda i: (-float(scores[i]), chunks[indices[i]].id)
            )[:candidates]
            lists.append(("dense", [(chunks[indices[i]].id, float(scores[i])) for i in order]))
            timings["dense_seconds"] = time.perf_counter() - before
        before = time.perf_counter()
        merged: dict[str, SearchHit] = {}
        for name, ranking in lists:
            for rank, (chunk_id, score) in enumerate(ranking, 1):
                if chunk_id not in selected:
                    raise IndexUnavailable("Corpus changed during search; retry the request")
                hit = merged.setdefault(
                    chunk_id,
                    SearchHit(
                        chunk=selected[chunk_id],
                        score=0,
                        scores={},
                        reading_order=corpus.reading_order.get(chunk_id),
                    ),
                )
                hit.scores[name] = score
                hit.score += 1 / (60 + rank) if len(lists) > 1 else score
        result = sorted(merged.values(), key=lambda hit: (-hit.score, hit.chunk.id))[:candidates]
        context_expansion: dict[str, Any] = {}
        if (
            mode == "dense"
            and limit > CONTEXT_DIRECT_LIMIT
            and allowed is not None
            and len(allowed) == 1
        ):
            result, context_expansion = _expand_scoped_dense_context(
                result,
                query=query,
                selected=selected,
                reading_order=corpus.reading_order,
                dense_scores=dense_scores,
                candidate_limit=candidates,
            )
        candidate_ids = [hit.chunk.id for hit in result]
        timings["fusion_seconds"] = time.perf_counter() - before
        rerank_windows = 0
        if mode == "rerank" and result:
            before = time.perf_counter()
            with self._lock:
                if self._reranker is None:
                    try:
                        from fastembed.rerank.cross_encoder import TextCrossEncoder

                        root = _model_directory(RERANKER, RERANKER_REVISION, RERANKER_FILES)
                        identity = _checked_identity(
                            _artifact_identity(root, RERANKER, RERANKER_REVISION, RERANKER_FILES)
                        )
                        reranker = TextCrossEncoder(
                            model_name=RERANKER,
                            threads=self.threads,
                            cache_dir=str(Path("data") / "index" / "models"),
                            specific_model_path=str(root),
                            local_files_only=True,
                        )
                        self._reranker = reranker
                        self._reranker_identity = identity
                    except Exception as error:
                        raise IndexUnavailable(f"Reranker unavailable: {error}") from error
                documents = [embedding_text(hit.chunk) for hit in result]
                try:
                    scores, rerank_windows = _rerank_scores(self._reranker, query, documents)
                except Exception as error:
                    raise IndexUnavailable(f"Reranking failed: {error}") from error
            if len(scores) != len(result) or not np.isfinite(scores).all():
                raise IndexUnavailable("Reranker returned invalid scores")
            for hit, score in zip(result, scores, strict=True):
                hit.score = float(score)
                hit.scores["rerank"] = float(score)
            result.sort(key=lambda hit: (-hit.score, hit.chunk.id))
            timings["rerank_seconds"] = time.perf_counter() - before
        self._assert_generation(corpus)
        hits = [hit.model_copy(deep=True) for hit in result[:limit]]
        for hit in hits:
            kinds = corpus.content_kinds.get(hit.chunk.id, ("text",))
            hit.content_kinds = list(kinds)
            hit.visual_content_interpreted = "figure_caption" not in kinds
            hit.table_structure = corpus.table_structures.get(hit.chunk.id)
            quality = corpus.extraction.get(hit.chunk.paper_id)
            if quality is not None:
                warnings = []
                for warning in quality.warnings:
                    page = re.match(r"page:(\d+):", warning)
                    if (
                        page is None
                        or hit.chunk.page_start is None
                        or hit.chunk.page_start
                        <= int(page[1])
                        <= (hit.chunk.page_end or hit.chunk.page_start)
                    ):
                        warnings.append(warning)
                hit.extraction = quality.model_copy(
                    update={"warnings": warnings[:8], "omitted_warnings": max(0, len(warnings) - 8)}
                )
        timings["total_seconds"] = time.perf_counter() - started
        return RetrievalResult(
            hits=hits,
            trace={
                "mode": mode,
                "candidate_limit": candidates,
                "result_limit": limit,
                "branch_counts": {name: len(ranking) for name, ranking in lists},
                "branch_candidate_ids": {
                    name: [chunk_id for chunk_id, _ in ranking] for name, ranking in lists
                },
                "candidate_ids": candidate_ids,
                "context_expansion": context_expansion or None,
                "reranked_count": len(candidate_ids) if mode == "rerank" else 0,
                "rerank_windows": rerank_windows if mode == "rerank" else 0,
                "reranker_identity": deepcopy(self._reranker_identity)
                if mode == "rerank"
                else None,
                "timings": timings,
            },
        )
