import hashlib
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest

from paper_lens.ingest import save_paper
from paper_lens.models import Chunk, Paper, SearchHit
from paper_lens.releases import _clone_database
from paper_lens.retrieval import (
    QUERY_PREFIX,
    IndexUnavailable,
    RetrievalIndex,
    _expand_scoped_dense_context,
    build_embeddings,
    connect,
    database_target,
    embedding_text,
    initialize,
    lexical_text,
    snapshot_path,
    token_count,
)


class Encoder:
    def __init__(self, weights=b"fixture-weights"):
        self.calls = 0
        self.identity_reads = 0
        self.identity = {
            "repository": "test/encoder",
            "revision": "fixture",
            "artifacts": {
                "model.onnx": {
                    "sha256": hashlib.sha256(weights).hexdigest(),
                    "bytes": len(weights),
                },
            },
        }

    @property
    def paper_lens_identity(self):
        self.identity_reads += 1
        return self.identity

    def embed(self, texts, **kwargs):
        self.calls += 1
        return [[1.0, 0.0] if "retrieval" in text.lower() else [0.0, 1.0] for text in texts]


@pytest.fixture
def corpus(monkeypatch):
    root = Path(__file__).resolve().parents[1] / "data" / "index" / f"test-{uuid4().hex}"
    root.mkdir(parents=True)
    database = root / "corpus.postgres"
    indices = []
    original_init = RetrievalIndex.__init__

    def track_index(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        indices.append(self)

    monkeypatch.setattr(RetrievalIndex, "__init__", track_index)
    initialize(database)
    for number, text in enumerate(["retrieval ranking evidence", "efficient adaptation tuning"], 1):
        paper = Paper(
            id=f"p{number}",
            title=f"Study {number}",
            source_url=f"https://arxiv.org/abs/{number}",
            license="https://creativecommons.org/licenses/by/4.0/",
            status="parsed",
        )
        chunk = Chunk(
            id=f"c{number}",
            paper_id=paper.id,
            title=paper.title,
            text=text,
            page_start=1,
            page_end=1,
            source_url=paper.source_url,
            license=paper.license,
        )
        save_paper(database, paper)
        with connect(database) as db:
            db.execute(
                "INSERT INTO chunks VALUES (?,?,?)",
                (chunk.id, chunk.paper_id, chunk.model_dump_json()),
            )
            db.execute(
                "INSERT INTO chunks_fts VALUES (?,?,?,?)",
                (chunk.id, chunk.title, chunk.section, chunk.text),
            )
    try:
        yield database
    finally:
        for index in indices:
            index.close()
        shutil.rmtree(root)


def test_scoped_ranking_prefers_content_over_repeated_paper_titles(corpus):
    template = RetrievalIndex(corpus).get_chunk("c1")
    target = template.model_copy(update={"id": "target", "text": "detail " * 200 + "baseline"})
    distractors = [
        template.model_copy(
            update={
                "id": f"distractor-{number}",
                "paper_id": "p2",
                "title": "Unrelated discussion",
                "text": "baseline",
            }
        )
        for number in range(20)
    ]
    with connect(corpus) as db:
        for chunk in [target, *distractors]:
            db.execute(
                "INSERT INTO chunks VALUES (?,?,?)",
                (chunk.id, chunk.paper_id, chunk.model_dump_json()),
            )
            db.execute(
                "INSERT INTO chunks_fts VALUES (?,?,?,?)",
                (chunk.id, chunk.title, chunk.section, chunk.text),
            )
    index = RetrievalIndex(corpus)
    assert index.search("Study", mode="bm25", paper_ids=["p1"])
    assert index.search("Study baseline", mode="bm25", paper_ids=["p1"])[0].chunk.id == "target"


def test_lexical_search_matches_hyphenated_and_collapsed_technical_names(corpus):
    with connect(corpus) as db:
        db.execute(
            "UPDATE chunks_fts SET text=? WHERE id=?",
            (lexical_text("tfidf prompt hallucinated score"), "c1"),
        )
        template = RetrievalIndex(corpus).get_chunk("c2")
        for number in range(8):
            chunk = template.model_copy(update={"id": f"common-{number}"})
            db.execute(
                "INSERT INTO chunks VALUES (?,?,?)",
                (chunk.id, chunk.paper_id, chunk.model_dump_json()),
            )
            db.execute(
                "INSERT INTO chunks_fts VALUES (?,?,?,?)",
                (
                    chunk.id,
                    chunk.title,
                    chunk.section,
                    lexical_text("which model has the lowest score"),
                ),
            )
    hits = RetrievalIndex(corpus).search(
        "Which TF-IDF prompt and model has the lowest hallucinated score?",
        mode="lexical",
        limit=2,
    )
    assert hits[0].chunk.id == "c1"


def test_extraction_notes_follow_selected_pages_without_changing_corpus_chunks(corpus):
    index = RetrievalIndex(corpus)
    before = index.search("retrieval", mode="bm25")[0]
    with connect(corpus) as db:
        db.execute(
            "INSERT INTO corpus_meta VALUES (?,?)",
            (
                "parse:p1",
                json.dumps(
                    {
                        "parser": "native-tables-ocr-v6",
                        "qualification": "partial",
                        "extraction_flags": [
                            "page:1:table_text_coverage_unqualified",
                            "page:9:ocr_unavailable",
                        ],
                    }
                ),
            ),
        )
    after = index.search("retrieval", mode="bm25")[0]
    assert after.chunk == before.chunk
    assert after.score == before.score
    assert after.extraction.paper_qualification == "partial"
    assert after.extraction.warnings == ["page:1:table_text_coverage_unqualified"]
    after.extraction.warnings.append("client-side mutation")
    assert index.search("retrieval", mode="bm25")[0].extraction.warnings == [
        "page:1:table_text_coverage_unqualified"
    ]


def test_retrieval_exposes_figure_caption_as_uninterpreted_visual_evidence(corpus):
    with connect(corpus) as db:
        db.execute(
            "INSERT INTO provenance VALUES (?,?)",
            (
                "c1",
                json.dumps(
                    [
                        {
                            "page": 1,
                            "block": 2,
                            "bbox": [60, 100, 500, 140],
                            "kind": "figure_caption",
                            "visual_content_interpreted": False,
                        }
                    ]
                ),
            ),
        )
    hit = RetrievalIndex(corpus).search("retrieval", mode="bm25", limit=1)[0]
    assert hit.content_kinds == ["figure_caption"]
    assert hit.visual_content_interpreted is False


def test_retrieval_exposes_table_row_and_column_coordinates(corpus):
    with connect(corpus) as db:
        db.execute(
            "INSERT INTO provenance VALUES (?,?)",
            (
                "c1",
                json.dumps(
                    [
                        {
                            "page": 1,
                            "block": -1,
                            "bbox": [60, 100, 500, 300],
                            "kind": "table",
                            "caption": "Table 1: Retrieval quality",
                            "header": ["Method", "Recall", "Latency"],
                            "rows": 8,
                            "columns": 3,
                            "table_data_row_start": 3,
                            "table_data_row_end": 5,
                            "table_selected_columns": [1, 2, 3],
                            "table_header_repeated": True,
                            "table_column_sliced": False,
                        }
                    ]
                ),
            ),
        )
    hit = RetrievalIndex(corpus).search("retrieval", mode="bm25", limit=1)[0]
    assert hit.content_kinds == ["table"]
    assert hit.table_structure is not None
    assert hit.table_structure.caption == "Table 1: Retrieval quality"
    assert hit.table_structure.header == ["Method", "Recall", "Latency"]
    assert hit.table_structure.data_row_start == 3
    assert hit.table_structure.data_row_end == 5
    assert hit.table_structure.selected_columns == [1, 2, 3]


def test_search_hits_derive_reading_order_from_pdf_provenance(corpus):
    template = RetrievalIndex(corpus).get_chunk("c1")
    assert template is not None
    table = template.model_copy(
        update={"id": "hash-z", "text": "retrieval evidence from a lower table"}
    )
    later = template.model_copy(
        update={"id": "hash-a", "text": "retrieval evidence from a later block"}
    )
    with connect(corpus) as db:
        for chunk in (table, later):
            db.execute(
                "INSERT INTO chunks VALUES (?,?,?)",
                (chunk.id, chunk.paper_id, chunk.model_dump_json()),
            )
            db.execute(
                "INSERT INTO chunks_fts VALUES (?,?,?,?)",
                (chunk.id, chunk.title, chunk.section, chunk.text),
            )
        db.executemany(
            "INSERT INTO provenance VALUES (?,?)",
            [
                (
                    "hash-z",
                    json.dumps([{"page": 1, "block": -1, "bbox": [0, 200, 100, 250]}]),
                ),
                ("c1", json.dumps([{"page": 1, "block": 5, "bbox": [0, 100, 100, 150]}])),
                ("hash-a", json.dumps([{"page": 2, "block": 1, "bbox": [0, 50, 100, 80]}])),
            ],
        )
    hits = RetrievalIndex(corpus).search(
        "retrieval evidence", mode="bm25", limit=10, paper_ids=["p1"]
    )
    orders = {hit.chunk.id: hit.reading_order for hit in hits}
    assert orders["c1"] < orders["hash-z"] < orders["hash-a"]


def test_lexical_is_literal_thread_safe_and_needs_no_encoder(corpus):
    index = RetrievalIndex(corpus)
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(
            executor.map(
                lambda _: index.search('retrieval" OR NEAR(*): -"hello', mode="lexical"),
                range(8),
            )
        )
    assert all(result[0].chunk.id == "c1" for result in results)
    assert index.search('":*()', mode="lexical") == []
    assert index.search("retrieval", mode="lexical", paper_ids=["p2"]) == []
    assert index.get_chunk("c1").page_start == 1
    assert index.get_chunk("missing") is None
    assert len(index.list_papers(limit=1, offset=1)) == 1
    assert index.list_chunks(paper_id="p2")[0].id == "c2"
    assert len(index.list_chunks(limit=1, offset=1)) == 1
    assert index.stats()["chunks"] == 2
    profile = index.stats()["corpus_build"]
    assert profile["chunking"]["target_tokens"] == 350
    assert profile["chunking"]["overlap_tokens"] == 0
    assert profile["chunking"]["embedding_input_limit_tokens"] == 512
    assert profile["chunking"]["table_split"] == ("standalone_caption_header_repeated_row_aligned")
    assert profile["chunking"]["figure_handling"] == ("caption_only_visual_content_uninterpreted")
    assert profile["provenance"]["locator_fields"] == ["page", "block", "bbox"]
    with pytest.raises(IndexUnavailable, match="missing"):
        index.search("retrieval", mode="hybrid")


def _copy_snapshot(database, target):
    _clone_database(database_target(database), database_target(target))
    shutil.copyfile(snapshot_path(database), snapshot_path(target))


def test_incremental_embeddings_reuse_only_identical_inputs(corpus, tmp_path):
    build_embeddings(corpus, encoder=Encoder())
    previous = tmp_path / "previous.postgres"
    _copy_snapshot(corpus, previous)
    with connect(corpus) as db:
        value = Chunk.model_validate_json(
            db.execute("SELECT payload FROM chunks WHERE id='c1'").fetchone()[0]
        )
        value.text = "A changed measurement with no earlier ranking term."
        db.execute("UPDATE chunks SET payload=? WHERE id='c1'", (value.model_dump_json(),))
    encoder = Encoder()
    result = build_embeddings(corpus, encoder=encoder, previous_database=previous)
    assert result["reuse"]["reused_chunks"] == 1
    assert result["reuse"]["embedded_chunks"] == 1
    assert encoder.calls == 1
    with np.load(snapshot_path(corpus), allow_pickle=False) as data:
        assert np.array_equal(data["vectors"][0], [0, 1])


def test_incremental_metadata_change_needs_no_new_inference(corpus, tmp_path):
    build_embeddings(corpus, encoder=Encoder())
    previous = tmp_path / "previous.postgres"
    _copy_snapshot(corpus, previous)
    with connect(corpus) as db:
        value = Chunk.model_validate_json(
            db.execute("SELECT payload FROM chunks WHERE id='c1'").fetchone()[0]
        )
        value.page_start = value.page_end = 2
        db.execute("UPDATE chunks SET payload=? WHERE id='c1'", (value.model_dump_json(),))
    encoder = Encoder()
    result = build_embeddings(corpus, encoder=encoder, previous_database=previous)
    assert result["reuse"]["reused_chunks"] == 2
    assert result["reuse"]["embedded_chunks"] == encoder.calls == 0
    with pytest.raises(IndexUnavailable, match="different encoder"):
        build_embeddings(
            corpus, encoder=Encoder(weights=b"different"), previous_database=previous, force=True
        )


def test_incremental_embeddings_survive_content_locator_id_changes(corpus, tmp_path):
    build_embeddings(corpus, encoder=Encoder())
    previous = tmp_path / "previous.postgres"
    _copy_snapshot(corpus, previous)
    with connect(corpus) as db:
        rows = list(db.execute("SELECT id,payload FROM chunks"))
        for old_id, payload in rows:
            value = Chunk.model_validate_json(payload)
            value.id = f"new-parser-{old_id}"
            db.execute(
                "UPDATE chunks SET id=?,payload=? WHERE id=?",
                (value.id, value.model_dump_json(), old_id),
            )
    encoder = Encoder()
    result = build_embeddings(corpus, encoder=encoder, previous_database=previous)
    assert result["reuse"]["reused_chunks"] == 2
    assert result["reuse"]["embedded_chunks"] == encoder.calls == 0


def test_dense_hybrid_filters_dedup_and_snapshot_resume(corpus):
    encoder = Encoder()
    assert build_embeddings(corpus, encoder=encoder)["status"] == "built"
    assert encoder.calls == 1
    assert build_embeddings(corpus, encoder=encoder)["status"] == "unchanged"
    assert encoder.calls == 1
    index = RetrievalIndex(corpus, encoder=encoder)
    for mode in ("bm25", "lexical", "dense", "hybrid"):
        hits = index.search("retrieval", mode=mode)
        assert hits[0].chunk.id == "c1"
        assert len({hit.chunk.id for hit in hits}) == len(hits)
        filtered = index.search("retrieval", mode=mode, paper_ids=["p2"])
        assert all(hit.chunk.paper_id == "p2" for hit in filtered)
        assert index.search("retrieval", mode=mode, paper_ids=[]) == []
    hit = index.search("retrieval", mode="hybrid")[0]
    assert set(hit.scores) == {"bm25", "dense"}
    assert hit.score == pytest.approx(2 / 61)


@pytest.mark.parametrize("damage", ["ids", "dimension", "model", "vectors", "corpus", "identity"])
def test_snapshot_mismatch_is_explicit(corpus, damage):
    build_embeddings(corpus, encoder=Encoder())
    path = snapshot_path(corpus)
    with np.load(path, allow_pickle=False) as data:
        manifest = json.loads(str(data["manifest"]))
        vectors = np.array(data["vectors"])
    if damage == "ids":
        manifest["chunk_ids"].reverse()
    elif damage == "dimension":
        manifest["dimension"] = 100
    elif damage == "model":
        manifest["model"] = "different-model"
    elif damage == "vectors":
        vectors[0, 0] = float("nan")
    elif damage == "identity":
        manifest["encoder_identity"]["artifacts"]["model.onnx"]["sha256"] = "0" * 64
    else:
        with connect(corpus) as db:
            db.execute("DELETE FROM chunks WHERE id='c2'")
    with path.open("wb") as stream:
        np.savez(stream, vectors=vectors, manifest=json.dumps(manifest))
    index = RetrievalIndex(corpus, encoder=Encoder())
    with pytest.raises(IndexUnavailable, match="rebuild"):
        index.search("retrieval", mode="dense")
    assert index.search("retrieval", mode="lexical")[0].chunk.id == "c1"


def test_rerank_is_explicit_and_retains_stage_scores(corpus):
    class Reranker:
        def rerank(self, query, documents):
            return list(range(len(documents)))

    build_embeddings(corpus, encoder=Encoder())
    index = RetrievalIndex(corpus, encoder=Encoder(), reranker=Reranker())
    hits = index.search("retrieval", mode="rerank")
    assert hits[0].chunk.id == "c2"
    assert "rerank" in hits[0].scores
    assert len(hits) == 2


def test_candidate_pool_is_independent_of_display_limit_and_reaches_late_evidence(corpus):
    template = RetrievalIndex(corpus).get_chunk("c1")
    with connect(corpus) as db:
        for number in range(40):
            chunk = template.model_copy(
                update={
                    "id": f"extra-{number:02}",
                    "text": "retrieval ranking evidence" + (" needle" if number == 39 else ""),
                }
            )
            db.execute(
                "INSERT INTO chunks VALUES (?,?,?)",
                (chunk.id, chunk.paper_id, chunk.model_dump_json()),
            )
            db.execute(
                "INSERT INTO chunks_fts VALUES (?,?,?,?)",
                (chunk.id, chunk.title, chunk.section, chunk.text),
            )
    build_embeddings(corpus, encoder=Encoder())

    class Reranker:
        def rerank(self, query, documents):
            return [float("needle" in document) for document in documents]

    index = RetrievalIndex(corpus, encoder=Encoder(), reranker=Reranker())
    small = index.retrieve("retrieval", mode="rerank", limit=1)
    larger = index.retrieve("retrieval", mode="rerank", limit=8)
    assert small.hits[0].chunk.id == "extra-39"
    assert small.hits == larger.hits[:1]
    assert small.trace["candidate_ids"] == larger.trace["candidate_ids"]
    assert small.trace["branch_counts"] == {"bm25": 41, "dense": 42}
    assert small.trace["reranked_count"] == 42
    for mode in ("bm25", "dense", "hybrid"):
        assert (
            index.search("retrieval", mode=mode, limit=1)
            == index.search("retrieval", mode=mode, limit=8)[:1]
        )


def test_scoped_dense_uses_extra_context_slots_for_same_section_neighbors(corpus):
    template = RetrievalIndex(corpus).get_chunk("c1")
    assert template is not None
    additions = []
    for number in range(6):
        additions.append(
            template.model_copy(
                update={
                    "id": f"direct-{number:02}",
                    "text": "retrieval ranking evidence",
                    "section": f"Other / paragraph {number + 1}",
                    "page_start": number + 1,
                    "page_end": number + 1,
                }
            )
        )
    additions.extend(
        [
            template.model_copy(
                update={
                    "id": "section-anchor",
                    "text": "retrieval ranking evidence",
                    "section": "Retrieval Methods / paragraph 20",
                    "page_start": 20,
                    "page_end": 20,
                }
            ),
            template.model_copy(
                update={
                    "id": "section-neighbor",
                    "text": "The adjacent paragraph contains the supporting detail.",
                    "section": "Retrieval Methods / paragraph 21",
                    "page_start": 21,
                    "page_end": 21,
                }
            ),
        ]
    )
    with connect(corpus) as db:
        for chunk in additions:
            db.execute(
                "INSERT INTO chunks VALUES (?,?,?)",
                (chunk.id, chunk.paper_id, chunk.model_dump_json()),
            )
            db.execute(
                "INSERT INTO chunks_fts VALUES (?,?,?,?)",
                (chunk.id, chunk.title, chunk.section, chunk.text),
            )
    build_embeddings(corpus, encoder=Encoder())
    index = RetrievalIndex(corpus, encoder=Encoder())

    top_eight = index.retrieve("retrieval", mode="dense", limit=8, paper_ids=["p1"])
    expanded = index.retrieve("retrieval", mode="dense", limit=16, paper_ids=["p1"])
    unscoped = index.retrieve("retrieval", mode="dense", limit=16)

    assert [hit.chunk.id for hit in expanded.hits[:8]] == [hit.chunk.id for hit in top_eight.hits]
    assert expanded.hits[8].chunk.id == "section-neighbor"
    assert expanded.hits[8].scores["dense_context"] < expanded.hits[7].scores["dense_context"]
    assert expanded.trace["context_expansion"]["promoted_ids"] == ["section-neighbor"]
    assert unscoped.trace["context_expansion"] is None
    assert all(hit.chunk.paper_id == "p1" for hit in expanded.hits)


def test_scoped_dense_context_matches_concepts_and_covers_section_outline():
    chunks = [
        Chunk(
            id=f"direct-{number}",
            paper_id="paper",
            title="Paper",
            text=f"Direct result {number}.",
            section=("The Background" if number == 0 else f"Results {number}") + " / paragraph 1",
            source_url="https://example.org/paper",
        )
        for number in range(8)
    ]
    chunks.extend(
        [
            Chunk(
                id="model",
                paper_id="paper",
                title="Paper",
                text="Model overview.",
                section="Model / paragraph 9",
                source_url="https://example.org/paper",
            ),
            Chunk(
                id="extractor",
                paper_id="paper",
                title="Paper",
                text="Extractor details.",
                section="Model ::: Extractor / paragraph 10",
                source_url="https://example.org/paper",
            ),
            Chunk(
                id="decoder",
                paper_id="paper",
                title="Paper",
                text="Decoder details.",
                section="Model ::: Extractor ::: Decoder / paragraph 11",
                source_url="https://example.org/paper",
            ),
            Chunk(
                id="abstractor",
                paper_id="paper",
                title="Paper",
                text="Abstractor details.",
                section="Model ::: Abstractor / paragraph 12",
                source_url="https://example.org/paper",
            ),
            Chunk(
                id="background-detail",
                paper_id="paper",
                title="Paper",
                text="Unrelated background detail.",
                section="The Background / paragraph 13",
                source_url="https://example.org/paper",
            ),
        ]
    )
    reading_order = {chunk.id: position for position, chunk in enumerate(chunks)}
    scores = {chunk.id: 1 - position / 100 for position, chunk in enumerate(chunks)}
    ranking = [
        SearchHit(
            chunk=chunk,
            score=scores[chunk.id],
            scores={"dense": scores[chunk.id]},
            reading_order=reading_order[chunk.id],
        )
        for chunk in chunks
    ]

    expanded, trace = _expand_scoped_dense_context(
        ranking,
        query="What's the method used here?",
        selected={chunk.id: chunk for chunk in chunks},
        reading_order=reading_order,
        dense_scores=scores,
        candidate_limit=16,
    )

    assert [hit.chunk.id for hit in expanded[:8]] == [f"direct-{number}" for number in range(8)]
    assert {"model", "extractor", "decoder", "abstractor"} <= {hit.chunk.id for hit in expanded[8:]}
    assert trace["matched_roots"] == ["model"]
    assert "background-detail" not in trace["promoted_ids"]


def test_scoped_dense_context_round_robins_broad_section_anchors():
    chunks = [
        Chunk(
            id=f"direct-{number}",
            paper_id="paper",
            title="Paper",
            text=f"Direct result {number}.",
            section="Experiments / paragraph 1",
            source_url="https://example.org/paper",
        )
        for number in range(8)
    ]
    chunks.extend(
        Chunk(
            id=f"anchor-{number}",
            paper_id="paper",
            title="Paper",
            text=f"Dataset experiment anchor {number}.",
            section=f"Experiments / paragraph {20 + number * 10}",
            source_url="https://example.org/paper",
        )
        for number in range(8)
    )
    reading_order = {chunk.id: position for position, chunk in enumerate(chunks)}
    scores = {chunk.id: 1 - position / 100 for position, chunk in enumerate(chunks)}
    ranking = [
        SearchHit(
            chunk=chunk,
            score=scores[chunk.id],
            scores={"dense": scores[chunk.id]},
            reading_order=reading_order[chunk.id],
        )
        for chunk in chunks
    ]

    expanded, trace = _expand_scoped_dense_context(
        ranking,
        query="Which dataset was used in the experiments?",
        selected={chunk.id: chunk for chunk in chunks},
        reading_order=reading_order,
        dense_scores=scores,
        candidate_limit=16,
    )

    assert {hit.chunk.id for hit in expanded[8:]} == {f"anchor-{number}" for number in range(8)}
    assert trace["matched_sections"] == ["experiments"]


def test_corpus_change_during_reranking_is_rejected(corpus):
    build_embeddings(corpus, encoder=Encoder())

    class Reranker:
        def rerank(self, query, documents):
            with connect(corpus) as db:
                db.execute("INSERT INTO corpus_meta VALUES ('changed','true')")
            return [1.0] * len(documents)

    index = RetrievalIndex(corpus, encoder=Encoder(), reranker=Reranker())
    with pytest.raises(IndexUnavailable, match="Corpus changed during retrieval"):
        index.search("retrieval", mode="rerank")


def test_reranker_loads_pinned_local_artifacts_and_records_identity(corpus, tmp_path, monkeypatch):
    from paper_lens import retrieval

    build_embeddings(corpus, encoder=Encoder())
    for name in retrieval.RERANKER_FILES:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fixture-artifact")
    resolved, loaded = [], []

    def directory(repository, revision, files):
        resolved.append((repository, revision, files))
        return tmp_path

    class Reranker:
        def __init__(self, **options):
            loaded.append(options)

        def rerank(self, query, documents):
            return [1.0] * len(documents)

    monkeypatch.setattr(retrieval, "_model_directory", directory)
    monkeypatch.setattr("fastembed.rerank.cross_encoder.TextCrossEncoder", Reranker)
    result = RetrievalIndex(corpus, encoder=Encoder()).retrieve("retrieval", mode="rerank")
    assert resolved == [(retrieval.RERANKER, retrieval.RERANKER_REVISION, retrieval.RERANKER_FILES)]
    assert loaded[0]["specific_model_path"] == str(tmp_path)
    assert loaded[0]["local_files_only"] is True
    identity = result.trace["reranker_identity"]
    assert identity["revision"] == retrieval.RERANKER_REVISION
    assert (
        identity["artifacts"]["onnx/model.onnx"]["sha256"]
        == hashlib.sha256(b"fixture-artifact").hexdigest()
    )


def test_reranker_windows_long_query_passage_pairs_without_truncating(corpus):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from tokenizers.processors import TemplateProcessing

    build_embeddings(corpus, encoder=Encoder())
    tokenizer = Tokenizer(
        WordLevel(
            {
                "[UNK]": 0,
                "[CLS]": 1,
                "[SEP]": 2,
                "query": 3,
                "word": 4,
                "needle": 5,
            },
            unk_token="[UNK]",
        )
    )
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B [SEP]",
        special_tokens=[("[CLS]", 1), ("[SEP]", 2)],
    )

    class Reranker:
        model = SimpleNamespace(tokenizer=tokenizer)

        def rerank(self, _query, documents):
            return [float("needle" in document) for document in documents]

    template = RetrievalIndex(corpus).get_chunk("c1")
    assert template is not None
    with connect(corpus) as db:
        for identifier, text in (
            ("long-noise", "word " * 600),
            ("long-answer", "word " * 600 + "needle"),
        ):
            chunk = template.model_copy(update={"id": identifier, "text": text})
            db.execute(
                "INSERT INTO chunks(id,paper_id,payload) VALUES (?,?,?)",
                (chunk.id, chunk.paper_id, chunk.model_dump_json()),
            )
            db.execute(
                "INSERT INTO chunks_fts(id,title,section,text) VALUES (?,?,?,?)",
                (chunk.id, chunk.title, chunk.section, chunk.text),
            )
    build_embeddings(corpus, encoder=Encoder(), force=True)
    result = RetrievalIndex(corpus, encoder=Encoder(), reranker=Reranker()).retrieve(
        "query", mode="rerank", limit=1
    )
    assert result.hits[0].chunk.id == "long-answer"
    assert result.trace["rerank_windows"] > result.trace["reranked_count"]


def test_empty_rerank_scope_reports_zero_windows(corpus):
    class Reranker:
        def rerank(self, _query, _documents):
            raise AssertionError("Empty scopes must not invoke the reranker")

    build_embeddings(corpus, encoder=Encoder())
    result = RetrievalIndex(corpus, encoder=Encoder(), reranker=Reranker()).retrieve(
        "query", mode="rerank", paper_ids=["missing"]
    )
    assert result.hits == []
    assert result.trace["reranked_count"] == 0
    assert result.trace["rerank_windows"] == 0


def test_truncated_snapshot_and_encoder_failure_are_unavailable(corpus):
    build_embeddings(corpus, encoder=Encoder())
    snapshot_path(corpus).write_bytes(b"PK\x03\x04broken archive")
    with pytest.raises(IndexUnavailable, match="rebuild"):
        RetrievalIndex(corpus).search("retrieval", mode="dense")
    build_embeddings(corpus, encoder=Encoder(), force=True)

    class BrokenEncoder(Encoder):
        def embed(self, texts):
            raise RuntimeError("model failed")

    with pytest.raises(IndexUnavailable, match="encoding failed"):
        RetrievalIndex(corpus, encoder=BrokenEncoder()).search("retrieval", mode="dense")


def test_paper_filter_is_applied_before_candidate_limit(corpus):
    template = RetrievalIndex(corpus).get_chunk("c1")
    with connect(corpus) as db:
        for number in range(40):
            chunk = template.model_copy(update={"id": f"a{number:02}"})
            db.execute(
                "INSERT INTO chunks VALUES (?,?,?)",
                (chunk.id, chunk.paper_id, chunk.model_dump_json()),
            )
            db.execute(
                "INSERT INTO chunks_fts VALUES (?,?,?,?)",
                (chunk.id, chunk.title, chunk.section, chunk.text),
            )
    build_embeddings(corpus, encoder=Encoder())
    index = RetrievalIndex(corpus, encoder=Encoder())
    for mode in ("bm25", "lexical", "dense", "hybrid"):
        hits = index.search("Study", mode=mode, paper_ids=["p2"], limit=1)
        assert [hit.chunk.id for hit in hits] == ["c2"]


def test_same_model_name_with_different_weights_is_rejected_before_encoding(corpus, monkeypatch):
    build_embeddings(corpus, encoder=Encoder())
    different = Encoder(weights=b"same-model-name-new-weights")
    monkeypatch.setattr("paper_lens.retrieval.load_encoder", lambda *args: different)
    index = RetrievalIndex(corpus)
    with pytest.raises(IndexUnavailable, match="artifacts differ.*rebuild"):
        index.search("retrieval", mode="dense")
    assert different.calls == 0
    assert index.search("retrieval", mode="bm25")


def test_encoder_identity_is_checked_once_and_changed_snapshot_is_rechecked(corpus):
    build_embeddings(corpus, encoder=Encoder())
    query_encoder = Encoder()
    index = RetrievalIndex(corpus, encoder=query_encoder)
    index.search("retrieval", mode="dense")
    index.search("adaptation", mode="dense")
    assert query_encoder.identity_reads == 1
    new_encoder = Encoder(weights=b"different-weights")
    assert build_embeddings(corpus, encoder=new_encoder)["status"] == "built"
    assert new_encoder.calls == 1
    with pytest.raises(IndexUnavailable, match="artifacts differ.*rebuild"):
        index.search("retrieval", mode="dense")
    assert query_encoder.identity_reads == 1


@pytest.mark.parametrize("mode", ["dense", "hybrid", "rerank"])
def test_query_budget_includes_prefix_and_rejects_without_encoding_or_reconfiguring(corpus, mode):
    from tokenizers import Tokenizer, models, pre_tokenizers, processors

    encoder = Encoder()
    tokenizer = Tokenizer(
        models.WordLevel({"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "q": 3}, unk_token="[UNK]")
    )
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", 1), ("[SEP]", 2)],
    )
    encoder.model = SimpleNamespace(tokenizer=tokenizer)
    build_embeddings(corpus, encoder=encoder)
    tokenizer.enable_truncation(max_length=512)
    before_calls, before_config = encoder.calls, tokenizer.truncation

    class ForbiddenReranker:
        def rerank(self, query, documents):
            raise AssertionError("Over-budget query must be rejected before reranking")

    index = RetrievalIndex(corpus, encoder=encoder, reranker=ForbiddenReranker())
    query = "q " * (512 - token_count(encoder, QUERY_PREFIX) + 1)
    assert len(query) < 4000
    assert token_count(encoder, query) <= 512
    assert tokenizer.encode(QUERY_PREFIX + query).overflowing
    with pytest.raises(ValueError, match="Query exceeds.*512-token"):
        index.search(query, mode=mode)
    assert encoder.calls == before_calls
    assert tokenizer.truncation == before_config
    assert index.search(query.removesuffix("q "), mode="dense")
    assert tokenizer.truncation == before_config


def test_rerank_pair_budget_windows_native_overflow_without_reconfiguring(corpus):
    from tokenizers import Tokenizer, models, pre_tokenizers, processors

    tokenizer = Tokenizer(
        models.WordLevel({"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "q": 3}, unk_token="[UNK]")
    )
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", 1), ("[SEP]", 2)],
    )
    tokenizer.enable_truncation(max_length=512)
    chunk = RetrievalIndex(corpus).get_chunk("c1").model_copy(update={"text": "passage " * 330})
    with connect(corpus) as db:
        db.execute("UPDATE chunks SET payload=? WHERE id=?", (chunk.model_dump_json(), chunk.id))
        db.execute("UPDATE chunks_fts SET text=? WHERE id=?", (chunk.text, chunk.id))
    encoder = Encoder()
    build_embeddings(corpus, encoder=encoder)

    class Reranker:
        def __init__(self):
            self.model = SimpleNamespace(tokenizer=tokenizer)
            self.calls = 0

        def rerank(self, query, documents):
            self.calls += 1
            return [0.0] * len(documents)

    reranker = Reranker()
    index = RetrievalIndex(corpus, encoder=encoder, reranker=reranker)
    query = "q " * 200
    assert len(tokenizer.encode(QUERY_PREFIX + query).ids) < 512
    assert tokenizer.encode(query, embedding_text(chunk)).overflowing
    before_config = tokenizer.truncation
    result = index.retrieve(query, mode="rerank")
    assert result.hits
    assert result.trace["rerank_windows"] > result.trace["reranked_count"]
    assert reranker.calls == 1
    assert tokenizer.truncation == before_config
    assert index.search("retrieval", mode="rerank")
    assert reranker.calls == 2
    assert tokenizer.truncation == before_config


def test_committed_database_changes_invalidate_cache_and_reject_stale_vectors(corpus):
    build_embeddings(corpus, encoder=Encoder())
    index = RetrievalIndex(corpus, encoder=Encoder())
    assert index.search("retrieval", mode="dense")
    previous = index._cache
    chunk = index.get_chunk("c1").model_copy(update={"text": "freshterm updated source evidence"})

    def update(db):
        db.execute("UPDATE chunks SET payload=? WHERE id=?", (chunk.model_dump_json(), chunk.id))
        db.execute("UPDATE chunks_fts SET text=? WHERE id=?", (chunk.text, chunk.id))

    with connect(corpus) as db:
        update(db)
    hits = index.search("freshterm", mode="bm25")
    assert hits[0].chunk.text == chunk.text
    assert index._cache is not previous
    assert index._cache.generation[0] > previous.generation[0]
    assert index._cache.generation[1:] == previous.generation[1:]
    assert index.get_chunk("c1") == chunk
    assert index.stats()["chunks"] == 2
    assert "rebuild" in index.stats()["dense"]
    with pytest.raises(IndexUnavailable, match="rebuild"):
        index.search("freshterm", mode="dense")


def test_metadata_only_commit_refreshes_stats_without_invalidating_valid_vectors(corpus):
    build_embeddings(corpus, encoder=Encoder())
    index = RetrievalIndex(corpus, encoder=Encoder())
    before = index.stats()
    paper = index.list_papers(limit=1)[0].model_copy(
        update={"topic": "updated-topic", "published": "2030-01-01", "status": "reviewed"}
    )
    with connect(corpus) as db:
        db.execute("UPDATE papers SET payload=? WHERE id=?", (paper.model_dump_json(), paper.id))
        db.execute("INSERT INTO corpus_meta VALUES ('selection_rule','{\"target\":123}')")
    after = index.stats()
    assert after["dense"] == "ready"
    assert after["topics"]["updated-topic"] == 1
    assert after["years"]["2030"] == 1
    assert after["statuses"]["reviewed"] == 1
    assert after["metadata"]["selection_rule"] == {"target": 123}
    assert after["chunks"] == before["chunks"]
    assert index.list_papers(limit=1)[0] == paper
    after["encoder_identity"]["artifacts"]["model.onnx"]["sha256"] = "0" * 64
    assert index.search("retrieval", mode="dense")


def test_atomic_snapshot_replacement_detects_same_size_same_mtime_corruption(corpus):
    build_embeddings(corpus, encoder=Encoder())
    index = RetrievalIndex(corpus, encoder=Encoder())
    assert index.search("retrieval", mode="dense")
    path = snapshot_path(corpus)
    valid, stamp = path.read_bytes(), path.stat()
    replacement = path.with_name("replacement.npz")
    replacement.write_bytes(b"\0" * len(valid))
    os.utime(replacement, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    replacement.replace(path)
    with pytest.raises(IndexUnavailable, match="rebuild"):
        index.search("retrieval", mode="dense")
    replacement.write_bytes(valid)
    os.utime(replacement, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    replacement.replace(path)
    assert index.search("retrieval", mode="dense")


def test_warm_concurrent_cache_hashes_once_and_returned_hits_are_isolated(corpus, monkeypatch):
    from paper_lens import retrieval

    original_signature = retrieval.corpus_signature
    hashes = 0

    def count_signature(chunks):
        nonlocal hashes
        hashes += 1
        return original_signature(chunks)

    monkeypatch.setattr(retrieval, "corpus_signature", count_signature)
    index = RetrievalIndex(corpus)
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(
            executor.map(
                lambda _: index.search("retrieval", mode="bm25"),
                range(8),
            )
        )
    assert hashes == 1
    original = results[1][0].chunk.model_dump()
    results[0][0].chunk.text = "caller-mutated text"
    results[0][0].chunk.source_url = "https://example.invalid"
    results[0][0].scores["bm25"] = -100
    again = index.search("retrieval", mode="bm25")
    assert again[0].chunk.model_dump() == original
    assert results[1][0].chunk.model_dump() == original
    assert again[0].scores["bm25"] > 0
    assert hashes == 1
    index.close()
    assert index._cache is None
    assert index._vectors is None
    assert index._manifest == {}
