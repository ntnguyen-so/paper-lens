import hashlib
import json
import sqlite3

import pytest

import paper_lens.deployed_qualification as deployed
import paper_lens.quality as quality
from paper_lens.deployed_qualification import (
    ReleaseSource,
    prepare,
    sha256,
    validate_case,
    verify_checksums,
)
from paper_lens.models import Chunk, Paper
from paper_lens.quality import verify_benchmark_corpus


def report(*, qualification="complete", flags=None, pages=2):
    flags = flags or []
    return {
        "parser": "fixture",
        "qualification": qualification,
        "page_count": pages,
        "empty_pages": [],
        "extraction_flags": flags,
        "pages": [
            {
                "page": page,
                "status": "extracted",
                "table_detection": {"status": "checked" if page == 1 else "not_indicated"},
            }
            for page in range(1, pages + 1)
        ],
    }


def build_release(tmp_path):
    release_dir = tmp_path / "releases" / "fixture-release"
    release_dir.mkdir(parents=True)
    database = release_dir / "corpus.sqlite"
    vectors = release_dir / "corpus.vectors.npz"
    vectors.write_bytes(b"fixture vectors")
    with sqlite3.connect(database) as db:
        db.executescript(
            """
            CREATE TABLE papers (id TEXT PRIMARY KEY, payload TEXT NOT NULL, parse_key TEXT);
            CREATE TABLE chunks (
                id TEXT PRIMARY KEY, paper_id TEXT NOT NULL, payload TEXT NOT NULL
            );
            CREATE TABLE provenance (chunk_id TEXT PRIMARY KEY, blocks TEXT NOT NULL);
            CREATE TABLE corpus_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE VIRTUAL TABLE chunks_fts USING fts5(
                id UNINDEXED, title, section, text, tokenize='unicode61'
            );
            """
        )
        definitions = [
            ("2501.00001", False, report()),
            ("2501.00002", True, report()),
            ("2501.00003", False, report()),
            (
                "2501.00004",
                True,
                report(qualification="partial", flags=["page:2:table_unqualified_caption"]),
            ),
            ("2501.00005", False, report()),
        ]
        for paper_id, table, extraction in definitions:
            paper = Paper(
                id=paper_id,
                title=f"Fixture {paper_id}",
                source_url=f"https://arxiv.org/abs/{paper_id}",
                license="fixture",
                status="parsed" if extraction["qualification"] == "complete" else "parsed_partial",
                sha256="a" * 64,
            )
            text = (
                "Table 1: Method | Accuracy\nBaseline | 81.2\nCandidate | 93.4"
                if table
                else "This source paragraph contains enough exact scientific evidence for review."
            )
            chunk = Chunk(
                id=f"chunk-{paper_id}",
                paper_id=paper_id,
                title=paper.title,
                text=text,
                section="Results",
                page_start=1,
                page_end=1,
                source_url=paper.source_url,
                license=paper.license,
            )
            locators = [
                {
                    "page": 1,
                    "block": -1 if table else 1,
                    "bbox": [0, 0, 100, 100],
                    "kind": "table" if table else "text",
                    "method": "native",
                }
            ]
            db.execute(
                "INSERT INTO papers VALUES (?,?,?)",
                (paper_id, paper.model_dump_json(), "fixture"),
            )
            db.execute(
                "INSERT INTO chunks VALUES (?,?,?)",
                (chunk.id, paper_id, chunk.model_dump_json()),
            )
            db.execute(
                "INSERT INTO chunks_fts VALUES (?,?,?,?)",
                (chunk.id, chunk.title, chunk.section, chunk.text),
            )
            db.execute("INSERT INTO provenance VALUES (?,?)", (chunk.id, json.dumps(locators)))
            db.execute(
                "INSERT INTO corpus_meta VALUES (?,?)",
                (f"parse:{paper_id}", json.dumps(extraction)),
            )
    manifest = {
        "version": 1,
        "release_id": "fixture-release",
        "corpus_signature": "fixture-signature",
        "snapshot": {},
        "files": {
            "corpus.sqlite": {"sha256": sha256(database), "bytes": database.stat().st_size},
            "corpus.vectors.npz": {"sha256": sha256(vectors), "bytes": vectors.stat().st_size},
        },
    }
    manifest_path = release_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return ReleaseSource(
        release_id="fixture-release",
        database=database,
        vectors=vectors,
        manifest_path=manifest_path,
        manifest=manifest,
    )


def write_frozen_metadata(root, cases, identity, release, protocol_extra=None):
    case_rows = [json.loads(line) for line in cases.read_text("utf-8").splitlines()]
    case_ids = [row["id"] for row in case_rows]
    manifest_path = root / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "files": {"cases.jsonl": sha256(cases)},
                "verified_deployed_release": {
                    **identity,
                    "manifest": release.manifest,
                },
            }
        ),
        encoding="utf-8",
    )
    protocol_path = root / "protocol.json"
    protocol = {
        "cases_sha256": sha256(cases),
        "case_ids": case_ids,
        "candidate_config": {"case_ids": case_ids},
        "corpus": identity,
    }
    protocol.update(protocol_extra or {})
    protocol_path.write_text(json.dumps(protocol), encoding="utf-8")
    files = (cases, manifest_path, protocol_path)
    (root / "checksums.json").write_text(
        json.dumps(
            {
                "version": 1,
                "files": {
                    path.name: {
                        "sha256": sha256(path),
                        "bytes": path.stat().st_size,
                    }
                    for path in files
                },
            }
        ),
        encoding="utf-8",
    )
    return protocol_path


def test_prepare_is_reproducible_disjoint_and_contains_exact_source_packets(tmp_path):
    release = build_release(tmp_path)
    public = tmp_path / "public"
    public.mkdir()
    (public / "cases.jsonl").write_text(
        json.dumps(
            {
                "question": "An already public question?",
                "scope_paper_ids": ["qasper:2501.00005v2"],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    outputs = []
    for name in ("first", "second"):
        output = tmp_path / name
        manifest = prepare(
            release=release,
            public_root=public,
            output=output,
            seed="fixture-seed",
            counts={"answerable": 1, "table_numeric": 1, "unanswerable": 1},
        )
        assert manifest["labels_created"] is False
        assert manifest["paper_lens_answers_used"] is False
        assert len({row["source_family"] for row in manifest["packets"]}) == 3
        assert "2501.00005" not in {row["source_family"] for row in manifest["packets"]}
        assert verify_checksums(output)["version"] == 1
        packets = [
            json.loads((output / row["path"]).read_text("utf-8")) for row in manifest["packets"]
        ]
        table = next(row for row in packets if row["requested_case_type"] == "table_numeric")
        table_chunks = [chunk for chunk in table["chunks"] if chunk["contains_table"]]
        assert table_chunks
        assert table_chunks[0]["locators"][0]["page"] == 1
        assert table_chunks[0]["source_text_sha256"]
        unanswerable = next(row for row in packets if row["requested_case_type"] == "unanswerable")
        assert unanswerable["extraction"]["qualification"] == "complete"
        assert unanswerable["extraction"]["extraction_flags"] == []
        outputs.append(
            [
                (row["requested_case_type"], row["source_family"], row["sha256"])
                for row in manifest["packets"]
            ]
        )
    assert outputs[0] == outputs[1]


def test_source_validation_rejects_nonliteral_and_unsafe_dependencies(tmp_path):
    release = build_release(tmp_path)
    public = tmp_path / "public"
    public.mkdir()
    output = tmp_path / "packet"
    manifest = prepare(
        release=release,
        public_root=public,
        output=output,
        seed="partial-table",
        counts={"answerable": 0, "table_numeric": 1, "unanswerable": 0},
    )
    packet = json.loads((output / manifest["packets"][0]["path"]).read_text("utf-8"))
    chunk = next(value for value in packet["chunks"] if value["contains_table"])
    case = {
        "case_type": "table_numeric",
        "question": "What accuracy does the candidate report in Table 1?",
        "answerable": True,
        "reference_answers": ["93.4"],
        "expected_points": ["Candidate accuracy is 93.4."],
        "evidence": [{"chunk_id": chunk["id"], "quote": "Candidate | 93.4"}],
        "scope_review": {
            "reviewed_chunk_ids": [chunk["id"]],
            "reviewed_pages": [1],
            "dependency_pages": [1],
            "omitted_content_dependency": False,
            "omitted_content_rationale": "The question is limited to the cited table row.",
        },
    }
    validate_case(packet, case)
    invalid = json.loads(json.dumps(case))
    invalid["evidence"][0]["quote"] = "Candidate | 99.9"
    with pytest.raises(ValueError, match="literal substring"):
        validate_case(packet, invalid)
    packet["extraction"]["unsafe_evidence_pages"] = [1]
    with pytest.raises(ValueError, match="unsafe or omitted"):
        validate_case(packet, case)


def test_checksums_reject_packet_tampering(tmp_path):
    release = build_release(tmp_path)
    public = tmp_path / "public"
    public.mkdir()
    output = tmp_path / "packet"
    manifest = prepare(
        release=release,
        public_root=public,
        output=output,
        seed="tamper",
        counts={"answerable": 1, "table_numeric": 0, "unanswerable": 0},
    )
    packet = output / manifest["packets"][0]["path"]
    packet.write_text(packet.read_text("utf-8") + " ", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_checksums(output)


def test_freeze_requires_an_adjudicator_distinct_from_both_annotators(tmp_path, monkeypatch):
    release = build_release(tmp_path)
    public = tmp_path / "public"
    public.mkdir()
    packet_root = tmp_path / "packet"
    manifest = prepare(
        release=release,
        public_root=public,
        output=packet_root,
        seed="adjudication",
        counts={"answerable": 1, "table_numeric": 0, "unanswerable": 0},
    )
    packet_record = manifest["packets"][0]
    packet_path = packet_root / packet_record["path"]
    packet = json.loads(packet_path.read_text("utf-8"))
    chunk = packet["chunks"][0]
    quote = chunk["text"][:40]
    case = {
        "case_type": "answerable",
        "question": "What exact evidence does the selected source paragraph contain?",
        "answerable": True,
        "reference_answers": ["It contains exact scientific evidence."],
        "expected_points": ["The paragraph contains exact scientific evidence."],
        "evidence": [{"chunk_id": chunk["id"], "quote": quote}],
        "scope_review": {
            "reviewed_chunk_ids": [chunk["id"]],
            "reviewed_pages": [chunk["page_start"]],
            "dependency_pages": [chunk["page_start"]],
            "omitted_content_dependency": False,
            "omitted_content_rationale": "The question is limited to this quoted paragraph.",
        },
    }
    annotations = tmp_path / "annotations"
    adjudications = tmp_path / "adjudications"
    annotations.mkdir()
    adjudications.mkdir()
    annotation_paths = []
    for number, identity in enumerate(("annotator-a", "annotator-b"), 1):
        path = annotations / f"{number}.json"
        path.write_text(
            json.dumps(
                {
                    "packet_id": packet["packet_id"],
                    "packet_sha256": sha256(packet_path),
                    "annotator": {
                        "id": identity,
                        "expertise": "fixture",
                        "identity_verified_by_tool": False,
                    },
                    "completed_at": "2026-12-05T10:00:00Z",
                    "independent_of_other_primary_annotation": True,
                    "attestation": {
                        "paper_lens_answers_used": False,
                        "answering_system_output_used": False,
                        "only_packet_and_original_pdf_used": True,
                    },
                    "case": case,
                }
            ),
            encoding="utf-8",
        )
        annotation_paths.append(path)
    adjudication_path = adjudications / "one.json"
    adjudication = {
        "packet_id": packet["packet_id"],
        "packet_sha256": sha256(packet_path),
        "adjudicator": {
            "id": "annotator-a",
            "expertise": "fixture",
            "identity_verified_by_tool": False,
        },
        "completed_at": "2026-12-05T11:00:00Z",
        "annotation_sha256": [sha256(path) for path in annotation_paths],
        "decision": "resolved",
        "rationale": "Both source-bound submissions support the resolved label.",
        "attestation": {
            "paper_lens_answers_used": False,
            "answering_system_output_used": False,
            "source_packet_rechecked": True,
            "independent_adjudication": True,
        },
        "final_case": case,
    }
    adjudication_path.write_text(json.dumps(adjudication), encoding="utf-8")
    settings = tmp_path / "settings.json"
    settings.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(deployed, "_release_source", lambda *_: release)
    monkeypatch.setattr(
        deployed,
        "_git_state",
        lambda _: {"commit": "abc", "tree": "def", "clean": True, "status": []},
    )
    with pytest.raises(ValueError, match="distinct from both"):
        deployed.freeze(
            packet_root=packet_root,
            annotations=annotations,
            adjudications=adjudications,
            protocol_settings=settings,
            repository=tmp_path,
            output=tmp_path / "frozen",
        )
    adjudication["adjudicator"]["id"] = "adjudicator-c"
    adjudication_path.write_text(json.dumps(adjudication), encoding="utf-8")
    with pytest.raises(ValueError, match="Production freeze requires"):
        deployed.freeze(
            packet_root=packet_root,
            annotations=annotations,
            adjudications=adjudications,
            protocol_settings=settings,
            repository=tmp_path,
            output=tmp_path / "frozen",
        )
    assert not (tmp_path / "frozen").exists()


def test_quality_accepts_only_the_exact_verified_deployed_release(tmp_path):
    release = build_release(tmp_path)
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    cases = frozen / "cases.jsonl"
    chunk_payload = (
        sqlite3.connect(release.database)
        .execute("SELECT payload FROM chunks WHERE paper_id='2501.00001'")
        .fetchone()[0]
    )
    chunk = Chunk.model_validate_json(chunk_payload)
    case = {
        "id": "test-deployed-one",
        "split": "test",
        "kind": "scientific_qa",
        "question": "What does this fixture source paragraph contain?",
        "paper_ids": [chunk.paper_id],
        "scope_paper_ids": [chunk.paper_id],
        "evidence": [
            {
                "paper_id": chunk.paper_id,
                "quote": "contains enough exact scientific evidence",
                "page_start": 1,
                "page_end": 1,
                "section": "Results",
            }
        ],
        "expected_points": ["It contains exact scientific evidence."],
        "answerable": True,
        "annotation": {"method": "fixture", "reviewed_by_human": True},
        "dataset": "deployed_expert_v1",
        "original_id": "one",
        "original_split": "fixture",
        "answers": ["exact scientific evidence"],
        "evidence_groups": [
            [
                {
                    "paper_id": chunk.paper_id,
                    "quote": "contains enough exact scientific evidence",
                    "page_start": 1,
                    "page_end": 1,
                    "section": "Results",
                }
            ]
        ],
        "provenance": {
            "source_evidence": [
                {
                    "chunk_id": chunk.id,
                    "chunk_text_sha256": hashlib.sha256(chunk.text.encode("utf-8")).hexdigest(),
                    "paper_id": chunk.paper_id,
                    "quote": "contains enough exact scientific evidence",
                    "page_start": 1,
                    "page_end": 1,
                    "section": "Results",
                }
            ]
        },
    }
    cases.write_text(json.dumps(case) + "\n", encoding="utf-8")
    identity = {
        "release_id": release.release_id,
        "manifest_sha256": sha256(release.manifest_path),
        "signature": release.manifest["corpus_signature"],
        "database_sha256": release.manifest["files"]["corpus.sqlite"]["sha256"],
        "vectors_sha256": release.manifest["files"]["corpus.vectors.npz"]["sha256"],
        "papers": 5,
        "chunks": 5,
    }
    write_frozen_metadata(frozen, cases, identity, release)
    assert verify_benchmark_corpus(release.database, cases) == identity
    cases.write_text(cases.read_text("utf-8").replace("enough exact", "different"), "utf-8")
    write_frozen_metadata(frozen, cases, identity, release)
    with pytest.raises(ValueError, match="bound evidence"):
        verify_benchmark_corpus(release.database, cases)


@pytest.mark.parametrize(
    "field,replacement",
    [
        ("id", "test-deployed-tampered"),
        ("question", "A modified question that was not present when this cohort froze?"),
        ("answers", ["modified reference answer"]),
    ],
)
async def test_deployed_tampering_fails_before_provider_creation(
    tmp_path, monkeypatch, field, replacement
):
    release = build_release(tmp_path)
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    cases = frozen / "cases.jsonl"
    chunk = Chunk.model_validate_json(
        sqlite3.connect(release.database)
        .execute("SELECT payload FROM chunks WHERE paper_id='2501.00001'")
        .fetchone()[0]
    )
    case = {
        "id": "test-deployed-one",
        "split": "test",
        "kind": "scientific_qa",
        "question": "What does this fixture source paragraph contain?",
        "paper_ids": [chunk.paper_id],
        "scope_paper_ids": [chunk.paper_id],
        "evidence": [
            {
                "paper_id": chunk.paper_id,
                "quote": "contains enough exact scientific evidence",
                "page_start": 1,
                "page_end": 1,
                "section": "Results",
            }
        ],
        "expected_points": ["It contains exact scientific evidence."],
        "answerable": True,
        "annotation": {"method": "fixture", "reviewed_by_human": True},
        "dataset": "deployed_expert_v1",
        "original_id": "one",
        "original_split": "fixture",
        "answers": ["exact scientific evidence"],
        "evidence_groups": [
            [
                {
                    "paper_id": chunk.paper_id,
                    "quote": "contains enough exact scientific evidence",
                    "page_start": 1,
                    "page_end": 1,
                    "section": "Results",
                }
            ]
        ],
        "provenance": {
            "source_evidence": [
                {
                    "chunk_id": chunk.id,
                    "chunk_text_sha256": hashlib.sha256(chunk.text.encode("utf-8")).hexdigest(),
                    "paper_id": chunk.paper_id,
                    "quote": "contains enough exact scientific evidence",
                    "page_start": 1,
                    "page_end": 1,
                    "section": "Results",
                }
            ]
        },
    }
    cases.write_text(json.dumps(case) + "\n", encoding="utf-8")
    identity = {
        "release_id": release.release_id,
        "manifest_sha256": sha256(release.manifest_path),
        "signature": release.manifest["corpus_signature"],
        "database_sha256": release.manifest["files"]["corpus.sqlite"]["sha256"],
        "vectors_sha256": release.manifest["files"]["corpus.vectors.npz"]["sha256"],
        "papers": 5,
        "chunks": 5,
    }
    protocol_path = write_frozen_metadata(frozen, cases, identity, release)
    case[field] = replacement
    cases.write_text(json.dumps(case) + "\n", encoding="utf-8")
    manifest = json.loads((frozen / "manifest.json").read_text("utf-8"))
    manifest["files"]["cases.jsonl"] = sha256(cases)
    (frozen / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    provider_creations = 0

    class ForbiddenProvider:
        def __init__(self):
            nonlocal provider_creations
            provider_creations += 1
            raise AssertionError("Provider must not be created for a tampered cohort")

    monkeypatch.setattr(quality, "LazyCopilotProvider", ForbiddenProvider)
    with pytest.raises(ValueError, match="checksum mismatch"):
        await quality.run(
            database=release.database,
            cases_path=cases,
            output=tmp_path / "run",
            pipeline="adaptive",
            split="test",
            model="candidate-model",
            review_model="review-model",
            enable_live=True,
            protocol_path=protocol_path,
        )
    assert provider_creations == 0
    assert not (tmp_path / "run").exists()


async def test_deployed_run_rejects_loosened_protocol_copy_before_provider_creation(
    tmp_path, monkeypatch
):
    release = build_release(tmp_path)
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    cases = frozen / "cases.jsonl"
    paper_id = "2501.00001"
    case = {
        "id": "test-deployed-unanswerable",
        "split": "test",
        "kind": "insufficient",
        "question": "Which unsupported result is absent from this complete source?",
        "paper_ids": [],
        "scope_paper_ids": [paper_id],
        "evidence": [],
        "expected_points": ["unanswerable"],
        "answerable": False,
        "annotation": {"method": "fixture", "reviewed_by_human": True},
        "dataset": "deployed_expert_v1",
        "original_id": "unanswerable",
        "original_split": "fixture",
        "answers": ["unanswerable"],
        "evidence_groups": [],
        "provenance": {"source_evidence": []},
    }
    cases.write_text(json.dumps(case) + "\n", encoding="utf-8")
    identity = {
        "release_id": release.release_id,
        "manifest_sha256": sha256(release.manifest_path),
        "signature": release.manifest["corpus_signature"],
        "database_sha256": release.manifest["files"]["corpus.sqlite"]["sha256"],
        "vectors_sha256": release.manifest["files"]["corpus.vectors.npz"]["sha256"],
        "papers": 5,
        "chunks": 5,
    }
    adjacent = write_frozen_metadata(
        frozen,
        cases,
        identity,
        release,
        protocol_extra={"criteria": {"negative_false_answers_max": 0}},
    )
    loosened = tmp_path / "loosened-protocol.json"
    protocol = json.loads(adjacent.read_text("utf-8"))
    protocol["criteria"]["negative_false_answers_max"] = 60
    loosened.write_text(json.dumps(protocol), encoding="utf-8")
    provider_creations = 0

    class ForbiddenProvider:
        def __init__(self):
            nonlocal provider_creations
            provider_creations += 1
            raise AssertionError("Provider must not be created for a substituted protocol")

    monkeypatch.setattr(quality, "LazyCopilotProvider", ForbiddenProvider)
    with pytest.raises(ValueError, match="checksum-bound adjacent frozen protocol"):
        await quality.run(
            database=release.database,
            cases_path=cases,
            output=tmp_path / "run",
            pipeline="adaptive",
            split="test",
            model="candidate-model",
            review_model="review-model",
            enable_live=True,
            protocol_path=loosened,
        )
    assert provider_creations == 0
    assert not (tmp_path / "run").exists()
