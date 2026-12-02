"""Qualify a completed staged corpus and publish an inactive, verified immutable bundle."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import math
import re
import shutil
import sqlite3
import subprocess
import time
from collections import Counter
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pymupdf

from paper_lens.extraction import ocr_capability
from paper_lens.ingest import PARSER_VERSION, allowed_license, pdf_path
from paper_lens.models import Chunk, Paper
from paper_lens.releases import ReleaseIndex, create_release, verify_release
from paper_lens.retrieval import MODEL, build_embeddings, corpus_signature, load_encoder


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def write(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")


def read_database(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def qualify(database: Path, data: Path, previous: Path, scratch: Path) -> dict[str, Any]:
    started = time.perf_counter()
    problems: Counter[str] = Counter()
    samples: dict[str, list[str]] = {}

    def check(valid: bool, issue: str, identity: str) -> None:
        if not valid:
            problems[issue] += 1
            samples.setdefault(issue, [])
            if len(samples[issue]) < 10:
                samples[issue].append(identity)

    with closing(read_database(database)) as db:
        db.execute("BEGIN")
        integrity = [row[0] for row in db.execute("PRAGMA integrity_check")]
        check(integrity == ["ok"], "sqlite_integrity", str(database))
        papers = {
            row[0]: (Paper.model_validate_json(row[1]), row[2])
            for row in db.execute("SELECT id,payload,parse_key FROM papers")
        }
        reports = {
            key.removeprefix("parse:"): json.loads(value)
            for key, value in db.execute(
                "SELECT key,value FROM corpus_meta WHERE key LIKE 'parse:%'"
            )
        }
        chunks = {
            row[0]: (row[1], Chunk.model_validate_json(row[2]))
            for row in db.execute("SELECT id,paper_id,payload FROM chunks ORDER BY id")
        }
        signature = corpus_signature([value[1] for value in chunks.values()])
        per_paper = Counter(value[0] for value in chunks.values())
        fts_ids: Counter[str] = Counter()
        for identity, title, section, text in db.execute(
            "SELECT id,title,section,text FROM chunks_fts"
        ):
            fts_ids[identity] += 1
            matched = chunks.get(identity)
            check(matched is not None, "orphan_fts", identity)
            if matched is not None:
                check(
                    (title, section, text)
                    == (matched[1].title, matched[1].section, matched[1].text),
                    "fts_content_mismatch",
                    identity,
                )
        check(set(fts_ids) == set(chunks), "fts_id_alignment", "all")
        check(all(count == 1 for count in fts_ids.values()), "duplicate_fts_ids", "all")
        provenance_ids = set()
        locator_count = 0
        for identity, raw in db.execute("SELECT chunk_id,blocks FROM provenance"):
            provenance_ids.add(identity)
            check(identity in chunks, "orphan_provenance", identity)
            if identity not in chunks:
                continue
            locations = json.loads(raw)
            check(isinstance(locations, list) and bool(locations), "empty_provenance", identity)
            chunk = chunks[identity][1]
            for location in locations:
                locator_count += 1
                page = location.get("page")
                box = location.get("bbox", [])
                check(
                    isinstance(page, int)
                    and chunk.page_start is not None
                    and chunk.page_end is not None
                    and chunk.page_start <= page <= chunk.page_end,
                    "provenance_page_range",
                    identity,
                )
                check(
                    len(box) == 4
                    and all(isinstance(v, int | float) and math.isfinite(v) for v in box),
                    "provenance_bbox",
                    identity,
                )
        check(provenance_ids == set(chunks), "provenance_id_alignment", "all")
        for identity, (paper_id, chunk) in chunks.items():
            record = papers.get(paper_id)
            check(record is not None, "orphan_chunk", identity)
            if record is None:
                continue
            paper = record[0]
            check(chunk.id == identity and chunk.paper_id == paper_id, "chunk_identity", identity)
            check(
                paper.status in {"parsed", "parsed_partial"}
                and chunk.title == paper.title
                and chunk.source_url == paper.source_url
                and chunk.license == paper.license,
                "chunk_paper_alignment",
                identity,
            )
            count = reports.get(paper_id, {}).get("page_count", 0)
            check(
                chunk.page_start is not None
                and chunk.page_end is not None
                and 1 <= chunk.page_start <= chunk.page_end <= count,
                "pdf_chunk_page_range",
                identity,
            )
        ocr_identity = ocr_capability().get("model")
        source_hashes = hashlib.sha256()
        qualified, partials, failures, unavailable = [], [], [], []
        flags: Counter[str] = Counter()
        methods: Counter[str] = Counter()
        page_statuses: Counter[str] = Counter()
        page_count = tables = cache_keys = 0
        for identity, (paper, key) in sorted(papers.items()):
            report = reports.get(identity, {})
            path = pdf_path(data, paper)
            if paper.status not in {"parsed", "parsed_partial"}:
                check(not per_paper[identity], "nonparsed_paper_has_chunks", identity)
                item = {"paper_id": identity, "status": paper.status, "error": paper.error}
                if paper.status == "parse_failed":
                    failures.append({**item, "report": report})
                else:
                    unavailable.append(item)
                continue
            qualified.append(identity)
            check(allowed_license(paper.license), "license_not_allowed", identity)
            check(bool(per_paper[identity]), "parsed_paper_without_chunks", identity)
            check(report.get("parser") == PARSER_VERSION, "stale_parser", identity)
            check(report.get("chunks") == per_paper[identity], "parse_report_chunk_count", identity)
            check(
                (report.get("qualification") == "partial") == (paper.status == "parsed_partial"),
                "partial_status_mismatch",
                identity,
            )
            check(path.is_file(), "missing_source_pdf", identity)
            if not path.is_file():
                continue
            checksum = digest(path)
            check(checksum == paper.sha256, "source_pdf_checksum", identity)
            expected_key = hashlib.sha256(
                json.dumps(
                    [
                        PARSER_VERSION,
                        pymupdf.VersionBind,
                        MODEL,
                        checksum,
                        paper.title,
                        paper.source_url,
                        paper.license,
                        "auto",
                        True,
                        ocr_identity,
                    ]
                ).encode()
            ).hexdigest()
            check(key == expected_key, "parse_cache_key", identity)
            cache_keys += key == expected_key
            source_hashes.update(f"{identity}:{checksum}\n".encode())
            pages = report.get("pages", [])
            page_count += report.get("page_count", 0)
            tables += report.get("tables", 0)
            check(len(pages) == report.get("page_count"), "page_report_count", identity)
            for page in pages:
                methods[page.get("method", "unknown")] += 1
                page_statuses[page.get("status", "unknown")] += 1
            for flag in report.get("extraction_flags", []):
                flags[flag.split(":", 2)[-1]] += 1
            if paper.status == "parsed_partial":
                partials.append(
                    {
                        "paper_id": identity,
                        "flags": report.get("extraction_flags", []),
                        "empty_pages": report.get("empty_pages", []),
                        "page_diagnostics": [page for page in pages if page.get("diagnostic")],
                    }
                )
        with closing(read_database(previous)) as old:
            prior_empty = []
            for key, value in old.execute(
                "SELECT key,value FROM corpus_meta WHERE key LIKE 'parse:%'"
            ):
                report = json.loads(value)
                empty = report.get("empty_pages", [])
                if empty:
                    identity = key.removeprefix("parse:")
                    current = reports.get(identity, {})
                    prior_empty.append(
                        {
                            "paper_id": identity,
                            "previous_empty_pages": empty,
                            "current_status": papers[identity][0].status,
                            "current_pages": [
                                page for page in current.get("pages", []) if page["page"] in empty
                            ],
                        }
                    )
        # FTS5's own integrity command requires a write transaction. Run it on a
        # disposable online backup, never the staged or retained immutable corpus.
        check_path = scratch / "fts-integrity-v6.sqlite"
        if check_path.exists():
            raise FileExistsError(check_path)
        try:
            with closing(sqlite3.connect(check_path)) as copy:
                db.backup(copy)
                copy.execute("PRAGMA journal_mode=DELETE")
                copy.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('integrity-check')")
                copy.commit()
        finally:
            check_path.unlink(missing_ok=True)
    return {
        "elapsed_seconds": time.perf_counter() - started,
        "database": str(database),
        "corpus_signature": signature,
        "counts": {
            "papers": len(papers),
            "accepted_papers": len(qualified),
            "chunks": len(chunks),
            "fts_rows": sum(fts_ids.values()),
            "provenance_rows": len(provenance_ids),
            "provenance_locators": locator_count,
            "parsed_partial": len(partials),
            "parsed_complete": len(qualified) - len(partials),
            "parse_failed": len(failures),
            "unavailable": len(unavailable),
            "pages": page_count,
            "tables": tables,
            "valid_parse_cache_keys": cache_keys,
        },
        "parser_versions": dict(Counter(r.get("parser", "unknown") for r in reports.values())),
        "paper_statuses": dict(Counter(p.status for p, _ in papers.values())),
        "page_methods": dict(methods),
        "page_statuses": dict(page_statuses),
        "extraction_flags": dict(flags),
        "partials": partials,
        "parse_failures": failures,
        "unavailable": unavailable,
        "previous_empty_page_qualification": prior_empty,
        "source_pdf_set_sha256": source_hashes.hexdigest(),
        "sqlite_integrity": integrity,
        "fts5_integrity_on_isolated_copy": "ok",
        "hard_errors": dict(problems),
        "hard_error_samples": samples,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--releases", type=Path, default=Path("data") / "releases")
    parser.add_argument("--previous-release", default="corpus-original-7e023f7")
    parser.add_argument("--release-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    pointer = args.releases / "active.json"
    pointer_before = digest(pointer)
    previous = verify_release(args.releases, args.previous_release)
    write(
        args.output / "started.json",
        {
            "created_at": datetime.now(UTC).isoformat(),
            "active_pointer_sha256": pointer_before,
            "previous": previous.provenance,
            "code_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "code_sha256": {
                name: digest(Path("src") / "paper_lens" / name)
                for name in (
                    "ingest.py",
                    "extraction.py",
                    "retrieval.py",
                    "releases.py",
                    "models.py",
                )
            },
        },
    )
    qualification = qualify(
        args.database, args.data, previous.database, Path("runtime") / "qualification"
    )
    write(args.output / "corpus.json", qualification)
    if qualification["hard_errors"]:
        raise RuntimeError(f"Corpus qualification failed: {qualification['hard_errors']}")
    gc.collect()
    spec = importlib.util.spec_from_file_location("setup_ocr", Path("tools") / "setup-ocr.py")
    assert spec and spec.loader
    setup = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(setup)
    tessdata = Path("runtime") / "ocr" / "tessdata"
    write(
        args.output / "ocr.json",
        {
            "artifacts": setup.setup(tessdata, download=False),
            "capability": ocr_capability(tessdata),
            "real_image_only_test": setup.smoke_test(tessdata),
        },
    )
    started = time.perf_counter()
    encoder = load_encoder(threads=8)
    calls = []
    original_embed = encoder.embed

    def measured_embed(texts: list[str], **kwargs: Any) -> Any:
        calls.append({"texts": len(texts), **kwargs})
        return original_embed(texts, **kwargs)

    encoder.embed = measured_embed
    result = build_embeddings(args.database, previous_database=previous.database, encoder=encoder)
    write(
        args.output / "vectors.json",
        {
            "elapsed_seconds": time.perf_counter() - started,
            "encoder_threads": 8,
            "embed_calls": calls,
            "result": result,
        },
    )
    del encoder
    gc.collect()
    release = create_release(
        args.releases, args.database, release_id=args.release_id, activate=False
    )
    verified = verify_release(args.releases, args.release_id)
    retained = verify_release(args.releases, args.previous_release)
    snapshots = []
    with ReleaseIndex(args.releases) as manager:
        for identity in (args.previous_release, args.release_id):
            with manager.snapshot(identity) as pinned:
                stats = pinned.stats()
                snapshots.append(
                    {
                        "release_id": identity,
                        "chunks": stats["chunks"],
                        "dense": stats["dense"],
                        "provenance": pinned.release_provenance,
                    }
                )
                if stats["dense"] != "ready":
                    raise RuntimeError(f"Unusable release snapshot: {identity}")
    pointer_after = digest(pointer)
    if pointer_before != pointer_after:
        raise RuntimeError("Active pointer changed during qualification")
    if retained.provenance != previous.provenance:
        raise RuntimeError("Retained original release changed")
    write(
        args.output / "release.json",
        {
            "bundle": str(release.database.parent.resolve()),
            "manifest_sha256": digest(release.database.parent / "manifest.json"),
            "manifest": verified.manifest,
            "activated": False,
            "active_pointer_unchanged": True,
            "active_pointer_sha256": pointer_after,
            "original_release_unchanged": True,
            "archived_snapshots": snapshots,
            "production_activation_or_rollback_executed": False,
            "rollback_readiness": "Original immutable release verified and still active",
        },
    )
    runtime = Path("runtime") / "qualification"
    performance = json.loads((runtime / "performance-v6-final.json").read_text())
    write(
        args.output / "performance.json",
        {
            "native_extraction": performance,
            "bulk_sql_before": json.loads((runtime / "write-before.json").read_text()),
            "bulk_sql_after": json.loads((runtime / "write-after.json").read_text()),
            "limitations": [
                "Native-only timing baseline explicitly disabled PyMuPDF ML layout inference.",
                "Native token preservation was measured on the two profiled PDFs, not all papers.",
                "Tables without provable native token coverage retain native text "
                "and partial warnings.",
                "OCR recovers text, not scientific equations, figures, "
                "or guaranteed table structure.",
                "Extraction completeness is not semantic correctness or human verification.",
            ],
        },
    )
    log = runtime / "corpus-parse-v6-fast.log"
    log_text = log.read_text(encoding="utf-8", errors="replace")
    shutil.copyfile(log, args.output / "parse-process.log")
    write(
        args.output / "process.json",
        {
            "parse_log_sha256": digest(log),
            "unscoped_mupdf_errors": len(re.findall(r"MuPDF error:", log_text)),
            "note": "MuPDF engine log warnings cannot all be attributed "
            "to individual page reports.",
        },
    )
    print(
        json.dumps(
            {
                "bundle": str(release.database.parent.resolve()),
                "counts": qualification["counts"],
                "vectors": result,
                "manifest_sha256": digest(release.database.parent / "manifest.json"),
                "active_pointer_unchanged": True,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
