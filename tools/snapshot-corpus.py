"""Export corpus identity and provenance without redistributing paper text."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from paper_lens.retrieval import connect


def canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def snapshot(database: str, output: Path, *, parsed_only: bool = False) -> dict:
    with connect(database) as connection:
        metadata = {
            key: json.loads(value)
            for key, value in connection.execute("SELECT key,value FROM corpus_meta ORDER BY key")
        }
        papers = []
        statuses: Counter[str] = Counter()
        paper_query = "SELECT id,payload FROM papers"
        if parsed_only:
            paper_query += " WHERE payload::jsonb->>'status'='parsed'"
        for paper_id, payload in connection.execute(paper_query + " ORDER BY id"):
            paper = json.loads(payload)
            statuses[paper["status"]] += 1
            papers.append(
                {
                    "paper": {key: value for key, value in paper.items() if key != "abstract"},
                    "metadata": metadata.get(f"paper:{paper_id}"),
                    "download": metadata.get(f"download:{paper_id}"),
                    "parse": metadata.get(f"parse:{paper_id}"),
                }
            )
        chunks_hash = hashlib.sha256()
        chunk_count = 0
        chunk_query = (
            "SELECT c.id,c.payload,p.blocks FROM chunks c LEFT JOIN provenance p ON c.id=p.chunk_id"
        )
        if parsed_only:
            chunk_query += " JOIN papers r ON r.id=c.paper_id"
            chunk_query += " WHERE r.payload::jsonb->>'status'='parsed'"
        for chunk_id, payload, blocks in connection.execute(chunk_query + " ORDER BY c.id"):
            chunks_hash.update(
                canonical(
                    {
                        "id": chunk_id,
                        "chunk": json.loads(payload),
                        "blocks": json.loads(blocks) if blocks is not None else None,
                    }
                )
                + b"\n"
            )
            chunk_count += 1
        papers_hash = hashlib.sha256(canonical(papers)).hexdigest()
        chunks_digest = chunks_hash.hexdigest()
        result = {
            "created_at": datetime.now(UTC).isoformat(),
            "scope": "parsed_papers_only" if parsed_only else "all_metadata",
            "metadata_records": len(papers),
            "statuses": dict(statuses),
            "chunks": chunk_count,
            "paper_records_sha256": papers_hash,
            "chunks_and_provenance_sha256": chunks_digest,
            "corpus_sha256": hashlib.sha256(
                canonical({"papers": papers_hash, "chunks": chunks_digest})
            ).hexdigest(),
            "identity": (
                "SHA256 of canonical paper/provenance records and sorted extracted chunks; "
                "independent of PostgreSQL physical layout. Source text is hashed, never exported."
            ),
            "selection": metadata.get("selection_rule"),
            "papers": papers,
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, ensure_ascii=True)
            stream.write("\n")
        return {key: value for key, value in result.items() if key != "papers"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", default=os.getenv("PAPER_LENS_DATABASE_URL"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--parsed-only", action="store_true")
    args = parser.parse_args()
    if not args.database:
        parser.error("--database or PAPER_LENS_DATABASE_URL is required")
    print(json.dumps(snapshot(args.database, args.output, parsed_only=args.parsed_only), indent=2))


if __name__ == "__main__":
    main()
