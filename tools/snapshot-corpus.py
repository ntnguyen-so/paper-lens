"""Export corpus identity and provenance without redistributing paper text."""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path


def canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def snapshot(database: Path, output: Path) -> dict:
    connection = sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        connection.execute("BEGIN")
        metadata = {
            key: json.loads(value)
            for key, value in connection.execute("SELECT key,value FROM corpus_meta ORDER BY key")
        }
        papers = []
        statuses: Counter[str] = Counter()
        for paper_id, payload in connection.execute("SELECT id,payload FROM papers ORDER BY id"):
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
        for chunk_id, payload, blocks in connection.execute(
            "SELECT c.id,c.payload,p.blocks FROM chunks c "
            "LEFT JOIN provenance p ON c.id=p.chunk_id ORDER BY c.id"
        ):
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
                "independent of SQLite physical layout. Source text is hashed, never exported."
            ),
            "selection": metadata.get("selection_rule"),
            "papers": papers,
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, ensure_ascii=True)
            stream.write("\n")
        return {key: value for key, value in result.items() if key != "papers"}
    finally:
        connection.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(snapshot(args.database, args.output), indent=2))


if __name__ == "__main__":
    main()
