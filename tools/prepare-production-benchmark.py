"""Freeze a family-disjoint QASPER cohort; stdout contains aggregates and hashes only."""

import argparse
import json
from pathlib import Path

from paper_lens.benchmarks import prepare_consensus_negatives, prepare_production, sha256
from paper_lens.retrieval import build_embeddings, load_encoder, snapshot_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("runtime") / "human-benchmark" / "qasper-train-dev-v0.3.tgz",
    )
    parser.add_argument(
        "--exclude",
        type=Path,
        nargs="+",
        default=[
            Path("eval") / "human-v1" / "cases.jsonl",
            Path("eval") / "human-derived-cross-v1" / "cases.jsonl",
        ],
    )
    parser.add_argument("--output", type=Path, default=Path("eval") / "production-v4")
    parser.add_argument(
        "--database", type=Path, default=Path("runtime") / "production-v4" / "corpus.sqlite"
    )
    parser.add_argument("--embeddings", action="store_true")
    parser.add_argument("--consensus-negatives", action="store_true")
    parser.add_argument("--previous", type=Path, default=Path("eval") / "production-v4")
    parser.add_argument(
        "--test-source",
        type=Path,
        default=Path("runtime") / "human-benchmark" / "qasper-test-and-evaluator-v0.3.tgz",
    )
    parser.add_argument(
        "--previous-database",
        type=Path,
        default=Path("runtime") / "production-v4" / "corpus.sqlite",
    )
    options = parser.parse_args()
    encoder = load_encoder(threads=2)
    if options.consensus_negatives:
        manifest = prepare_consensus_negatives(
            options.source,
            options.test_source,
            options.previous,
            options.output,
            options.database,
            encoder=encoder,
        )
    else:
        manifest = prepare_production(
            options.source, options.exclude, options.output, options.database, encoder=encoder
        )
    if options.embeddings:
        previous = options.previous_database if options.consensus_negatives else None
        original_digest = sha256(snapshot_path(previous)) if previous is not None else None
        receipt = build_embeddings(options.database, encoder=encoder, previous_database=previous)
        if previous is not None and sha256(snapshot_path(previous)) != original_digest:
            raise ValueError("Original embedding snapshot changed during the incremental build")
        receipt.update(
            {
                "previous_vectors_sha256": original_digest,
                "vectors_sha256": sha256(snapshot_path(options.database)),
                "cohort_manifest_sha256": sha256(options.output / "manifest.json"),
            }
        )
        with options.database.with_name("embedding-build.json").open(
            "x", encoding="utf-8"
        ) as stream:
            json.dump(receipt, stream, indent=2, allow_nan=False)
        manifest = {**manifest, "runtime_embeddings": receipt}
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
