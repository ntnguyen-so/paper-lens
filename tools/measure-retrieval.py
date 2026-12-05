"""Time serial, batch-size-one retrieval separately from answer generation."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import platform
import time
from pathlib import Path

import numpy as np

from paper_lens.retrieval import RetrievalIndex


def distribution(seconds: list[float]) -> dict[str, float]:
    if not seconds:
        raise ValueError("A latency distribution needs successful observations")
    return {
        "mean_seconds": float(np.mean(seconds)),
        "p50_seconds": float(np.percentile(seconds, 50)),
        "p95_seconds": float(np.percentile(seconds, 95)),
        "p99_seconds": float(np.percentile(seconds, 99)),
    }


def measure(
    *,
    database: str | Path,
    cases_path: Path,
    output: Path,
    modes: list[str],
    warmups: int = 5,
    requests: int = 100,
) -> dict:
    if warmups < 1 or requests < 1:
        raise ValueError("Warmup and timed-request counts must be positive")
    if not modes or len(set(modes)) != len(modes):
        raise ValueError("Retrieval modes must be nonempty and unique")
    if any(mode not in {"bm25", "dense", "hybrid", "rerank"} for mode in modes):
        raise ValueError("Unsupported retrieval mode")
    raw_cases = cases_path.read_bytes()
    cases = [
        case
        for line in raw_cases.decode("utf-8").splitlines()
        if line.strip()
        for case in [json.loads(line)]
        if case["split"] == "dev"
    ]
    if not cases:
        raise ValueError("No development questions are available")
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    index = RetrievalIndex(database)
    opened_seconds = time.perf_counter() - started
    try:
        manifest = {
            "task": "serial_retrieval_latency",
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "processor": platform.processor(),
            "measurement_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "retrieval_code_sha256": hashlib.sha256(
                Path(inspect.getfile(RetrievalIndex)).read_bytes()
            ).hexdigest(),
            "cases_sha256": hashlib.sha256(raw_cases).hexdigest(),
            "corpus": index.stats(),
            "unique_dev_questions": len(cases),
            "query_selection": "Cycle frozen dev order, restarting after warmup",
            "modes": modes,
            "warmups_per_mode": warmups,
            "timed_requests_per_mode": requests,
            "limit": 8,
            "concurrency": 1,
            "batch_size": 1,
            "percentile_method": "NumPy linear",
            "index_open_seconds": opened_seconds,
            "setup": (
                "Corpus integrity inspection runs before timing and can prime caches. "
                "First search is measured after inspection, not cold process startup."
            ),
        }
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        summaries = {}
        with (output / "results.jsonl").open("x", encoding="utf-8") as stream:
            for mode in modes:
                timed: list[float] = []
                failures = 0
                first_search_seconds = None
                for position in range(warmups + requests):
                    warming = position < warmups
                    offset = position if warming else position - warmups
                    case = cases[offset % len(cases)]
                    before = time.perf_counter()
                    try:
                        hits = index.search(case["question"], mode=mode, limit=8)
                    except (ValueError, RuntimeError, OSError) as error:
                        elapsed = time.perf_counter() - before
                        row = {
                            "case_id": case["id"],
                            "mode": mode,
                            "warmup": warming,
                            "elapsed_seconds": elapsed,
                            "error": {"type": type(error).__name__, "message": str(error)},
                        }
                        failures += int(not warming)
                    else:
                        elapsed = time.perf_counter() - before
                        row = {
                            "case_id": case["id"],
                            "mode": mode,
                            "warmup": warming,
                            "elapsed_seconds": elapsed,
                            "chunk_ids": [hit.chunk.id for hit in hits],
                            "error": None,
                        }
                        if not warming:
                            timed.append(elapsed)
                    if position == 0:
                        first_search_seconds = elapsed
                    stream.write(json.dumps(row) + "\n")
                    stream.flush()
                summaries[mode] = {
                    "successful_requests": len(timed),
                    "failed_requests": failures,
                    "first_search_seconds": first_search_seconds,
                    "warm_latency": distribution(timed) if timed else None,
                }
        (output / "summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
        return summaries
    finally:
        index.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", default=os.getenv("PAPER_LENS_DATABASE_URL"))
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--modes", default="bm25,dense,hybrid,rerank")
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--requests", type=int, default=100)
    args = parser.parse_args()
    if not args.database:
        parser.error("--database or PAPER_LENS_DATABASE_URL is required")
    result = measure(
        database=args.database,
        cases_path=args.cases,
        output=args.output,
        modes=args.modes.split(","),
        warmups=args.warmups,
        requests=args.requests,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
