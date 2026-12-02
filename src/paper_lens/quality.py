"""Paired live evaluation against frozen human labels; never pass labels to inference."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

from .answering import AnswerService, LazyCopilotProvider
from .benchmarks import human_retrieval_metrics, load_human_cases, sha256
from .context import evidence_limit
from .evaluation import (
    RunWriter,
    aggregate,
    error_record,
    generation_metrics,
    percentile,
    provenance,
)
from .inference import InferenceRequest
from .models import Chunk, Paper
from .retrieval import RetrievalIndex, connect, corpus_signature, initialize, snapshot_path


def answer_tokens(text: str) -> list[str]:
    text = re.sub(r"[^\w\s]", " ", text.casefold())
    return re.sub(r"\b(a|an|the)\b", " ", text).split()


def answer_score(prediction: str, references: list[str]) -> dict[str, float]:
    predicted = answer_tokens(prediction)
    scores = []
    for reference in references:
        expected = answer_tokens(reference)
        same = sum((Counter(predicted) & Counter(expected)).values())
        precision = same / len(predicted) if predicted else float(not expected)
        recall = same / len(expected) if expected else float(not predicted)
        scores.append(
            {
                "answer_exact_match": float(predicted == expected),
                "answer_token_precision": precision,
                "answer_token_recall": recall,
                "answer_token_f1": 2 * precision * recall / (precision + recall)
                if precision + recall
                else 0.0,
            }
        )
    return max(scores, key=lambda score: score["answer_token_f1"])


def export_corpus(database: Path, output: Path) -> dict:
    with connect(database) as db, output.open("x", encoding="utf-8") as stream:
        papers = [
            Paper.model_validate_json(row[0])
            for row in db.execute("SELECT payload FROM papers ORDER BY id")
        ]
        count = 0
        for paper in papers:
            chunks = [
                Chunk.model_validate_json(row[0]).model_dump(mode="json")
                for row in db.execute(
                    "SELECT payload FROM chunks WHERE paper_id=? ORDER BY id", (paper.id,)
                )
            ]
            count += len(chunks)
            stream.write(json.dumps({"paper": paper.model_dump(), "chunks": chunks}) + "\n")
    return {"papers": len(papers), "chunks": count, "sha256": sha256(output)}


def import_corpus(source: Path, database: Path) -> None:
    if database.exists():
        raise FileExistsError("Import requires a new benchmark database")
    initialize(database)
    with connect(database) as db:
        for line in source.read_text("utf-8").splitlines():
            item = json.loads(line)
            paper = Paper.model_validate(item["paper"])
            db.execute(
                "INSERT INTO papers(id,payload) VALUES (?,?)", (paper.id, paper.model_dump_json())
            )
            for value in item["chunks"]:
                chunk = Chunk.model_validate(value)
                if chunk.paper_id != paper.id:
                    raise ValueError("Benchmark chunk belongs to a different source")
                db.execute(
                    "INSERT INTO chunks(id,paper_id,payload) VALUES (?,?,?)",
                    (chunk.id, chunk.paper_id, chunk.model_dump_json()),
                )
                db.execute(
                    "INSERT INTO chunks_fts(id,title,section,text) VALUES (?,?,?,?)",
                    (chunk.id, chunk.title, chunk.section, chunk.text),
                )


def verify_benchmark_corpus(database: Path, cases: Path) -> dict:
    source = cases.with_name("corpus.jsonl")
    manifest = json.loads(cases.with_name("manifest.json").read_text("utf-8"))
    digest = sha256(source)
    expected_digest = manifest["files"].get("corpus.jsonl")
    if expected_digest is None:
        expected_digest = json.loads(cases.with_name("corpus-manifest.json").read_text("utf-8"))[
            "sha256"
        ]
    if digest != expected_digest:
        raise ValueError("Benchmark corpus export differs from its frozen manifest")
    papers, chunks = {}, {}
    for line in source.read_text("utf-8").splitlines():
        item = json.loads(line)
        paper = Paper.model_validate(item["paper"])
        papers[paper.id] = paper
        for value in item["chunks"]:
            chunk = Chunk.model_validate(value)
            chunks[chunk.id] = chunk
    with connect(database) as db:
        actual_papers = {
            key: Paper.model_validate_json(value)
            for key, value in db.execute("SELECT id,payload FROM papers")
        }
        actual_chunks = {
            key: Chunk.model_validate_json(value)
            for key, value in db.execute("SELECT id,payload FROM chunks")
        }
        fts = [
            tuple(row)
            for row in db.execute("SELECT id,title,section,text FROM chunks_fts ORDER BY id")
        ]
    expected_fts = sorted(
        (chunk.id, chunk.title, chunk.section, chunk.text) for chunk in chunks.values()
    )
    if papers != actual_papers or chunks != actual_chunks or fts != expected_fts:
        raise ValueError("Benchmark database or FTS index differs from its frozen corpus export")
    return {
        "export_sha256": digest,
        "signature": corpus_signature([chunks[key] for key in sorted(chunks)]),
        "vectors_sha256": sha256(snapshot_path(database))
        if snapshot_path(database).exists()
        else None,
        "papers": len(papers),
        "chunks": len(chunks),
    }


def summarize(rows: list[dict]) -> dict:
    valid = [row for row in rows if row["error"] is None]
    metrics: dict[str, Any] = {}
    for name in sorted({key for row in valid for key in row["metrics"]}):
        values = [row["metrics"].get(name) for row in valid]
        numbers = [
            float(value)
            for value in values
            if isinstance(value, (int, float)) and math.isfinite(value)
        ]
        if numbers:
            metrics[name] = {
                "sum": sum(numbers),
                "count": len(numbers),
                "mean": sum(numbers) / len(numbers),
            }
    attempts = [call for row in rows for call in row.get("calls", [])]
    receipts = [
        call.get("receipt") or (call.get("error") or {}).get("receipt", {}) for call in attempts
    ]
    counts = [receipt.get("inference_calls_observed") for receipt in receipts]
    return {
        "attempted": len(rows),
        "completed": len(valid),
        "errors": len(rows) - len(valid),
        "answered": sum(row["result"]["answer"]["status"] == "answered" for row in valid),
        "abstained": sum(
            row["result"]["answer"]["status"] == "insufficient_evidence" for row in valid
        ),
        "metrics_completed_only": metrics,
        "metrics_all_attempts": aggregate(rows),
        "answer_f1_all_attempts_errors_zero": sum(
            row["metrics"].get("answer_token_f1", 0) for row in rows
        )
        / len(rows)
        if rows
        else None,
        "latency_seconds": {
            "p50": percentile([row["elapsed_seconds"] for row in rows], 0.5),
            "p95": percentile([row["elapsed_seconds"] for row in rows], 0.95),
        },
        "provider_generate_attempts": len(attempts),
        "inference_calls_known_sum": sum(value for value in counts if isinstance(value, int)),
        "inference_count_unknown_attempts": sum(
            value is None and receipt.get("dispatched") is not False
            for value, receipt in zip(counts, receipts, strict=True)
        ),
    }


class RecordedProvider:
    def __init__(self, provider: Any, stream: Any):
        self.provider, self.stream = provider, stream
        self.calls: list[dict] = []
        self.case_id = ""

    async def generate(self, request: InferenceRequest) -> Any:
        started = time.perf_counter()
        observation: dict[str, Any] = {
            "case_id": self.case_id,
            "request_sha256": hashlib.sha256(
                (request.model + request.system + request.user).encode()
            ).hexdigest(),
            "requested_model": request.model,
            "error": None,
        }
        try:
            result = await self.provider.generate(request)
            observation.update({"parsed": result.parsed, "receipt": result.receipt})
            return result
        except Exception as error:
            observation["error"] = error_record(error)
            observation["rejected_response_text"] = getattr(error, "response_text", None)
            raise
        finally:
            observation["elapsed_seconds"] = time.perf_counter() - started
            self.calls.append(observation)
            self.stream.write(json.dumps(observation, allow_nan=False) + "\n")
            self.stream.flush()


async def run(
    *,
    database: Path,
    cases_path: Path,
    output: Path,
    pipeline: str,
    split: str,
    model: str,
    enable_live: bool,
    mode: str = "dense",
    review_model: str | None = None,
    count: int | None = None,
) -> dict:
    if not enable_live or model.casefold() in {"auto", "fusion", ""}:
        raise ValueError("Live quality evaluation requires --enable-live and an explicit model")
    if pipeline not in {"flat", "adaptive"} or (count is not None and count < 1):
        raise ValueError("Invalid quality evaluation configuration")
    cases = load_human_cases(cases_path, split)
    if count is not None:
        cases = cases[:count]
    corpus = verify_benchmark_corpus(database, cases_path)
    metadata = provenance(
        database,
        cases_path,
        {
            "task": "independent_human_generation",
            "split": split,
            "pipeline": pipeline,
            "mode": mode,
            "model": model,
            "review_model": review_model or model,
            "case_ids": [case.id for case in cases],
            "count_limit": count,
            "context_policy": "8 per selected paper, at most 24; otherwise 8; 32000 bytes",
        },
    )
    metadata["sources"] = {
        name: sha256(Path(__file__).with_name(name))
        for name in ("context.py", "grounding.py", "quality.py", "benchmarks.py", "models.py")
    }
    metadata["sources"]["copilot_transport"] = sha256(
        Path(__file__).with_name("inference") / "copilot.py"
    )
    metadata["corpus"] = corpus
    writer, rows = RunWriter(output, metadata), []
    index, owned = RetrievalIndex(database), LazyCopilotProvider()
    with (output / "calls.jsonl").open("x", encoding="utf-8") as call_stream:
        recorded = RecordedProvider(owned, call_stream)
        service = AnswerService(
            index, recorded, model=model, mode=mode, pipeline=pipeline, review_model=review_model
        )
        try:
            for case in cases:
                limit = evidence_limit(case.scope_paper_ids)
                recorded.case_id, recorded.calls = case.id, []
                started = time.perf_counter()
                row: dict[str, Any] = {
                    "case_id": case.id,
                    "dataset": case.dataset,
                    "kind": case.kind,
                    "task": "generation",
                    "retrieval_limit": limit,
                    "pipeline": pipeline,
                    "metrics": {
                        **human_retrieval_metrics(case, [], limit=limit),
                        "answerable": case.answerable,
                        "cited_human_evidence_recall": 0.0 if case.answerable else None,
                    },
                    "error": None,
                }
                try:
                    result = await service.answer(case.question, paper_ids=case.scope_paper_ids)
                    row["result"] = result.model_dump(mode="json")
                    row["metrics"] = {
                        **human_retrieval_metrics(case, result.sources, limit=limit),
                        **generation_metrics(case, result, index),
                        **answer_score(
                            result.answer.short_answer
                            or " ".join(claim.text for claim in result.answer.claims)
                            or "unanswerable",
                            case.answers,
                        ),
                    }
                    cited = {value for claim in result.answer.claims for value in claim.citations}
                    cited_metrics = human_retrieval_metrics(
                        case,
                        [hit for hit in result.sources if hit.chunk.id in cited],
                        limit=limit,
                    )
                    row["metrics"]["cited_human_evidence_recall"] = cited_metrics[
                        f"evidence_recall_at_{limit}"
                    ]
                except Exception as error:
                    row["error"] = error_record(error)
                row["elapsed_seconds"] = time.perf_counter() - started
                row["calls"] = [
                    {key: value for key, value in call.items() if key != "parsed"}
                    for call in recorded.calls
                ]
                writer.append(row)
                rows.append(row)
        finally:
            try:
                await owned.close()
            finally:
                index.close()
                writer.stream.close()
    summary = {
        "overall": summarize(rows),
        "by_dataset": {
            name: summarize([row for row in rows if row["dataset"] == name])
            for name in sorted({row["dataset"] for row in rows})
        },
        "by_kind": {
            name: summarize([row for row in rows if row["kind"] == name])
            for name in sorted({row["kind"] for row in rows})
        },
        "metadata": metadata,
        "caveat": "Public human labels, not new expert review. Programmatically paired "
        "QASPER tasks are separately labeled human-derived, not human-authored. "
        "Token F1 is lexical, "
        "not semantic correctness. QASPER is scoped scientific QA; HotpotQA is a "
        "pooled Wikipedia multi-hop diagnostic, not its official leaderboard setting.",
    }
    writer.write_json("summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--database", type=Path, default=Path("runtime/human-benchmark/corpus.sqlite")
    )
    parser.add_argument("--cases", type=Path, default=Path("eval/human-v1/cases.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--pipeline", choices=("flat", "adaptive"), default="adaptive")
    parser.add_argument("--mode", choices=("bm25", "dense", "hybrid", "rerank"), default="dense")
    parser.add_argument("--model", default="gpt-6.1-sol")
    parser.add_argument("--review-model")
    parser.add_argument("--count", type=int)
    parser.add_argument("--enable-live", action="store_true")
    options = vars(parser.parse_args(argv))
    options["cases_path"] = options.pop("cases")
    print(json.dumps(asyncio.run(run(**options)), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
