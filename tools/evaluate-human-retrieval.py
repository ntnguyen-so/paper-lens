"""Measure retrieval against frozen human evidence, with zero generation calls."""

import argparse
import asyncio
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

from paper_lens.benchmarks import human_retrieval_metrics, load_human_cases, sha256
from paper_lens.context import evidence_limit, gather_evidence
from paper_lens.evaluation import RunWriter, aggregate, error_record, provenance
from paper_lens.quality import verify_benchmark_corpus
from paper_lens.retrieval import RetrievalIndex


async def replay(index, case, mode, plan):
    async def call(phase, _request):
        if phase != "plan" or plan is None:
            raise ValueError("This development case has no compatible observed plan")
        return SimpleNamespace(parsed=plan)

    return await gather_evidence(
        index,
        case.question,
        mode=mode,
        paper_ids=case.scope_paper_ids,
        pipeline="adaptive",
        call=call,
        model="recorded-development-plan",
    )


def run(
    database,
    cases,
    output,
    split,
    modes,
    plans=None,
    candidate_limit=50,
    context_limit=None,
):
    if plans is not None and split != "dev":
        raise ValueError("Cached-plan replay is restricted to development regressions")
    if not 1 <= candidate_limit <= 200:
        raise ValueError("Candidate limit must be between 1 and 200")
    if context_limit is not None and context_limit < 1:
        raise ValueError("Context limit must be positive")
    selected = load_human_cases(cases, split)
    corpus = verify_benchmark_corpus(database, cases)
    observed = {}
    if plans is not None:
        for row in map(json.loads, plans.read_text("utf-8").splitlines()):
            receipt = (row.get("result") or {}).get("receipt") or (row.get("error") or {}).get(
                "receipt", {}
            )
            observed[row["case_id"]] = receipt.get("retrieval", {}).get("plan")
    writer = RunWriter(
        output,
        provenance(
            database,
            cases,
            {
                "task": "human_retrieval",
                "split": split,
                "modes": modes,
                "context_policy": (
                    f"fixed {context_limit}"
                    if context_limit is not None
                    else "shipped source-scoped context policy"
                ),
                "candidate_limit": candidate_limit,
                "threads": 2,
                "generation_calls": 0,
                "plans_sha256": sha256(plans) if plans else None,
                "corpus": corpus,
            },
        ),
    )
    index, rows = RetrievalIndex(database, threads=2, candidate_limit=candidate_limit), []
    try:
        for mode in modes:
            for case in selected:
                limit = context_limit or evidence_limit(case.scope_paper_ids)
                started = time.perf_counter()
                row = {
                    "case_id": case.id,
                    "task": "retrieval",
                    "dataset": case.dataset,
                    "kind": case.kind,
                    "mode": mode,
                    "retrieval_limit": limit,
                    "metrics": human_retrieval_metrics(case, [], limit=limit),
                    "error": None,
                }
                try:
                    result = (
                        asyncio.run(replay(index, case, mode, observed.get(case.id)))
                        if plans is not None
                        else index.retrieve(
                            case.question, mode=mode, limit=limit, paper_ids=case.scope_paper_ids
                        )
                    )
                    row.update(
                        result=result.model_dump(mode="json"),
                        metrics=human_retrieval_metrics(case, result.hits, limit=limit),
                    )
                except Exception as error:
                    row["error"] = error_record(error)
                row["elapsed_seconds"] = time.perf_counter() - started
                writer.append(row)
                rows.append(row)
    finally:
        index.close()
        writer.stream.close()
    summary = {
        "by_mode": {
            mode: aggregate([row for row in rows if row["mode"] == mode]) for mode in modes
        },
        "by_dataset": {
            name: {
                mode: aggregate(
                    [row for row in rows if row["mode"] == mode and row["dataset"] == name]
                )
                for mode in modes
            }
            for name in sorted({row["dataset"] for row in rows})
        },
        "caveat": "Source-scoped budget; original human evidence groups; failures score zero. "
        "First model loads are included in observed shared-workstation latency. "
        "No inference or generation judgments. Cached-plan runs reuse previously observed "
        "development plans; they do not measure fresh planning or answer quality.",
    }
    writer.write_json("summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", default=os.getenv("PAPER_LENS_DATABASE_URL"))
    parser.add_argument("--cases", type=Path, default=Path("eval/human-v1/cases.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--modes", default="bm25,dense,hybrid,rerank")
    parser.add_argument("--candidate-limit", type=int, default=50)
    parser.add_argument(
        "--context-limit",
        type=int,
        help="Diagnostic fixed passage cutoff; default uses the shipped scoped policy",
    )
    parser.add_argument(
        "--plans", type=Path, help="Replay observed DEVELOPMENT plans without inference"
    )
    parsed = parser.parse_args()
    if not parsed.database:
        parser.error("--database or PAPER_LENS_DATABASE_URL is required")
    options = vars(parsed)
    options["modes"] = options["modes"].split(",")
    print(json.dumps(run(**options), indent=2))
