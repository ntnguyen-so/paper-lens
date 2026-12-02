"""Compare matched flat/adaptive runs with case-paired, dataset-stratified intervals."""

import argparse
import json
from pathlib import Path

import numpy as np

from paper_lens.benchmarks import sha256
from paper_lens.quality import summarize


def load(directory):
    manifest = json.loads((directory / "manifest.json").read_text("utf-8"))
    rows = [
        json.loads(line) for line in (directory / "results.jsonl").read_text("utf-8").splitlines()
    ]
    by_id = {row["case_id"]: row for row in rows}
    expected = manifest["config"]["case_ids"]
    if (
        len(by_id) != len(rows)
        or len(expected) != len(set(expected))
        or set(by_id) != set(expected)
    ):
        raise ValueError("Comparison requires one recorded attempt for every declared case")
    return manifest, by_id


def compare(control, candidate, *, repetitions=10000, seed=2026):
    left_manifest, left = load(control)
    right_manifest, right = load(candidate)
    if set(left) != set(right):
        raise ValueError("Compared conditions have different cases")
    limits = {row["retrieval_limit"] for row in [*left.values(), *right.values()]}
    if len(limits) != 1:
        raise ValueError("Compare cohorts with one matched retrieval cutoff separately")
    limit = limits.pop()
    for key in ("cases_sha256", "corpus", "sources"):
        if left_manifest[key] != right_manifest[key]:
            raise ValueError(f"Compared conditions differ in {key}")
    for key in ("model", "review_model", "mode", "split"):
        if left_manifest["config"][key] != right_manifest["config"][key]:
            raise ValueError(f"Compared conditions differ in {key}")
    if (left_manifest["config"]["pipeline"], right_manifest["config"]["pipeline"]) != (
        "flat",
        "adaptive",
    ):
        raise ValueError("Expected a flat control and an adaptive candidate")
    metrics = {}
    for key in (
        "answer_token_f1",
        f"evidence_recall_at_{limit}",
        f"all_required_sources_at_{limit}",
        "cited_human_evidence_recall",
    ):
        groups = {}
        values = []
        for case_id in sorted(left):
            a, b = left[case_id], right[case_id]
            if a["dataset"] != b["dataset"]:
                raise ValueError("Case dataset differs between conditions")
            x, y = a["metrics"].get(key), b["metrics"].get(key)
            if key == "answer_token_f1":
                x, y = x or 0, y or 0
            elif (x is None) != (y is None):
                raise ValueError("Metric eligibility differs between conditions")
            if x is None:
                continue
            if not np.isfinite([x, y]).all():
                raise ValueError("Non-finite comparison metric")
            values.append((float(x), float(y)))
            groups.setdefault(a["dataset"], []).append(float(y) - float(x))
        if not values:
            metrics[key] = None
            continue
        rng = np.random.default_rng(seed)
        sampled = np.zeros(repetitions)
        for group in groups.values():
            deltas = np.asarray(group)
            indices = rng.integers(0, len(deltas), size=(repetitions, len(deltas)))
            sampled += deltas[indices].sum(axis=1)
        interval = np.quantile(sampled / len(values), [0.025, 0.975])
        metrics[key] = {
            "cases": len(values),
            "control_mean": sum(v[0] for v in values) / len(values),
            "candidate_mean": sum(v[1] for v in values) / len(values),
            "candidate_minus_control": sum(y - x for x, y in values) / len(values),
            "paired_bootstrap_95_percentile_interval": interval.tolist(),
        }
    return {
        "control": {"path": str(control), "summary": summarize(list(left.values()))},
        "candidate": {"path": str(candidate), "summary": summarize(list(right.values()))},
        "source_hashes": {
            name: {file: sha256(directory / file) for file in ("manifest.json", "results.jsonl")}
            for name, directory in (("control", control), ("candidate", candidate))
        },
        "metrics": metrics,
        "bootstrap": {
            "repetitions": repetitions,
            "seed": seed,
            "unit": "paired case, sampled within dataset",
            "scope": "Single observations on fixed public cohorts; no provider/model variance "
            "or fresh expert judgment is estimated. Intervals are descriptive.",
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    report = compare(options.control, options.candidate)
    options.output.parent.mkdir(parents=True, exist_ok=True)
    with options.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
