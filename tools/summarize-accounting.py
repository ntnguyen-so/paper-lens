"""Aggregate observed Copilot receipts without treating credits as dollars."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Iterator
from pathlib import Path


def receipts(value: object) -> Iterator[dict]:
    if isinstance(value, dict):
        if "session_id" in value and isinstance(value.get("usage"), list):
            yield value
        else:
            for child in value.values():
                yield from receipts(child)
    elif isinstance(value, list):
        for child in value:
            yield from receipts(child)


def summarize(inputs: list[Path]) -> dict:
    sessions: dict[str, dict] = {}
    origins: dict[str, list[str]] = {}
    for location in inputs:
        if not location.exists():
            raise FileNotFoundError(location)
        paths = sorted(location.rglob("*")) if location.is_dir() else [location]
        for path in paths:
            if not path.is_file() or path.suffix not in {".json", ".jsonl"}:
                continue
            text = path.read_text(encoding="utf-8")
            documents = (
                [json.loads(line) for line in text.splitlines() if line.strip()]
                if path.suffix == ".jsonl"
                else [json.loads(text)]
            )
            for document in documents:
                for receipt in receipts(document):
                    session = receipt["session_id"]
                    if session in sessions and sessions[session]["usage"] != receipt["usage"]:
                        raise ValueError(f"Conflicting usage for session {session} in {path}")
                    sessions[session] = receipt
                    origins.setdefault(session, [])
                    origin = str(path)
                    if origin not in origins[session]:
                        origins[session].append(origin)
    token_keys = (
        "inputTokens",
        "outputTokens",
        "cacheReadTokens",
        "cacheWriteTokens",
        "reasoningTokens",
    )
    tokens: Counter[str] = Counter()
    nano_aiu = 0.0
    missing_nano_aiu = 0
    inferences = 0
    for receipt in sessions.values():
        for usage in receipt["usage"]:
            inferences += 1
            for key in token_keys:
                if usage.get(key) is not None:
                    tokens[key] += usage[key]
            exposed = (usage.get("copilotUsage") or {}).get("totalNanoAiu")
            if exposed is None:
                missing_nano_aiu += 1
            else:
                nano_aiu += exposed
    return {
        "observed_sessions": len(sessions),
        "observed_inferences": inferences,
        "dispatched_sessions_without_usage": sum(
            bool(receipt.get("dispatched")) and not receipt["usage"]
            for receipt in sessions.values()
        ),
        "reported_tokens": dict(tokens),
        "known_total_nano_aiu": nano_aiu,
        "inferences_missing_nano_aiu": missing_nano_aiu,
        "usd_cost": None,
        "scope": [str(path) for path in inputs],
        "limits": [
            "Observed receipts are a lower bound when interrupted requests have no receipt.",
            "Application inference receipts exclude development-assistant and subagent usage.",
            "Copilot accounting is not USD and is not an authoritative billing statement.",
            "Reported input tokens can include cache tokens; do not add cache counts to input.",
            "Repeated session receipts are deduplicated; conflicting usage is an error.",
        ],
        "sessions": [
            {"sources": origins[session], "receipt": receipt}
            for session, receipt in sorted(sessions.items())
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.inputs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps({key: value for key, value in result.items() if key != "sessions"}, indent=2))


if __name__ == "__main__":
    main()
