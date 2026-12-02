import importlib.util
import json
import shutil
import sqlite3
import sys
import uuid
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

from paper_lens.models import Chunk

SPEC = importlib.util.spec_from_file_location(
    "paper_lens_benchmark_builder",
    Path(__file__).parents[1] / "tools" / "build-benchmark.py",
)
assert SPEC is not None and SPEC.loader is not None
builder = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = builder
SPEC.loader.exec_module(builder)


@pytest.fixture
def paths():
    root = Path(__file__).parent / ".benchmark-artifacts"
    root.mkdir(exist_ok=True)
    directory = root / uuid.uuid4().hex
    directory.mkdir()
    try:
        yield directory
    finally:
        shutil.rmtree(directory)
        try:
            root.rmdir()
        except OSError:
            pass


def source_chunks():
    return [
        Chunk(
            id=f"p{paper}v{version}-c{part}",
            paper_id=f"p{paper}v{version}",
            title=f"Synthetic test paper {paper}",
            section="Results",
            page_start=part + 2,
            page_end=part + 2,
            text=(
                f"Fixture paper {paper} reports 83.2% accuracy on the Example dataset test split. "
                "The experiment uses a synthetic evaluation fixture, not a real research finding. "
                "Reported measurement conditions and methods are included as source text for "
                "testing evidence quotation identity and deterministic benchmark construction. "
            ),
            source_url=f"https://example.org/p{paper}",
        )
        for paper in range(8)
        for version in (1, 2)
        for part in range(2)
    ]


def database_at(directory):
    database = directory / "corpus.sqlite"
    with closing(sqlite3.connect(database)) as connection, connection:
        connection.execute("CREATE TABLE chunks(id TEXT PRIMARY KEY, paper_id TEXT, payload TEXT)")
        connection.executemany(
            "INSERT INTO chunks VALUES (?,?,?)",
            [(chunk.id, chunk.paper_id, chunk.model_dump_json()) for chunk in source_chunks()],
        )
    return database


def authored(slot, blocks):
    negative = slot["kind"] == "insufficient"
    selected = blocks[:2] if slot["kind"] == "cross" else blocks[:1]
    return {
        "id": slot["id"],
        "kind": slot["kind"],
        "question": f"What do these synthetic fixture sources report for slot {slot['id']}?",
        "paper_ids": [] if negative else [block["paper_id"] for block in selected],
        "evidence": []
        if negative
        else [
            {"chunk_id": block["id"], "paper_id": block["paper_id"], "quote": block["text"][:100]}
            for block in selected
        ],
        "expected_points": [] if negative else ["Synthetic fixture reference point."],
        "answerable": not negative,
    }


class Provider:
    def __init__(self, reject_one=False):
        self.reject_one = reject_one
        self.calls = []

    async def generate(self, request):
        payload = json.loads(request.user)
        assert len(payload["slots"]) <= 4
        assert len(payload["source_blocks"]) <= 8
        assert len(json.dumps(payload["source_blocks"])) <= 20_000
        assert len({block["paper_id"] for block in payload["source_blocks"]}) <= 4
        self.calls.append(payload)
        cases = [authored(slot, payload["source_blocks"]) for slot in payload["slots"]]
        if self.reject_one:
            positive = next((item for item in cases if item["answerable"]), None)
            if positive is not None:
                positive["evidence"][0]["quote"] = "FABRICATED QUOTE"
                self.reject_one = False
        return SimpleNamespace(
            text=json.dumps({"cases": cases}),
            parsed={"cases": cases},
            receipt={
                "observed_model": "actual-author",
                "usage": {"credits": 3},
                "available_tool_count": 0,
            },
        )


def test_frozen_plan_exact_160_categories_60_100_split_and_no_family_leakage():
    chunks = source_chunks()
    plan = builder.source_plan(chunks, 160, "fixed")
    assert plan == builder.source_plan(list(reversed(chunks)), 160, "fixed")
    assert plan["category_counts"] == builder.KINDS
    assert plan["split_counts"] == {"dev": 60, "test": 100}
    assert len(plan["batches"]) == 40
    assignment = plan["assignment"]
    for paper_id, split in assignment.items():
        assert assignment[paper_id.replace("v1", "v2")] == split
    by_id = {chunk.id: chunk for chunk in chunks}
    for batch in plan["batches"]:
        splits = {assignment[by_id[key].paper_id] for key in batch["chunk_ids"]}
        assert splits == {batch["slots"][0]["split"]}
        assert len({builder.family(by_id[key].paper_id) for key in batch["chunk_ids"]}) >= 2


def test_excludes_bibliography_headers_short_and_email_blocks():
    valid = source_chunks()[0]
    assert builder.eligible(valid)
    for changes in [
        {"section": "References"},
        {"section": "Author information"},
        {"text": "Short text"},
        {"text": valid.text + " Contact author@example.org."},
        {"text": "References\n" + valid.text},
    ]:
        assert not builder.eligible(valid.model_copy(update=changes))
    assert builder.question_fingerprint("Ａ  B\n") == builder.question_fingerprint("a b")


def test_quote_identity_source_and_human_provenance():
    chunks = {chunk.id: chunk for chunk in source_chunks()}
    blocks = [chunk.model_dump() for chunk in list(chunks.values())[:1]]
    slot = {"id": "dev-single-001", "kind": "single", "split": "dev"}
    raw = authored(slot, blocks)
    assignment = {chunk.paper_id: "dev" for chunk in chunks.values()}
    result = builder.validate_case(
        builder.AuthoredCase.model_validate(raw),
        slot,
        chunks,
        assignment,
    )
    assert result.annotation.method == "AI_source_grounded_draft"
    assert result.annotation.reviewed_by_human is False
    assert result.scope_paper_ids is None
    for bad_reference in [
        {"paper_id": "wrong-paper"},
        {"quote": "FABRICATED"},
        {"chunk_id": "..\\secret"},
    ]:
        modified = json.loads(json.dumps(raw))
        modified["evidence"][0].update(bad_reference)
        with pytest.raises(ValueError, match="resolve exactly"):
            builder.validate_case(
                builder.AuthoredCase.model_validate(modified), slot, chunks, assignment
            )
    raw["answerable"] = "true"
    with pytest.raises(ValueError):
        builder.AuthoredCase.model_validate(raw)


def test_offline_quote_adjudication_preserves_exact_source_words_unicode_and_numbers():
    original = (
        "After de-\nployment, measured ﬁnal accuracy was 90.9% with 80.3% coverage "
        "for 2 452 predictions."
    )
    canonical = original.replace("de-\nployment", "de-\n\nployment")
    chunk = source_chunks()[0].model_copy(update={"text": "Context.\n" + canonical + "\nEnd."})
    slot = {"id": "test-numeric-001", "kind": "numeric", "split": "test"}
    raw = authored(slot, [chunk.model_dump()])
    raw["evidence"][0]["quote"] = original
    with pytest.raises(ValueError, match="resolve exactly"):
        builder.validate_case(
            builder.AuthoredCase.model_validate(raw),
            slot,
            {chunk.id: chunk},
            {chunk.paper_id: "test"},
        )
    raw["evidence"][0]["quote"] = builder.canonical_source_quote(original, chunk.text)
    assert raw["evidence"][0]["quote"] == canonical
    case = builder.validate_case(
        builder.AuthoredCase.model_validate(raw),
        slot,
        {chunk.id: chunk},
        {chunk.paper_id: "test"},
    )
    assert case.evidence[0].quote in chunk.text
    assert case.annotation.reviewed_by_human is False
    for edited in [
        original.replace("90.9%", "90.8%"),
        original.replace("ﬁnal", "final"),
        original.replace("2 452", "2452"),
        original.replace("de-\nployment", "deployment"),
    ]:
        with pytest.raises(ValueError, match="one unique source span"):
            builder.canonical_source_quote(edited, chunk.text)
    with pytest.raises(ValueError, match="one unique source span"):
        builder.canonical_source_quote(original, canonical + "\n" + canonical)


@pytest.mark.parametrize(
    "question",
    [
        "Do the supplied excerpts establish a latency comparison?",
        "What do the provided passages report?",
        "What follows from the above evidence?",
        "How do these papers compare?",
        "Which source blocks establish the result?",
        "What is absent from the missing excerpt?",
    ],
)
def test_authoring_context_questions_are_rejected(question):
    chunk = source_chunks()[0]
    slot = {"id": "test-single-001", "kind": "single", "split": "test"}
    raw = authored(slot, [chunk.model_dump()])
    raw["question"] = question
    with pytest.raises(ValueError, match="stand alone"):
        builder.validate_case(
            builder.AuthoredCase.model_validate(raw),
            slot,
            {chunk.id: chunk},
            {chunk.paper_id: "test"},
        )


def test_standalone_temporal_negative_is_explicitly_unreviewed_without_fake_evidence():
    slot = {"id": "test-insufficient-001", "kind": "insufficient", "split": "test"}
    raw = authored(slot, [])
    raw["question"] = (
        "What final measured accuracy does FixtureMethod report on the 2028 Example release?"
    )
    result = builder.validate_case(builder.AuthoredCase.model_validate(raw), slot, {}, {})
    assert result.answerable is False
    assert result.evidence == result.paper_ids == result.expected_points == []
    assert result.annotation.reviewed_by_human is False


@pytest.mark.asyncio
async def test_partial_resume_preserves_valid_cases_receipts_and_freeze(paths):
    database = database_at(paths)
    output = paths / "papers.jsonl"
    provider = Provider(reject_one=True)
    first = await builder.build_benchmark(
        database=database,
        output=output,
        count=8,
        provider=provider,
        enable_live=True,
    )
    assert first["remaining"] == first["rejections_this_run"] == 1
    original = output.read_bytes()
    assert len(original.splitlines()) == 7
    manifest = json.loads(output.with_suffix(".manifest.json").read_text())
    assert "human-reviewed" in manifest["limitations"][0]
    assert manifest["negative_label_status"] == "unverified_AI_draft_not_global_corpus_absence"
    events = [
        json.loads(line)
        for line in output.with_suffix(".authorship.jsonl").read_text().splitlines()
    ]
    response = next(event for event in events if event["status"] == "response_received")
    assert response["receipt"]["usage"]["credits"] == 3
    assert response["source_sha256"] and response["source_chunk_ids"] and response["prompt_sha256"]
    assert any(event["status"] == "case_rejected" for event in events)
    with pytest.raises(FileExistsError):
        await builder.build_benchmark(
            database=database,
            output=output,
            count=8,
            provider=provider,
            enable_live=True,
        )
    resumed_provider = Provider()
    final = await builder.build_benchmark(
        database=database,
        output=output,
        count=8,
        provider=resumed_provider,
        enable_live=True,
        resume=True,
    )
    assert final["remaining"] == 0
    assert output.read_bytes().startswith(original)
    assert len(resumed_provider.calls) == 1
    assert len(resumed_provider.calls[0]["slots"]) == 1
    complete = output.read_bytes()
    again = await builder.build_benchmark(
        database=database,
        output=output,
        count=8,
        provider=resumed_provider,
        enable_live=True,
        resume=True,
    )
    assert again["authorship_calls_this_run"] == 0
    assert output.read_bytes() == complete
    with pytest.raises(ValueError, match="Frozen"):
        await builder.build_benchmark(
            database=database,
            output=output,
            count=8,
            provider=provider,
            enable_live=True,
            resume=True,
            model="changed",
        )


@pytest.mark.asyncio
async def test_failures_keep_provider_receipts_and_resume_rejects_modified_cases(paths):
    from paper_lens.inference.contracts import InferenceError

    class BrokenProvider:
        async def generate(self, request):
            raise InferenceError("transport", "failed", receipt={"usage": {"credits": 2}})

    database = database_at(paths)
    output = paths / "failure.jsonl"
    result = await builder.build_benchmark(
        database=database,
        output=output,
        count=1,
        provider=BrokenProvider(),
        enable_live=True,
    )
    assert result["remaining"] == 1
    event = json.loads(output.with_suffix(".authorship.jsonl").read_text())
    assert event["error"]["receipt"]["usage"]["credits"] == 2
    await builder.build_benchmark(
        database=database,
        output=output,
        count=1,
        provider=Provider(),
        enable_live=True,
        resume=True,
    )
    record = json.loads(output.read_text())
    record["annotation"]["reviewed_by_human"] = True
    output.write_text(json.dumps(record) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="provenance"):
        await builder.build_benchmark(
            database=database,
            output=output,
            count=1,
            provider=Provider(),
            enable_live=True,
            resume=True,
        )


@pytest.mark.asyncio
async def test_explicit_live_gate_and_missing_database_create_no_observations(paths):
    database = paths / "missing.sqlite"
    output = paths / "cases.jsonl"
    with pytest.raises(ValueError, match="enable-live"):
        await builder.build_benchmark(database=database, output=output, provider=Provider())
    with pytest.raises(sqlite3.OperationalError):
        await builder.build_benchmark(
            database=database,
            output=output,
            provider=Provider(),
            enable_live=True,
        )
    assert not output.exists()
    assert not database.exists()


@pytest.mark.parametrize("collision", ["within_batch", "cross_batch", "cross_split"])
@pytest.mark.asyncio
async def test_global_question_duplicates_rejected_before_append_and_reauthorable(paths, collision):
    class DuplicateProvider(Provider):
        first_question = None
        collided = False

        async def generate(self, request):
            response = await super().generate(request)
            cases = response.parsed["cases"]
            if self.first_question is None:
                self.first_question = cases[0]["question"]
            target = (
                collision == "within_batch"
                and len(self.calls) == 1
                or collision == "cross_batch"
                and len(self.calls) == 2
                or collision == "cross_split"
                and self.calls[-1]["slots"][0]["split"] == "test"
            )
            if target and not self.collided:
                index = 1 if collision == "within_batch" else 0
                # Case and Unicode/whitespace variants must collide globally.
                cases[index]["question"] = (
                    "  " + self.first_question.upper().replace(" ", "\n ") + " "
                )
                self.collided = True
            response.text = json.dumps(response.parsed)
            return response

    database = database_at(paths)
    output = paths / "duplicates.jsonl"
    first = await builder.build_benchmark(
        database=database,
        output=output,
        count=24,
        provider=DuplicateProvider(),
        enable_live=True,
    )
    assert first["remaining"] == first["rejections_this_run"] == 1
    retained = output.read_bytes()
    rows = [json.loads(line) for line in retained.splitlines()]
    assert len({builder.question_fingerprint(row["question"]) for row in rows}) == 23
    events = [
        json.loads(line)
        for line in output.with_suffix(".authorship.jsonl").read_text().splitlines()
    ]
    rejected = [event for event in events if event["status"] == "case_rejected"]
    assert len(rejected) == 1
    assert "Duplicate normalized question" in rejected[0]["error"]["message"]
    assert rejected[0]["receipt"]["usage"]["credits"] == 3
    resumed = await builder.build_benchmark(
        database=database,
        output=output,
        count=24,
        provider=Provider(),
        enable_live=True,
        resume=True,
    )
    assert resumed["remaining"] == 0
    assert output.read_bytes().startswith(retained)


@pytest.mark.asyncio
async def test_resume_rejects_duplicate_existing_questions_without_writing(paths):
    database = database_at(paths)
    output = paths / "existing.jsonl"
    await builder.build_benchmark(
        database=database,
        output=output,
        count=8,
        provider=Provider(),
        enable_live=True,
    )
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    rows[-1]["question"] = "\t" + rows[0]["question"].upper() + "\n"
    output.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    before = output.read_bytes()
    receipts_before = output.with_suffix(".authorship.jsonl").read_bytes()
    provider = Provider()
    with pytest.raises(ValueError, match="duplicate normalized questions"):
        await builder.build_benchmark(
            database=database,
            output=output,
            count=8,
            provider=provider,
            enable_live=True,
            resume=True,
        )
    assert not provider.calls
    assert output.read_bytes() == before
    assert output.with_suffix(".authorship.jsonl").read_bytes() == receipts_before


@pytest.mark.asyncio
async def test_pending_resume_cannot_duplicate_a_previously_retained_question(paths):
    database = database_at(paths)
    output = paths / "pending.jsonl"
    await builder.build_benchmark(
        database=database,
        output=output,
        count=8,
        provider=Provider(reject_one=True),
        enable_live=True,
    )
    before = output.read_bytes()
    previous_question = json.loads(before.splitlines()[0])["question"]

    class DuplicateOnResume(Provider):
        async def generate(self, request):
            response = await super().generate(request)
            response.parsed["cases"][0]["question"] = previous_question
            response.text = json.dumps(response.parsed)
            return response

    result = await builder.build_benchmark(
        database=database,
        output=output,
        count=8,
        provider=DuplicateOnResume(),
        enable_live=True,
        resume=True,
    )
    assert result["remaining"] == result["rejections_this_run"] == 1
    assert output.read_bytes() == before
