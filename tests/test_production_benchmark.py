import io
import json
import tarfile

import pytest

import paper_lens.benchmarks as benchmarks
from paper_lens.benchmarks import (
    HumanCase,
    _agreement,
    _pair_candidate_eligible,
    _production_case,
    _production_order,
    audit_qasper_annotations,
    load_human_cases,
    prepare_consensus_negatives,
    prepare_production,
    sha256,
)
from paper_lens.quality import verify_benchmark_corpus


def answer(negative=False):
    return {
        "unanswerable": negative,
        "extractive_spans": [] if negative else ["human answer"],
        "yes_no": None,
        "free_form_answer": "",
        "evidence": [] if negative else ["Original human evidence."],
    }


def false_yes_no_answer():
    return {
        "unanswerable": False,
        "extractive_spans": [],
        "yes_no": False,
        "free_form_answer": "",
        "evidence": ["Original human evidence."],
    }


def document(question_id, annotations):
    return {
        "title": f"Fixture paper {question_id}",
        "abstract": "Fixture abstract.",
        "full_text": [{"section_name": "Results", "paragraphs": ["Original human evidence."]}],
        "qas": [
            {
                "question_id": question_id,
                "question": f"What does paper {question_id} report?",
                "answers": [
                    {
                        "answer": value,
                        "worker_id": f"worker-{number}",
                        "annotation_id": f"{question_id}-{number}",
                    }
                    for number, value in enumerate(annotations)
                ],
            }
        ],
    }


@pytest.fixture
def production_source(tmp_path, monkeypatch):
    monkeypatch.setattr(benchmarks, "token_count", lambda encoder, text: len(text.split()))
    source = tmp_path / "source.tgz"
    documents = {
        f"1000.{number:04d}v1": document(
            f"question-{number}", [answer(number < 60), answer(number < 60)]
        )
        for number in range(160)
    }
    documents["9999.0001v1"] = document("mixed", [answer(), answer(True)])
    documents["9999.0002v1"] = document("empty", [])
    with tarfile.open(source, "w:gz") as archive:
        for filename, rows in (
            ("qasper-train-v0.3.json", documents),
            ("qasper-dev-v0.3.json", {}),
        ):
            payload = json.dumps(rows).encode()
            member = tarfile.TarInfo(filename)
            member.size = len(payload)
            archive.addfile(member, io.BytesIO(payload))
    return source, documents


def test_annotation_audit_rejects_any_vote_interpretation_and_preserves_history(
    production_source, tmp_path
):
    source, documents = production_source
    built = _production_case(
        (
            "qasper-train-v0.3.json",
            "1000.0000v1",
            documents["1000.0000v1"],
            documents["1000.0000v1"]["qas"][0],
        ),
        "test",
        object(),
    )
    assert built is not None
    case = built[0]
    historic = tmp_path / "historic.jsonl"
    historic.write_text(case.model_dump_json() + "\n", "utf-8")
    before = sha256(historic)
    audit = audit_qasper_annotations(source, [historic])
    assert audit["historical"][str(historic)] == {"test_negative_2_judgments": 1}
    assert sha256(historic) == before
    assert _agreement([answer(), answer(True)])["unanimous_available"] is False
    assert _agreement([])["unanimous_available"] is False
    assert _agreement([answer(True)]) == {
        "judgments": 1,
        "answerable": 0,
        "unanswerable": 1,
        "unanimous_available": True,
        "multiple_annotators": False,
    }


def test_production_freeze_is_disjoint_reproducible_and_loadable(production_source, tmp_path):
    source, documents = production_source
    # Exclude a version variant of the first otherwise-selected negative test family.
    negative_test = sorted(
        (
            pid.removesuffix("v1")
            for pid in list(documents)[:60]
            if int(_production_order("split:" + pid.removesuffix("v1")), 16) % 3
        ),
        key=_production_order,
    )[0]
    pid = negative_test + "v1"
    built = _production_case(
        ("qasper-train-v0.3.json", pid, documents[pid], documents[pid]["qas"][0]),
        "test",
        object(),
    )
    assert built is not None
    excluded = built[0].model_copy(
        update={"paper_ids": [], "scope_paper_ids": ["qasper:" + negative_test + "v99"]}
    )
    historic = tmp_path / "historic.jsonl"
    historic.write_text(excluded.model_dump_json() + "\n", "utf-8")
    outputs = []
    for name in ("first", "second"):
        output = tmp_path / name
        database = tmp_path / f"{name}.postgres"
        manifest = prepare_production(
            source,
            [historic],
            output,
            database,
            dev_per_label=1,
            test_per_label=2,
            dev_pairs=1,
            test_pairs=2,
            encoder=object(),
        )
        assert manifest["counts"] == {
            "original_dev_negative": 1,
            "original_test_negative": 2,
            "original_dev_positive": 1,
            "original_test_positive": 2,
            "pairs_dev": 2,
            "pairs_test": 4,
        }
        assert manifest["exclusions"]["mixed_or_empty_annotations"] == 2
        verify_benchmark_corpus(database, output / "cases.jsonl")
        verify_benchmark_corpus(database, output / "pairs.jsonl")
        original = [
            case
            for split in ("dev", "test")
            for case in load_human_cases(output / "cases.jsonl", split)
        ]
        pairs = [
            case
            for split in ("dev", "test")
            for case in load_human_cases(output / "pairs.jsonl", split)
        ]
        sources = [paper for case in original + pairs for paper in (case.scope_paper_ids or [])]
        assert len(sources) == len(set(sources)) == 12
        assert not any(negative_test in paper for paper in sources)
        assert all(case.annotation.reviewed_by_human for case in original)
        assert all(not case.annotation.reviewed_by_human for case in pairs)
        for case in original:
            assert case.provenance["annotation_agreement"]["judgments"] == 2
            assert case.provenance["original_annotations"] == [
                answer(not case.answerable),
                answer(not case.answerable),
            ]
        for case in pairs:
            subquestions = [
                HumanCase.model_validate(value)
                for value in case.provenance["original_human_subquestions"]
            ]
            assert len(subquestions) == 2
            assert all(value.annotation.reviewed_by_human for value in subquestions)
            assert case.evidence_groups[0] == [
                evidence for value in subquestions for evidence in value.evidence_groups[0]
            ]
        assert len(load_human_cases(output / "dev-cases.jsonl", "dev")) == 2
        with pytest.raises(ValueError, match="No human benchmark cases"):
            load_human_cases(output / "dev-cases.jsonl", "test")
        proof = json.loads((output / "family-disjointness.json").read_text("utf-8"))
        assert set(proof["pairwise_intersections"].values()) == {0}
        assert set(proof["historical_intersections"].values()) == {0}
        outputs.append(manifest)
        with pytest.raises(FileExistsError):
            prepare_production(source, [], output, database, encoder=object())
    assert outputs[0]["files"] == outputs[1]["files"]
    assert outputs[0]["source_sha256"] == outputs[1]["source_sha256"]


def test_fresh_v6_uses_both_archives_and_excludes_prior_families(production_source, tmp_path):
    source, _ = production_source
    test_source = tmp_path / "test-source.tgz"
    test_documents = {
        f"2000.{number:04d}v1": document(
            f"test-question-{number}", [answer(number < 60), answer(number < 60)]
        )
        for number in range(160)
    }
    with tarfile.open(test_source, "w:gz") as archive:
        payload = json.dumps(test_documents).encode()
        member = tarfile.TarInfo("qasper-test-v0.3.json")
        member.size = len(payload)
        archive.addfile(member, io.BytesIO(payload))

    prior = tmp_path / "prior"
    prepare_production(
        source,
        [],
        prior,
        tmp_path / "prior.postgres",
        dev_per_label=1,
        test_per_label=2,
        dev_pairs=1,
        test_pairs=2,
        encoder=object(),
    )
    output = tmp_path / "fresh"
    manifest = prepare_production(
        source,
        [prior / "cases.jsonl", prior / "pairs.jsonl"],
        output,
        tmp_path / "fresh.postgres",
        dev_per_label=1,
        test_per_label=2,
        dev_pairs=1,
        test_pairs=2,
        encoder=object(),
        test_source=test_source,
        selection_seed="paper-lens-production-v6",
        version=6,
        id_namespace="production-v6",
    )

    prior_proof = json.loads((prior / "family-disjointness.json").read_text("utf-8"))
    fresh_proof = json.loads((output / "family-disjointness.json").read_text("utf-8"))
    prior_families = {
        family for values in prior_proof["selected_families"].values() for family in values
    }
    fresh_families = {
        family for values in fresh_proof["selected_families"].values() for family in values
    }
    assert not prior_families & fresh_families
    assert manifest["version"] == 6
    assert manifest["selection_seed"] == "paper-lens-production-v6"
    assert set(manifest["source_archives_sha256"]) == {
        source.name,
        test_source.name,
    }
    cases = [
        case
        for filename in ("cases.jsonl", "pairs.jsonl")
        for split in ("dev", "test")
        for case in load_human_cases(output / filename, split)
    ]
    assert all("-production-v6-qasper-" in case.id for case in cases)


def test_pair_only_freeze_skips_main_quotas(production_source, tmp_path):
    source, _ = production_source
    output = tmp_path / "pairs-only"
    manifest = prepare_production(
        source,
        [],
        output,
        tmp_path / "pairs-only.postgres",
        dev_per_label=0,
        test_per_label=0,
        dev_pairs=1,
        test_pairs=2,
        encoder=object(),
        selection_seed="paper-lens-production-v7-pairs",
        version=7,
        id_namespace="production-v7",
        include_main=False,
    )

    assert manifest["counts"] == {"pairs_dev": 2, "pairs_test": 4}
    assert (output / "cases.jsonl").read_text("utf-8") == ""
    assert (output / "dev-cases.jsonl").read_text("utf-8") == ""
    assert len(load_human_cases(output / "pairs.jsonl", "dev")) == 1
    assert len(load_human_cases(output / "pairs.jsonl", "test")) == 2
    assert manifest["limitations"][-1] == (
        "This pair-only cohort does not evaluate unanswerable-question behavior."
    )


def test_pair_candidate_requires_positive_evidence_semantics(production_source):
    _, documents = production_source
    positive = (
        "qasper-train-v0.3.json",
        "1000.0100v1",
        documents["1000.0100v1"],
        documents["1000.0100v1"]["qas"][0],
    )
    false_yes_no = (
        "qasper-train-v0.3.json",
        "1000.0100v1",
        documents["1000.0100v1"],
        document("false-yes-no", [false_yes_no_answer()])["qas"][0],
    )
    assert _pair_candidate_eligible(positive)
    assert not _pair_candidate_eligible(false_yes_no)


def test_production_refuses_insufficient_unanimous_negative_families(production_source, tmp_path):
    source, _ = production_source
    output = tmp_path / "insufficient"
    with pytest.raises(ValueError, match="Insufficient independent QASPER families"):
        prepare_production(
            source,
            [],
            output,
            tmp_path / "insufficient.postgres",
            test_per_label=100,
            encoder=object(),
        )
    assert not output.exists()


def test_positive_requires_complete_evidence_but_retains_all_original_annotations(
    production_source,
):
    _, documents = production_source
    doc = documents["1000.0060v1"]
    qa = doc["qas"][0]
    qa["answers"][0]["answer"]["evidence"] = ["FLOAT SELECTED table"]
    result = _production_case(("train.json", "1000.0060v1", doc, qa), "dev", object())
    assert result is not None
    case = result[0]
    assert len(case.evidence_groups) == 1
    assert case.provenance["original_annotations"][0]["evidence"] == ["FLOAT SELECTED table"]
    qa["answers"][1]["answer"]["evidence"] = ["Missing evidence"]
    assert _production_case(("train.json", "1000.0060v1", doc, qa), "dev", object()) is None


def test_consensus_cohort_reuses_unobserved_positives_and_requires_distinct_negative_workers(
    production_source, tmp_path
):
    source, _ = production_source
    previous = tmp_path / "previous"
    previous_database = tmp_path / "previous.postgres"
    prepare_production(
        source,
        [],
        previous,
        previous_database,
        dev_per_label=1,
        test_per_label=2,
        dev_pairs=1,
        test_pairs=2,
        encoder=object(),
    )
    official_test = tmp_path / "official-test.tgz"
    test_documents = {
        f"2000.{number:04d}v1": document(
            f"test-question-{number}", [answer(True), answer(True), answer(True)]
        )
        for number in range(6)
    }
    with tarfile.open(official_test, "w:gz") as archive:
        payload = json.dumps(test_documents).encode()
        member = tarfile.TarInfo("qasper-test-v0.3.json")
        member.size = len(payload)
        archive.addfile(member, io.BytesIO(payload))

    output = tmp_path / "consensus"
    database = tmp_path / "consensus.postgres"
    manifest = prepare_consensus_negatives(
        source,
        official_test,
        previous,
        output,
        database,
        dev_negatives=1,
        test_negatives=2,
        encoder=object(),
    )
    assert manifest["counts"] == {
        "main_dev_positive": 1,
        "main_dev_negative": 2,
        "main_test_positive": 2,
        "main_test_negative": 2,
        "pairs_dev": 1,
        "pairs_test": 2,
        "new_negative_dev": 1,
        "new_negative_test": 2,
        "papers": manifest["counts"]["papers"],
        "chunks": manifest["counts"]["chunks"],
    }
    assert (output / "pairs.jsonl").read_bytes() == (previous / "pairs.jsonl").read_bytes()
    cases = [
        case
        for split in ("dev", "test")
        for case in load_human_cases(output / "cases.jsonl", split)
    ]
    new_negatives = [
        case
        for case in cases
        if case.provenance.get("selection_partition", "").startswith("consensus_negative_")
    ]
    assert len(new_negatives) == 3
    assert all(
        case.provenance["annotation_agreement"]["judgments"] >= 2
        and case.provenance["annotation_agreement"]["unique_annotators"]
        == case.provenance["annotation_agreement"]["judgments"]
        for case in new_negatives
    )
    verify_benchmark_corpus(database, output / "cases.jsonl")
    proof = json.loads((output / "family-disjointness.json").read_text("utf-8"))
    assert set(proof["pairwise_intersections"].values()) == {0}
    assert proof["new_vs_all_v4_and_historical_intersection"] == 0
