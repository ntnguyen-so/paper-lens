import asyncio
import json
from types import SimpleNamespace

import pytest

from paper_lens.answering import AnswerService
from paper_lens.grounding import (
    REVIEW_SYSTEM,
    GroundedDraft,
    RequestedFact,
    review_answer,
    validate_grounding,
    validate_requested_facts,
)
from paper_lens.inference import InferenceError
from paper_lens.models import AnswerDraft, Chunk, ExtractionQuality, RetrievalResult, SearchHit


@pytest.fixture
def source():
    return SearchHit(
        chunk=Chunk(
            id="measurement",
            paper_id="method",
            title="Method",
            text="On the held-out test set,\nthe method achieved 87% accuracy.",
            page_start=3,
            page_end=3,
            source_url="https://example.org/method",
        ),
        score=1,
    )


def draft(quote, *, citation="measurement", text="The method achieved 87% test accuracy."):
    return AnswerDraft.model_validate(
        {
            "status": "answered",
            "short_answer": "87%",
            "claims": [
                {
                    "text": text,
                    "citations": [citation],
                    "support": [{"chunk_id": citation, "quote": quote}],
                }
            ],
        }
    )


def requested_facts():
    return [
        RequestedFact(
            id="accuracy",
            question_quote="test accuracy",
            request="What was the test accuracy?",
            conditions=["held-out test set", "accuracy", "percent"],
        )
    ]


def generation(value):
    value = json.loads(json.dumps(value))
    for claim in value["claims"]:
        claim["requirement_ids"] = ["accuracy"]
    return {
        **value,
        "requested_facts": [fact.model_dump() for fact in requested_facts()],
    }


def review_payload(value, *, decision="supported", issues=None):
    value = json.loads(json.dumps(value))
    for claim in value["claims"]:
        claim["requirement_ids"] = ["accuracy"]
    answered = value["status"] == "answered"
    return {
        "decision": decision,
        "answer": value,
        "issues": [] if issues is None else issues,
        "sufficiency": {
            "requirements_complete": True,
            "coverage_reason": "The only requested fact is held-out test accuracy.",
            "facts": [
                {
                    "requirement_id": "accuracy",
                    "status": "supported" if answered else "missing",
                    "claim_indices": [0] if answered else [],
                    "support": value["claims"][0]["support"] if answered else [],
                    "reason": "The held-out accuracy is directly reported."
                    if answered
                    else "No test accuracy was reported.",
                }
            ],
            "short_answer": {
                "status": "supported" if answered else "not_applicable",
                "claim_indices": [0] if answered else [],
                "reason": "The short answer gives the same reported accuracy."
                if answered
                else "This is an abstention.",
            },
        },
    }


def test_witness_normalizes_whitespace_but_does_not_invent_words(source):
    result = validate_grounding(
        draft("On the held-out test set, the method achieved 87% accuracy."), [source]
    )
    assert result["quotes_checked"] == 1
    assert result["numeric_anchor_warnings"] == []
    with pytest.raises(InferenceError, match="exact"):
        validate_grounding(draft("The method achieved 99% accuracy."), [source])


def test_witness_canonicalizes_pdf_line_wrap_hyphenation(source):
    source.chunk.text = "The bench-\nmark result was 87% accuracy."
    value = draft("The benchmark result was 87% accuracy.")
    result = validate_grounding(value, [source])
    assert value.claims[0].support[0].quote == source.chunk.text
    assert result["soft_linebreak_quotes_canonicalized"] == 1


def test_witness_does_not_remove_semantic_or_ambiguous_hyphens(source):
    source.chunk.text = "A state-of-the-art method was evaluated."
    with pytest.raises(InferenceError, match="exact"):
        validate_grounding(draft("A stateoftheart method was evaluated."), [source])

    source.chunk.text = "The bench-\nmark result. The bench-\nmark result."
    with pytest.raises(InferenceError, match="exact"):
        validate_grounding(draft("The benchmark result"), [source])

    source.chunk.text = "Values were 10-\n20 in total."
    with pytest.raises(InferenceError, match="exact"):
        validate_grounding(draft("Values were 1020 in total."), [source])


def test_valid_id_with_unrelated_or_missing_witness_is_rejected(source):
    value = draft(source.chunk.text)
    value.claims[0].support = []
    with pytest.raises(InferenceError, match="Every cited"):
        validate_grounding(value, [source])
    with pytest.raises(InferenceError, match="unavailable"):
        validate_grounding(draft(source.chunk.text, citation="invented"), [source])


@pytest.mark.parametrize("short_answer", ["87%", "Yes", "No, 87%", " unanswerable ", " "])
def test_abstention_cannot_smuggle_an_unsupported_short_answer(source, short_answer):
    value = AnswerDraft(
        status="insufficient_evidence",
        missing_evidence="The requested experimental conditions are not reported.",
        short_answer=short_answer,
    )
    with pytest.raises(InferenceError) as failed:
        validate_grounding(value, [source])
    assert failed.value.code == "invalid_abstention"


@pytest.mark.parametrize("short_answer", ["", "unanswerable"])
def test_canonical_and_legacy_empty_abstention_short_answers_are_valid(source, short_answer):
    value = AnswerDraft(
        status="insufficient_evidence",
        missing_evidence="The requested experimental conditions are not reported.",
        short_answer=short_answer,
    )
    assert validate_grounding(value, [source])["quotes_checked"] == 0


def test_unanchored_numbers_are_explicit_review_inputs_not_silent_proof(source):
    result = validate_grounding(
        draft(source.chunk.text, text="It improved by 12.5 points"), [source]
    )
    assert result["numeric_anchor_warnings"] == [{"claim_index": 0, "values": ["12.5"]}]


def test_unanchored_technical_name_is_an_explicit_review_input(source):
    result = validate_grounding(
        draft(
            source.chunk.text,
            text="SemEval reports 87% test accuracy.",
        ),
        [source],
    )
    assert result["technical_name_anchor_warnings"] == [{"claim_index": 0, "values": ["SemEval"]}]

    source.chunk.text = "SemEval reports 87% test accuracy."
    assert (
        validate_grounding(
            draft(source.chunk.text, text="SemEval reports 87% test accuracy."),
            [source],
        )["technical_name_anchor_warnings"]
        == []
    )


def test_cited_paper_title_may_anchor_source_identity(source):
    source.chunk.title = "Shallow Discourse Annotation for Chinese TED Talks"
    result = validate_grounding(
        draft(source.chunk.text, text="The Chinese TED talk texts use the reported method."),
        [source],
    )
    assert result["technical_name_anchor_warnings"] == []


def test_cited_paper_title_cannot_anchor_unquoted_numbers(source):
    source.chunk.title = "Evaluating RoBERTa-50 on GLUE 2026"
    result = validate_grounding(
        draft(source.chunk.text, text="It improved by 50 points in 2026."),
        [source],
    )
    assert result["numeric_anchor_warnings"] == [{"claim_index": 0, "values": ["2026", "50"]}]


def test_preserved_content_detects_sign_and_comparison_inversions():
    from paper_lens.grounding import _preserved_content

    assert _preserved_content("Accuracy changed by -5.2% (p < 0.05).") != _preserved_content(
        "Accuracy changed by +5.2% (p > 0.05)."
    )
    assert _preserved_content("Error rate was <= 0.1.") != _preserved_content(
        "Error rate was >= 0.1."
    )
    assert _preserved_content("Ratio is 1/2.") != _preserved_content("Ratio is 1-2.")


def test_technical_name_check_allows_acronym_adjectives_and_paper_labels(source):
    source.chunk.text = "The corpus following CDA uses our approach."
    assert (
        validate_grounding(
            draft(
                source.chunk.text,
                text="The CDA-augmented corpus uses the approach.",
            ),
            [source],
        )["technical_name_anchor_warnings"]
        == []
    )

    source.chunk.text = "The complete datasets were used for evaluation."
    assert (
        validate_grounding(
            draft(
                source.chunk.text,
                text="The NER paper used the complete datasets for evaluation.",
            ),
            [source],
        )["technical_name_anchor_warnings"]
        == []
    )


def test_internal_generation_contract_is_separate_from_public_answer(source):
    value = generation(draft(source.chunk.text).model_dump())
    grounded = GroundedDraft.model_validate(value)
    public_value = grounded.model_dump(exclude={"requested_facts"})
    for claim in public_value["claims"]:
        claim.pop("requirement_ids")
    public = AnswerDraft.model_validate(public_value)
    assert public.short_answer == "87%"
    assert grounded.requested_facts[0].conditions == ["held-out test set", "accuracy", "percent"]


@pytest.mark.parametrize("question_quote", ["training accuracy", " ", "held-out test accuracy"])
def test_obligation_provenance_must_quote_original_not_rewritten_question(source, question_quote):
    value = draft(source.chunk.text)
    requirements = requested_facts()
    requirements[0].question_quote = question_quote
    with pytest.raises(InferenceError) as failed:
        review_answer(
            review_payload(value.model_dump()),
            value,
            [source],
            requested_facts=requirements,
            question="What was the test accuracy?",
        )
    assert failed.value.code == "schema_violation"


def test_question_provenance_allows_whitespace_not_semantic_rewrites(source):
    value = draft(source.chunk.text)
    answer, _, _ = review_answer(
        review_payload(value.model_dump()),
        value,
        [source],
        requested_facts=requested_facts(),
        question="What was the test\n accuracy?",
    )
    assert answer.status == "answered"


@pytest.mark.parametrize(
    "defect",
    [
        "empty",
        "duplicate",
        "blank_id",
        "non_ascii_id",
        "blank_request",
        "blank_condition",
        "nonoriginal_quote",
    ],
)
def test_generated_fact_structure_can_be_repaired_before_freezing(defect):
    facts = requested_facts()
    if defect == "empty":
        facts = []
    elif defect == "duplicate":
        facts.append(facts[0].model_copy())
    elif defect == "blank_id":
        facts[0].id = " "
    elif defect == "non_ascii_id":
        facts[0].id = "accuracy_क"
    elif defect == "blank_request":
        facts[0].request = " "
    elif defect == "blank_condition":
        facts[0].conditions = [" "]
    else:
        facts[0].question_quote = "invented question"
    with pytest.raises(InferenceError) as failed:
        validate_requested_facts(facts, "What was the test accuracy?")
    assert failed.value.code == "schema_violation"
    assert "invented question" not in str(failed.value)


def test_valid_generated_fact_structure_is_ready_to_freeze():
    validate_requested_facts(requested_facts(), "What was the test accuracy?")


def test_generated_fact_cannot_strengthen_question_with_universal_scope():
    facts = requested_facts()
    facts[0].conditions = ["Report each baseline separately"]
    with pytest.raises(InferenceError) as failed:
        validate_requested_facts(facts, "What was the test accuracy over the baselines?")
    assert failed.value.code == "schema_violation"
    assert "universal scope" in str(failed.value)


def test_generated_fact_request_cannot_hide_universal_scope():
    facts = requested_facts()
    facts[0].request = "Report every baseline's accuracy"
    facts[0].conditions = []
    with pytest.raises(InferenceError) as failed:
        validate_requested_facts(facts, "What was the test accuracy over the baselines?")
    assert failed.value.code == "schema_violation"
    assert "universal scope" in str(failed.value)


def test_question_may_explicitly_request_universal_scope():
    facts = requested_facts()
    facts[0].conditions = ["Report each baseline separately"]
    validate_requested_facts(facts, "What was the test accuracy for each baseline?")


def test_equivalent_universal_quantifiers_preserve_question_scope():
    facts = requested_facts()
    facts[0].request = "Report each baseline separately"
    facts[0].conditions = []
    validate_requested_facts(facts, "Compare all baselines by test accuracy")


def test_fixed_count_question_requires_one_fact_per_requested_item():
    question = "Which three systems were analyzed?"
    fact = RequestedFact(
        id="systems",
        question_quote=question,
        request=question,
        conditions=[],
    )
    with pytest.raises(InferenceError) as failed:
        validate_requested_facts([fact], question)
    assert failed.value.code == "schema_violation"
    assert "fixed-count" in str(failed.value)

    validate_requested_facts(
        [fact.model_copy(update={"id": f"system-{index}"}) for index in range(1, 4)],
        question,
    )


@pytest.mark.parametrize(
    ("requested", "conditions", "reason"),
    [
        (
            "What was the method's training cost?",
            ["training cost", "GPU hours"],
            "A test accuracy does not establish the requested training cost.",
        ),
        (
            "What was the test accuracy at 10 ms latency?",
            ["held-out test set", "accuracy", "10 ms latency"],
            "Accuracy at the requested latency operating point is not reported.",
        ),
        (
            "Was the method evaluated zero-shot?",
            ["yes/no", "zero-shot evaluation"],
            "The evidence does not establish the yes/no premise about zero-shot evaluation.",
        ),
    ],
)
def test_true_related_claim_does_not_satisfy_requested_fact(source, requested, conditions, reason):
    value = draft(source.chunk.text)
    parsed = review_payload(value.model_dump())
    fact = parsed["sufficiency"]["facts"][0]
    fact.update(status="missing", claim_indices=[], support=[], reason=reason)
    answer, review, witnesses = review_answer(
        parsed,
        value,
        [source],
        requested_facts=[
            RequestedFact(
                id="accuracy",
                question_quote=requested,
                request=requested,
                conditions=conditions,
            )
        ],
        question=requested,
    )
    assert answer.status == "insufficient_evidence"
    assert answer.claims == []
    assert answer.short_answer == "unanswerable"
    assert reason in answer.missing_evidence
    assert not witnesses["sufficiency"]["accepted"]
    assert witnesses["sufficiency"]["final_status"] == "insufficient_evidence"
    assert review.answer.status == "answered"  # Preserve the rejected review for auditing.


def test_incomplete_comparison_abstains_despite_supported_first_side(source):
    value = draft(source.chunk.text)
    requirements = [
        *requested_facts(),
        RequestedFact(
            id="baseline",
            question_quote="baseline accuracy",
            request="What was the baseline accuracy on the same held-out split?",
            conditions=["held-out test set", "baseline", "accuracy", "percent"],
        ),
    ]
    parsed = review_payload(value.model_dump())
    parsed["sufficiency"]["facts"].append(
        {
            "requirement_id": "baseline",
            "status": "missing",
            "claim_indices": [],
            "support": [],
            "reason": "No baseline measurement on this split is supplied.",
        }
    )
    answer, _, _ = review_answer(
        parsed,
        value,
        [source],
        requested_facts=requirements,
        question="Compare the test accuracy with baseline accuracy on the same held-out split.",
    )
    assert answer.status == "insufficient_evidence"
    assert "baseline" in answer.missing_evidence


def test_reviewer_rejects_an_easier_incomplete_generator_checklist(source):
    value = draft(source.chunk.text)
    parsed = review_payload(value.model_dump())
    parsed["sufficiency"].update(
        requirements_complete=False,
        coverage_reason="The checklist omits the question's requested baseline comparison.",
    )
    answer, _, _ = review_answer(
        parsed,
        value,
        [source],
        requested_facts=requested_facts(),
        question="Compare test accuracy and baseline accuracy.",
    )
    assert answer.status == "insufficient_evidence"
    assert "checklist omits" in answer.missing_evidence


def test_short_answer_requires_independent_support_not_just_supported_claims(source):
    value = draft(source.chunk.text)
    value.short_answer = "Yes, 99%."
    parsed = review_payload(value.model_dump())
    parsed["sufficiency"]["short_answer"].update(
        status="unsupported",
        reason="The claim establishes 87%, not 99%, and no yes/no conclusion.",
    )
    answer, _, _ = review_answer(
        parsed,
        value,
        [source],
        requested_facts=requested_facts(),
        question="What was the test accuracy?",
    )
    assert answer.status == "insufficient_evidence"
    assert "Short answer:" in answer.missing_evidence


@pytest.mark.parametrize(
    "mutation",
    [
        "missing_certificate",
        "missing_fact",
        "duplicate_fact",
        "extra_fact",
        "no_claim",
        "bad_index",
        "no_witness",
        "invented_witness",
        "other_source",
        "coerced_bool",
        "coerced_index",
    ],
)
def test_malformed_sufficiency_cannot_certify_answer(source, mutation):
    value = draft(source.chunk.text)
    parsed = review_payload(value.model_dump())
    fact = parsed["sufficiency"]["facts"][0]
    if mutation == "missing_certificate":
        del parsed["sufficiency"]
    elif mutation == "missing_fact":
        parsed["sufficiency"]["facts"] = []
    elif mutation == "duplicate_fact":
        parsed["sufficiency"]["facts"].append(dict(fact))
    elif mutation == "extra_fact":
        parsed["sufficiency"]["facts"].append({**fact, "requirement_id": "extra"})
    elif mutation == "coerced_bool":
        parsed["sufficiency"]["requirements_complete"] = "true"
    elif mutation == "coerced_index":
        fact["claim_indices"] = [0.0]
    elif mutation == "no_claim":
        fact["claim_indices"] = []
    elif mutation == "bad_index":
        fact["claim_indices"] = [1]
    elif mutation == "no_witness":
        fact["support"] = []
    elif mutation == "invented_witness":
        fact["support"] = [{"chunk_id": "measurement", "quote": "The accuracy was 99 percent."}]
    else:
        fact["support"] = [{"chunk_id": "other", "quote": source.chunk.text}]
    with pytest.raises(InferenceError) as failed:
        review_answer(
            parsed,
            value,
            [source],
            requested_facts=requested_facts(),
            question="What was the test accuracy?",
        )
    assert failed.value.code == "invalid_review"


@pytest.mark.parametrize("requirement_ids", [["unknown"], ["accuracy", "accuracy"], []])
def test_invalid_claim_requirement_ids_fail_review(source, requirement_ids):
    value = draft(source.chunk.text)
    parsed = review_payload(value.model_dump())
    parsed["answer"]["claims"][0]["requirement_ids"] = requirement_ids
    with pytest.raises(InferenceError) as failed:
        review_answer(
            parsed,
            value,
            [source],
            requested_facts=requested_facts(),
            question="What was the test accuracy?",
        )
    assert failed.value.code == "invalid_review"


def test_supported_fact_must_link_to_claim_assigned_that_requirement(source):
    value = draft(source.chunk.text)
    requirements = [
        *requested_facts(),
        RequestedFact(
            id="other",
            question_quote="test accuracy",
            request="What other test accuracy detail was reported?",
            conditions=["other detail"],
        ),
    ]
    parsed = review_payload(value.model_dump())
    parsed["answer"]["claims"][0]["requirement_ids"] = ["other"]
    parsed["sufficiency"]["facts"].append(
        {
            "requirement_id": "other",
            "status": "supported",
            "claim_indices": [0],
            "support": parsed["answer"]["claims"][0]["support"],
            "reason": "The claim reports the other requested detail.",
        }
    )
    with pytest.raises(InferenceError) as failed:
        review_answer(
            parsed,
            value,
            [source],
            requested_facts=requirements,
            question="What was the test accuracy?",
        )
    assert failed.value.code == "invalid_review"


def test_supported_fact_assessment_cannot_omit_an_assigned_claim(source):
    value = draft(source.chunk.text)
    value.claims.append(
        value.claims[0].model_copy(update={"text": "The held-out result was 87% accuracy."})
    )
    parsed = review_payload(value.model_dump())
    with pytest.raises(InferenceError) as failed:
        review_answer(
            parsed,
            value,
            [source],
            requested_facts=requested_facts(),
            question="What was the test accuracy?",
        )
    assert failed.value.code == "invalid_review"
    assert "every final claim assigned" in str(failed.value)


def test_review_canonicalizes_soft_linebreak_quotes_before_sufficiency(source):
    source.chunk.text = "On the held-out bench-\nmark, the method achieved 87% accuracy."
    value = draft(source.chunk.text)
    parsed = review_payload(value.model_dump())
    dehyphenated = "On the held-out benchmark, the method achieved 87% accuracy."
    parsed["answer"]["claims"][0]["support"][0]["quote"] = dehyphenated
    parsed["sufficiency"]["facts"][0]["support"][0]["quote"] = dehyphenated

    answer, review, witnesses = review_answer(
        parsed,
        value,
        [source],
        requested_facts=requested_facts(),
        question="What was the test accuracy?",
    )

    assert answer.claims[0].support[0].quote == source.chunk.text
    assert review.answer.claims[0].support[0].quote == source.chunk.text
    assert review.sufficiency.facts[0].support[0].quote == source.chunk.text
    assert witnesses["sufficiency"]["accepted"] is True


def test_fact_witness_reuses_exact_claim_quote_after_extraction_typography_damage(source):
    source.chunk.text = "The method used crowdsourced �labMT� scores for the analysis."
    value = draft(
        source.chunk.text,
        text="The method used crowdsourced labMT scores.",
    )
    parsed = review_payload(value.model_dump())
    parsed["sufficiency"]["facts"][0]["support"] = [
        {
            "chunk_id": "measurement",
            "quote": "The method used crowdsourced “labMT” scores for the analysis.",
        }
    ]

    answer, review, witnesses = review_answer(
        parsed,
        value,
        [source],
        requested_facts=requested_facts(),
        question="What was the test accuracy?",
    )

    assert answer.status == "answered"
    assert review.sufficiency.facts[0].support[0].quote == source.chunk.text
    assert witnesses["sufficiency"]["accepted"] is True


def test_supported_fact_witnesses_cannot_skip_a_linked_claim(source):
    source.chunk.text = (
        "On the held-out test set, the method achieved 87% accuracy. "
        "The study also evaluated a baseline."
    )
    value = draft("On the held-out test set, the method achieved 87% accuracy.")
    value.claims.append(
        value.claims[0].model_copy(
            update={
                "text": "The study evaluated a baseline.",
                "support": [
                    value.claims[0]
                    .support[0]
                    .model_copy(update={"quote": "The study also evaluated a baseline."})
                ],
            }
        )
    )
    parsed = review_payload(value.model_dump())
    parsed["sufficiency"]["facts"][0]["claim_indices"] = [0, 1]
    parsed["sufficiency"]["short_answer"]["claim_indices"] = [0, 1]
    with pytest.raises(InferenceError) as failed:
        review_answer(
            parsed,
            value,
            [source],
            requested_facts=requested_facts(),
            question="What was the test accuracy?",
        )
    assert failed.value.code == "invalid_review"
    assert "Every linked final claim needs" in str(failed.value)


def test_uncovered_requested_fact_repairs_answer_to_abstention(source):
    value = draft(source.chunk.text)
    requirements = [
        *requested_facts(),
        RequestedFact(
            id="baseline",
            question_quote="baseline accuracy",
            request="What was the baseline accuracy?",
            conditions=["baseline", "accuracy"],
        ),
    ]
    parsed = review_payload(value.model_dump())
    parsed["sufficiency"]["facts"].append(
        {
            "requirement_id": "baseline",
            "status": "missing",
            "claim_indices": [],
            "support": [],
            "reason": "No baseline accuracy is reported.",
        }
    )
    answer, _, witnesses = review_answer(
        parsed,
        value,
        [source],
        requested_facts=requirements,
        question="What was the test accuracy and baseline accuracy?",
    )
    assert answer.status == "insufficient_evidence"
    assert answer.claims == []
    assert answer.short_answer == "unanswerable"
    assert "baseline" in answer.missing_evidence
    assert not witnesses["sufficiency"]["accepted"]


def test_real_witness_in_available_but_unlinked_source_does_not_certify_fact(source):
    value = draft(source.chunk.text)
    other = source.model_copy(deep=True)
    other.chunk.id = "uncited"
    parsed = review_payload(value.model_dump())
    parsed["sufficiency"]["facts"][0]["support"] = [
        {"chunk_id": "uncited", "quote": source.chunk.text}
    ]
    with pytest.raises(InferenceError) as failed:
        review_answer(
            parsed,
            value,
            [source, other],
            requested_facts=requested_facts(),
            question="What was the test accuracy?",
        )
    assert failed.value.code == "invalid_review"


def test_answered_review_with_admitted_missing_evidence_abstains(source):
    value = draft(source.chunk.text)
    value.missing_evidence = "The baseline measurement is not available."
    answer, _, witnesses = review_answer(
        review_payload(value.model_dump()),
        value,
        [source],
        requested_facts=requested_facts(),
        question="What was the test accuracy?",
    )
    assert answer.status == "insufficient_evidence"
    assert value.missing_evidence in answer.missing_evidence
    assert witnesses["sufficiency"]["final_status"] == "insufficient_evidence"


@pytest.mark.parametrize("decision", ["supported", "insufficient_evidence"])
@pytest.mark.parametrize("reword_gap", [False, True])
def test_review_can_agree_with_correct_abstention_without_issues(source, decision, reword_gap):
    value = AnswerDraft(
        status="insufficient_evidence",
        missing_evidence="The passage does not report the requested experimental conditions.",
        short_answer="unanswerable",
    )
    parsed = review_payload(value.model_dump(), decision=decision)
    if reword_gap:
        parsed["answer"]["missing_evidence"] = "Evidence under the requested conditions is absent."
    answer, _, _ = review_answer(
        parsed,
        value,
        [source],
        requested_facts=requested_facts(),
        question="What was the test accuracy?",
    )
    assert answer.status == "insufficient_evidence"
    assert answer.short_answer == "unanswerable"
    assert answer.missing_evidence == parsed["answer"]["missing_evidence"]


def test_supported_review_rejects_substantive_text_drift(source):
    value = draft(source.chunk.text)
    parsed = review_payload(value.model_dump(), decision="supported")
    parsed["answer"]["claims"][0]["text"] = "The reviewer paraphrased the claim."
    parsed["answer"]["short_answer"] = "99%"
    with pytest.raises(InferenceError) as failed:
        review_answer(
            parsed,
            value,
            [source],
            requested_facts=requested_facts(),
            question="What was the test accuracy?",
        )
    assert failed.value.code == "invalid_review"
    assert "factual content" in str(failed.value)


def test_review_contract_requires_claim_local_support_for_proper_names():
    assert "citation locality for every material proper name" in REVIEW_SYSTEM
    assert "paper or resource identity" in REVIEW_SYSTEM
    assert "Evidence attached to another claim" in REVIEW_SYSTEM
    assert "reported aggregation, normalization or dispersion" in REVIEW_SYSTEM
    assert "another task or evaluation scope" in REVIEW_SYSTEM
    assert "reuse the claims' factual terminology" in REVIEW_SYSTEM
    assert "authors' own proposed method" in REVIEW_SYSTEM
    assert "reported measure" in REVIEW_SYSTEM
    assert "condition or qualification in short_answer" in REVIEW_SYSTEM
    assert "authoritative short-answer check" in REVIEW_SYSTEM
    assert "Do not revise an unsupported request" in REVIEW_SYSTEM
    assert "a selective subset" in REVIEW_SYSTEM
    assert "ordinary plural list request" in REVIEW_SYSTEM
    assert "Preserve the source's subject, action and object" in REVIEW_SYSTEM
    assert "closed relevant set" in REVIEW_SYSTEM
    assert "fixed-count identity question" in REVIEW_SYSTEM
    assert "major components" in REVIEW_SYSTEM
    assert "directly supported architectures or mechanisms" in REVIEW_SYSTEM


def test_revised_factual_change_still_requires_explicit_issues(source):
    value = draft(source.chunk.text)
    parsed = review_payload(value.model_dump(), decision="revised")
    parsed["answer"]["short_answer"] = "99%"
    with pytest.raises(InferenceError) as failed:
        review_answer(
            parsed,
            value,
            [source],
            requested_facts=requested_facts(),
            question="What was the test accuracy?",
        )
    assert failed.value.code == "invalid_review"
    assert "issues" in str(failed.value)


def test_supported_review_cannot_change_citations(source):
    value = draft(source.chunk.text)
    parsed = review_payload(value.model_dump(), decision="supported")
    parsed["answer"]["claims"][0]["citations"] = ["other"]
    with pytest.raises(InferenceError) as failed:
        review_answer(
            parsed,
            value,
            [source],
            requested_facts=requested_facts(),
            question="What was the test accuracy?",
        )
    assert failed.value.code == "invalid_review"
    assert "structure" in str(failed.value)


def test_supported_review_may_normalize_typographic_punctuation(source):
    value = draft(source.chunk.text, text="Dernoncourt et al.’s score was 87%.")
    parsed = review_payload(value.model_dump())
    parsed["answer"]["claims"][0]["text"] = "Dernoncourt et al.'s score was 87%."
    answer, _, witnesses = review_answer(
        parsed,
        value,
        [source],
        requested_facts=requested_facts(),
        question="What was the test accuracy?",
    )
    assert answer.status == "answered"
    assert witnesses["sufficiency"]["accepted"]


def test_supported_review_may_replace_dash_with_comma(source):
    value = draft(source.chunk.text)
    value.short_answer = "First paper: Yes\u2014dot attention."
    parsed = review_payload(value.model_dump())
    parsed["answer"]["short_answer"] = "First paper: Yes, dot attention."
    answer, _, witnesses = review_answer(
        parsed,
        value,
        [source],
        requested_facts=requested_facts(),
        question="What was the test accuracy?",
    )
    assert answer.status == "answered"
    assert witnesses["sufficiency"]["accepted"]


def test_supported_review_may_normalize_intra_word_hyphens(source):
    value = draft(source.chunk.text, text="The model transfers relation-specific information.")
    parsed = review_payload(value.model_dump())
    parsed["answer"]["claims"][0]["text"] = "The model transfers relation specific information."
    answer, _, witnesses = review_answer(
        parsed,
        value,
        [source],
        requested_facts=requested_facts(),
        question="What was the test accuracy?",
    )
    assert answer.claims[0].text == value.claims[0].text
    assert witnesses["sufficiency"]["accepted"]


def test_review_contract_failure_exposes_safe_actionable_reason(source):
    value = draft(source.chunk.text)
    parsed = review_payload(value.model_dump())
    parsed["sufficiency"]["facts"] = []
    with pytest.raises(InferenceError) as failed:
        review_answer(
            parsed,
            value,
            [source],
            requested_facts=requested_facts(),
            question="What was the test accuracy?",
        )
    assert str(failed.value) == "Sufficiency must assess every frozen requirement exactly once"
    assert failed.value.code == "invalid_review"


def test_review_schema_failure_does_not_echo_untrusted_input(source):
    value = draft(source.chunk.text)
    parsed = review_payload(value.model_dump())
    parsed["decision"] = "untrusted-sensitive-model-output"
    with pytest.raises(InferenceError) as failed:
        review_answer(
            parsed,
            value,
            [source],
            requested_facts=requested_facts(),
            question="What was the test accuracy?",
        )
    assert failed.value.code == "invalid_review"
    assert "literal_error" in str(failed.value)
    assert "untrusted-sensitive-model-output" not in str(failed.value)


def test_fully_supported_answer_is_not_needlessly_abstained(source):
    value = draft(source.chunk.text)
    answer, _, witnesses = review_answer(
        review_payload(value.model_dump()),
        value,
        [source],
        requested_facts=requested_facts(),
        question="What was the test accuracy?",
    )
    assert answer == value
    assert witnesses["sufficiency"]["accepted"]


def test_valid_review_abstention_keeps_specific_gap(source):
    value = AnswerDraft(
        status="insufficient_evidence",
        missing_evidence="The available passage does not report test accuracy.",
        short_answer="unanswerable",
    )
    answer, _, witnesses = review_answer(
        review_payload(value.model_dump()),
        value,
        [source],
        requested_facts=requested_facts(),
        question="What was the test accuracy?",
    )
    assert answer == value
    assert witnesses["quoted_claims"] == 0


def test_revised_answer_must_still_satisfy_all_question_obligations(source):
    value = AnswerDraft(
        status="insufficient_evidence",
        missing_evidence="The test accuracy under the requested conditions is absent.",
        short_answer="unanswerable",
    )
    parsed = review_payload(
        draft(source.chunk.text).model_dump(),
        decision="revised",
        issues=[{"category": "incomplete", "reason": "An accuracy passage was found."}],
    )
    parsed["sufficiency"]["facts"][0].update(
        status="unsupported",
        reason="The reported accuracy is not under the requested zero-shot conditions.",
    )
    answer, _, _ = review_answer(
        parsed,
        value,
        [source],
        requested_facts=requested_facts(),
        question="What was the test accuracy?",
    )
    assert answer.status == "insufficient_evidence"


async def test_separate_review_corrects_claim_and_preserves_auditable_issue(source):
    class Index:
        def retrieve(self, *_args, **_kwargs):
            return RetrievalResult(hits=[source])

    class Provider:
        async def generate(self, request):
            value = draft(source.chunk.text, text="The method achieved 99% test accuracy.")
            if request.system == REVIEW_SYSTEM:
                payload = json.loads(request.user)
                assert payload["numeric_anchor_warnings"]
                value.claims[0].text = "The method achieved 87% test accuracy."
                parsed = review_payload(
                    value.model_dump(),
                    decision="revised",
                    issues=[
                        {
                            "claim_index": 0,
                            "category": "contradicted",
                            "reason": "The source reports 87%, not 99%.",
                        }
                    ],
                )
            else:
                parsed = generation(value.model_dump())
            return SimpleNamespace(parsed=parsed, receipt={})

    result = await AnswerService(Index(), Provider()).answer("What was the test accuracy?")
    assert "87%" in result.answer.claims[0].text
    assert result.receipt["review"]["decision"] == "revised"
    assert [item["phase"] for item in result.receipt["calls"]] == ["answer", "review"]


async def test_generation_and_review_receive_selected_source_extraction_warnings(source):
    source.extraction = ExtractionQuality(
        parser="native-tables-ocr-v6",
        paper_qualification="partial",
        warnings=["page:3:table_text_coverage_unqualified"],
    )

    class Index:
        def retrieve(self, *_args, **_kwargs):
            return RetrievalResult(hits=[source])

    class Provider:
        async def generate(self, request):
            evidence = json.loads(request.user)["evidence"]
            assert evidence[0]["extraction"]["warnings"] == source.extraction.warnings
            value = draft(source.chunk.text).model_dump()
            return SimpleNamespace(
                parsed=review_payload(value)
                if request.system == REVIEW_SYSTEM
                else generation(value),
                receipt={},
            )

    result = await AnswerService(Index(), Provider()).answer("What was the test accuracy?")
    assert result.sources[0].extraction == source.extraction


@pytest.mark.parametrize(
    ("failure", "code"),
    [(TimeoutError, "timeout"), (ConnectionError, "provider_unavailable")],
)
async def test_review_transport_failure_retains_prior_observed_usage(source, failure, code):
    class Index:
        def retrieve(self, *_args, **_kwargs):
            return RetrievalResult(hits=[source])

    class Provider:
        async def generate(self, request):
            if request.system == REVIEW_SYSTEM:
                raise failure("untrusted transport details")
            return SimpleNamespace(
                parsed=generation(draft(source.chunk.text).model_dump()),
                receipt={"usage": {"input_tokens": 100, "output_tokens": 20}},
            )

    audit = {}
    with pytest.raises(InferenceError) as error:
        await AnswerService(Index(), Provider()).answer("What was the test accuracy?", audit=audit)
    assert error.value.code == code
    assert error.value.receipt["calls"][0]["usage"]["input_tokens"] == 100
    assert audit["calls"][-1] == {"phase": "review", "error_class": code}
    assert "untrusted" not in str(error.value)


async def test_cancelled_review_keeps_request_local_usage_without_swallowing_cancellation(source):
    entered = asyncio.Event()

    class Index:
        def retrieve(self, *_args, **_kwargs):
            return RetrievalResult(hits=[source])

    class Provider:
        async def generate(self, request):
            if request.system == REVIEW_SYSTEM:
                entered.set()
                await asyncio.Event().wait()
            return SimpleNamespace(
                parsed=generation(draft(source.chunk.text).model_dump()),
                receipt={"usage": {"input_tokens": 100, "output_tokens": 20}},
            )

    audit = {}
    task = asyncio.create_task(
        AnswerService(Index(), Provider()).answer("What was the test accuracy?", audit=audit)
    )
    await asyncio.wait_for(entered.wait(), 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert audit["calls"][0]["usage"]["output_tokens"] == 20
    assert audit["calls"][-1] == {"phase": "review", "error_class": "cancelled"}


async def test_repeated_invalid_review_fails_closed_after_one_repair(source):
    class Index:
        def retrieve(self, *_args, **_kwargs):
            return RetrievalResult(hits=[source])

    class Provider:
        async def generate(self, request):
            value = draft(source.chunk.text)
            if request.system == REVIEW_SYSTEM:
                feedback = json.loads(request.user).get("validation_feedback")
                if feedback is not None:
                    assert feedback["error_code"] == "invalid_review"
                    assert "structure" in feedback["error_message"]
                    assert "every linked claim" in feedback["instruction"]
                value = draft(source.chunk.text, citation="other")
                parsed = review_payload(value.model_dump())
            else:
                parsed = generation(value.model_dump())
            return SimpleNamespace(parsed=parsed, receipt={})

    result = await AnswerService(Index(), Provider()).answer("What was the test accuracy?")
    assert result.answer.status == "insufficient_evidence"
    assert result.answer.short_answer == "unanswerable"
    assert result.receipt["review"]["decision"] == "insufficient_evidence"
    assert result.receipt["review"]["validation_status"] == "failed"
    assert result.receipt["review"]["error_code"] == "invalid_review"
    assert result.receipt["review"]["repair_attempted"] is True
    assert result.receipt["review"]["call_budget"] == {
        "used": 3,
        "limit": 4,
        "exhausted": False,
    }
    assert result.receipt["grounding"]["quotes_checked"] == 0
    assert (
        result.receipt["citation_validation"]
        == "invalid_review_fail_closed_no_answer_claims_emitted"
    )
    assert [item["phase"] for item in result.receipt["calls"]] == [
        "answer",
        "review",
        "review_repair",
    ]


async def test_invalid_review_at_call_budget_is_an_accounted_abstention(source):
    from paper_lens.quality import classify_quality_case

    class Index:
        def retrieve(self, *_args, **_kwargs):
            return RetrievalResult(hits=[source])

    class Provider:
        async def generate(self, request):
            payload = json.loads(request.user)
            if request.system == REVIEW_SYSTEM:
                value = draft(source.chunk.text, citation="other")
                parsed = review_payload(value.model_dump())
            elif "history" in payload:
                parsed = {"query": "What was the test accuracy?"}
            else:
                parsed = generation(draft(source.chunk.text).model_dump())
            return SimpleNamespace(parsed=parsed, receipt={})

    result = await AnswerService(Index(), Provider()).answer(
        "What was the test accuracy?",
        history=[{"role": "user", "content": "Earlier context."}],
    )

    assert result.answer.status == "insufficient_evidence"
    assert result.answer.short_answer == "unanswerable"
    assert result.receipt["review"]["decision"] == "insufficient_evidence"
    assert result.receipt["review"]["validation_status"] == "failed"
    assert result.receipt["review"]["error_code"] == "invalid_review"
    assert result.receipt["review"]["call_budget"] == {
        "used": 4,
        "limit": 4,
        "exhausted": True,
    }
    assert result.receipt["review"]["sufficiency"]["accepted"] is False
    assert [item["phase"] for item in result.receipt["calls"]] == [
        "rewrite",
        "answer",
        "review",
        "review_repair",
    ]
    assert (
        classify_quality_case(
            {
                "error": None,
                "metrics": {"answerable": True},
                "result": {
                    "answer": result.answer.model_dump(),
                    "receipt": result.receipt,
                },
            }
        )
        == "false_answer_or_over_abstention"
    )


async def test_malformed_generation_has_one_recorded_repair_not_an_unbounded_retry(source):
    class Index:
        def retrieve(self, *_args, **_kwargs):
            return RetrievalResult(hits=[source])

    class Provider:
        calls = 0

        async def generate(self, request):
            self.calls += 1
            if self.calls == 1:
                raise InferenceError(
                    "malformed_json",
                    "Invalid response",
                    receipt={"inference_calls_observed": 1},
                    response_text="untrusted rejected output",
                )
            value = draft(source.chunk.text).model_dump()
            if request.system == REVIEW_SYSTEM:
                parsed = review_payload(value)
            else:
                feedback = json.loads(request.user)["validation_feedback"]
                assert feedback["error_code"] == "malformed_json"
                assert feedback["rejected_output"] == "untrusted rejected output"
                parsed = generation(value)
            return SimpleNamespace(parsed=parsed, receipt={"inference_calls_observed": 1})

    provider = Provider()
    result = await AnswerService(Index(), provider).answer("What was the test accuracy?")
    assert provider.calls == 3
    assert [item["phase"] for item in result.receipt["calls"]] == [
        "answer",
        "answer_repair",
        "review",
    ]
    assert result.receipt["calls"][0]["error_class"] == "malformed_json"


async def test_repeated_malformed_output_stops_after_one_repair(source):
    class Index:
        def retrieve(self, *_args, **_kwargs):
            return RetrievalResult(hits=[source])

    class Provider:
        calls = 0

        async def generate(self, _request):
            self.calls += 1
            raise InferenceError("malformed_json", "Invalid response")

    provider = Provider()
    with pytest.raises(InferenceError):
        await AnswerService(Index(), provider).answer("What was the test accuracy?")
    assert provider.calls == 2
