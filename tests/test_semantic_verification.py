"""Boundary tests for schema-bound semantic verification."""

import json

import pytest

from app.tools.semantic_verification import SemanticVerifier

EVIDENCE = (
    "[source=paper.pdf chunk=chunk-1 page=0]\nThe treatment reduced mortality by 10%."
)


def assess(result, answer="The treatment reduced mortality by 10%.", evidence=EVIDENCE):
    return json.loads(SemanticVerifier(lambda messages: result)(answer, evidence))


def claim(status="supported", ids=None, text="The treatment reduced mortality by 10%."):
    return {
        "claim": text,
        "status": status,
        "evidence_chunk_ids": ["chunk-1"] if ids is None else ids,
    }


def test_supported_claim_with_valid_evidence_is_assessed():
    result = assess({"claims": [claim()]})
    assert result["verified"] is True
    assert result["method"] == "semantic_claim_assessment"
    assert result["claims"][0]["evidence_chunk_ids"] == ["chunk-1"]


@pytest.mark.parametrize(
    "text",
    [
        "The treatment did not reduce mortality.",
        "The treatment reduced mortality by 20%.",
    ],
)
def test_contradicted_negation_and_number_fail_closed(text):
    result = assess({"claims": [claim("contradicted", text=text)]}, answer=text)
    assert result["verified"] is False
    assert result["unsupported_claims"] == [text]


def test_mixed_claims_do_not_verify():
    result = assess(
        {
            "claims": [
                claim(),
                claim("insufficient", ids=[], text="It cured all patients."),
            ]
        }
    )
    assert result["verified"] is False
    assert result["faithfulness_score"] == 0.5


@pytest.mark.parametrize(
    "result",
    [
        None,
        {},
        {"claims": []},
        {"claims": [claim(ids=["chunk-999"])]},
        {"claims": [claim(ids=[])]},
    ],
)
def test_malformed_or_missing_evidence_ids_fail_closed(result):
    assert assess(result)["verified"] is False


@pytest.mark.parametrize(
    "answer,evidence",
    [("", EVIDENCE), ("answer", ""), ("answer", "Evidence without chunk metadata")],
)
def test_empty_inputs_do_not_call_provider(answer, evidence):
    def fail(_):
        raise AssertionError("provider must not run")

    assert json.loads(SemanticVerifier(fail)(answer, evidence))["verified"] is False


def test_provider_failure_is_redacted_and_fail_closed():
    def fail(_):
        raise TimeoutError("secret-value")

    raw = SemanticVerifier(fail)("answer", EVIDENCE)
    assert json.loads(raw)["verified"] is False
    assert "secret-value" not in raw


def test_claim_id_must_belong_to_actual_retrieved_docs_when_provided():
    assessor = SemanticVerifier(lambda messages: {"claims": [claim()]})
    result = json.loads(assessor("answer", EVIDENCE, evidence_chunk_ids={"chunk-2"}))
    assert result["verified"] is False


def test_duplicate_claims_fail_closed():
    result = assess({"claims": [claim(), claim("contradicted")]})
    assert result["verified"] is False
    assert result["verdict"] == "duplicate_claims"


def test_duplicate_evidence_ids_fail_closed():
    result = assess({"claims": [claim(ids=["chunk-1", "chunk-1"])]})
    assert result["verified"] is False
    assert result["verdict"] == "duplicate_evidence_identifiers"


@pytest.mark.parametrize(
    "answer",
    [
        "The treatment reduced mortality by 10%. [chunk-evil]",
        "The treatment reduced mortality by 10%. [source=paper.pdf, chunk_id=chunk-evil]",
        "The treatment reduced mortality by 10%. [source=paper.pdf, chunk_id=made-up]",
    ],
)
def test_unknown_explicit_answer_citations_fail_closed_before_model(answer):
    result = assess({"claims": [claim()]}, answer=answer)
    assert result["verified"] is False
    assert result["verdict"] == "invalid_answer_citations"


def test_known_chunk_citation_and_ordinary_bibliography_are_accepted():
    answer = "The treatment reduced mortality by 10% [chunk-1]; see also [12]."
    result = assess({"claims": [claim()]}, answer=answer)
    assert result["verified"] is True
