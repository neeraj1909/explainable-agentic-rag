import json

import pytest
from langchain_core.documents import Document
from langgraph.checkpoint.memory import InMemorySaver

from app.contracts import ProgressEvent, RAGMode, RAGRequest, RAGResponse
from app.graphs import agentic_rag_graph, orchestrated_graph
from app.rag.mode_adapters import OrchestratedGraphModeAdapter, response_from_graph_final
from app.schemas import NextAction
from app.services.rag_service import RunContext


class FakeRetriever:
    def invoke(self, query: str) -> list[Document]:
        return [
            Document(
                page_content="Grounded answer evidence.",
                metadata={
                    "source": "docs/example.pdf",
                    "chunk_id": "chunk-1",
                    "page": 0,
                    "retriever_score": 0.2,
                    "retriever_rank": 1,
                    "selected_rank": 1,
                    "reason_selected": "Fake dependency.",
                },
            )
        ]


class FakeChain:
    def __init__(self, result: str) -> None:
        self.result = result

    def invoke(self, payload: dict) -> str:
        return self.result


def fake_verifier(*, answer: str, evidence: str, threshold: float = 0.35) -> str:
    return json.dumps(
        {
            "faithfulness_score": 1.0,
            "unsupported_claims": [],
            "verdict": "supported",
            "method": "semantic_claim_assessment",
            "claims": [
                {
                    "claim": answer,
                    "status": "supported",
                    "evidence_chunk_ids": ["chunk-1"],
                }
            ],
            "verified": True,
            "threshold": threshold,
        }
    )


def fail_provider_construction(*args, **kwargs):
    raise AssertionError("Injected graph construction must not load providers")


def test_single_graph_runs_with_injected_nodes_only(monkeypatch) -> None:
    monkeypatch.setattr(agentic_rag_graph, "get_llm_client", fail_provider_construction)
    monkeypatch.setattr(
        agentic_rag_graph,
        "build_attributed_retriever",
        fail_provider_construction,
    )
    nodes = agentic_rag_graph.RagGraphNodes(
        retriever=FakeRetriever(),
        answer_chain=FakeChain("Grounded answer."),
        rewrite_chain=FakeChain("rewritten query"),
        verifier=fake_verifier,
    )

    graph = agentic_rag_graph.build_rag_graph(
        nodes=nodes,
        checkpointer=InMemorySaver(),
    )
    result = graph.invoke(
        {"question": "What is grounded?", "retry_count": 0, "max_retries": 1},
        {"configurable": {"thread_id": "single-test"}},
    )

    assert result["final"]["answer"] == "Grounded answer."
    assert result["final"]["verified"] is True
    assert result["final"]["sources"][0]["chunk_id"] == "chunk-1"
    assert result["final"]["sources"][0]["content"] == "Grounded answer evidence."
    assert result["final"]["sources"][0]["retriever_rank"] == 1


def test_orchestrated_graph_runs_with_injected_nodes_only(monkeypatch) -> None:
    monkeypatch.setattr(orchestrated_graph, "get_llm_client", fail_provider_construction)
    monkeypatch.setattr(
        orchestrated_graph,
        "build_attributed_retriever",
        fail_provider_construction,
    )
    nodes = orchestrated_graph.OrchestratedGraphNodes(
        orchestrator=orchestrated_graph.OrchestratorAgent(),
        query_planner=orchestrated_graph.QueryPlannerAgent(FakeChain("grounded query")),
        retriever=orchestrated_graph.RetrieverAgent(FakeRetriever()),
        explainer=orchestrated_graph.ExplainerAgent(FakeChain("Grounded answer.")),
        verifier=orchestrated_graph.VerifierAgent(
            faithfulness_threshold=0.35,
            verifier=fake_verifier,
        ),
        finalizer=orchestrated_graph.finalize,
    )

    graph = orchestrated_graph.build_orchestrated_graph_rag_graph(
        nodes=nodes,
        checkpointer=InMemorySaver(),
    )
    result = graph.invoke(
        {
            "question": "What is grounded?",
            "query": "",
            "retry_count": 0,
            "max_retries": 1,
            "route_history": [],
        },
        {"configurable": {"thread_id": "multi-test"}},
    )

    # A supported machine assessment releases an answer without human approval.
    assert result["final"]["answer"] == "Grounded answer."
    assert result["final"]["draft_answer"] is None
    assert result["final"]["verified"] is True
    assert result["final"]["verification_verdict"] == "supported"
    assert result["final"]["needs_human_review"] is False
    response = response_from_graph_final(result["final"], mode=RAGMode.orchestrated_graph)
    assert response.answer == "Grounded answer."
    assert response.next_action is NextAction.no_follow_up_needed
    assert response.verification.verified is True
    assert result["final"]["route_history"]
    assert result["final"]["sources"][0]["content"] == "Grounded answer evidence."
    assert result["final"]["sources"][0]["retriever_rank"] == 1


def test_token_overlap_cannot_verify_a_contradiction() -> None:
    result = json.loads(
        agentic_rag_graph.calculate_faithfulness_stub(
            "The treatment did not reduce mortality.",
            "The treatment reduced mortality.",
        )
    )
    assert result["verified"] is False
    assert result["verdict"] != "faithful"


def test_orchestrated_graph_empty_retrieval_stops_within_retry_budget() -> None:
    class EmptyRetriever:
        def __init__(self):
            self.calls = 0

        def invoke(self, query):
            self.calls += 1
            return []

    retriever = EmptyRetriever()
    nodes = orchestrated_graph.build_orchestrated_graph_nodes(
        retriever=retriever,
        query_chain=FakeChain("new query"),
        answer_chain=FakeChain("fabricated answer"),
    )
    graph = orchestrated_graph.build_orchestrated_graph_rag_graph(
        nodes=nodes, checkpointer=InMemorySaver()
    )
    result = graph.invoke(
        {"question": "What is known?", "retry_count": 0, "max_retries": 2},
        {"configurable": {"thread_id": "empty"}},
    )
    assert retriever.calls == 3
    assert result["final"]["needs_human_review"] is False
    assert "fabricated answer" not in result["final"]["answer"]
    assert result["final"]["draft_answer"] is None


def test_orchestrated_graph_verifier_failure_is_fail_closed() -> None:
    def failing_verifier(**kwargs):
        raise RuntimeError("provider failed")

    result = orchestrated_graph.VerifierAgent(verifier=failing_verifier)(
        {"answer": "Draft.", "context": "Evidence.", "docs": FakeRetriever().invoke("")}
    )

    assert result["verified"] is False
    assert result["verification_verdict"] == "assessment_unavailable"
    assert result["verification_method"] == "verification_error"


def test_duplicate_unsupported_claims_cannot_break_canonical_response() -> None:
    def verifier(**kwargs):
        return json.dumps(
            {
                "verified": False,
                "faithfulness_score": 0,
                "unsupported_claims": ["Unsupported claim.", " Unsupported claim. "],
            }
        )

    nodes = orchestrated_graph.build_orchestrated_graph_nodes(
        retriever=FakeRetriever(),
        query_chain=FakeChain("query"),
        answer_chain=FakeChain("Draft answer."),
        verifier=verifier,
    )
    graph = orchestrated_graph.build_orchestrated_graph_rag_graph(
        nodes=nodes, checkpointer=InMemorySaver()
    )
    result = graph.invoke(
        {"question": "What is known?", "retry_count": 0, "max_retries": 0},
        {"configurable": {"thread_id": "duplicate-claims"}},
    )

    response = response_from_graph_final(result["final"], mode=RAGMode.orchestrated_graph)
    assert response.verification.unsupported_claims == ["Unsupported claim."]
    assert response.verification.verified is False
    assert response.draft_answer is None
    assert response.next_action is None


def test_conflicting_duplicate_chunk_ids_cannot_be_assessed_or_approved() -> None:
    class ConflictingRetriever:
        def invoke(self, query):
            return [
                Document(
                    page_content="The treatment reduced mortality.",
                    metadata={"source": "a.pdf", "page": 0, "chunk_id": "chunk-1"},
                ),
                Document(
                    page_content="The treatment did not reduce mortality.",
                    metadata={"source": "b.pdf", "page": 1, "chunk_id": "chunk-1"},
                ),
            ]

    calls = []

    def verifier(*, answer, evidence, threshold, evidence_chunk_ids):
        calls.append(evidence_chunk_ids)
        return fake_verifier(answer=answer, evidence=evidence, threshold=threshold)

    nodes = orchestrated_graph.build_orchestrated_graph_nodes(
        retriever=ConflictingRetriever(),
        query_chain=FakeChain("query"),
        answer_chain=FakeChain("The treatment reduced mortality."),
        verifier=verifier,
    )
    graph = orchestrated_graph.build_orchestrated_graph_rag_graph(
        nodes=nodes, checkpointer=InMemorySaver()
    )
    result = graph.invoke(
        {"question": "What happened?", "retry_count": 0, "max_retries": 0},
        {"configurable": {"thread_id": "duplicate-evidence"}},
    )
    final = result["final"]
    assert calls == []
    assert final["draft_answer"] is None
    assert final["verified"] is False
    assert final["verification_verdict"] == "duplicate_evidence_identifiers"
    response = response_from_graph_final(final, mode=RAGMode.orchestrated_graph)
    assert response.next_action is None
    assert response.verification.verified is False


def test_orchestrated_graph_retry_clears_stale_assessment_after_empty_retrieval() -> None:
    class FirstOnlyRetriever:
        def __init__(self):
            self.calls = 0

        def invoke(self, query):
            self.calls += 1
            return FakeRetriever().invoke(query) if self.calls == 1 else []

    def rejected_verifier(**kwargs):
        return json.dumps(
            {
                "verified": False,
                "faithfulness_score": 0.5,
                "unsupported_claims": ["Earlier unsupported claim."],
                "method": "semantic_claim_assessment",
                "verdict": "requires_review",
                "claims": [{"claim": "Earlier unsupported claim."}],
            }
        )

    nodes = orchestrated_graph.build_orchestrated_graph_nodes(
        retriever=FirstOnlyRetriever(),
        query_chain=FakeChain("new query"),
        answer_chain=FakeChain("Earlier draft."),
        verifier=rejected_verifier,
    )
    graph = orchestrated_graph.build_orchestrated_graph_rag_graph(
        nodes=nodes, checkpointer=InMemorySaver()
    )
    result = graph.invoke(
        {"question": "What is known?", "retry_count": 0, "max_retries": 1},
        {"configurable": {"thread_id": "retry-empty"}},
    )

    final = result["final"]
    assert final["draft_answer"] is None
    assert final["faithfulness_score"] is None
    assert final["unsupported_claims"] == []
    assert final["verification_method"] is None
    assert final["verification_verdict"] is None
    assert final["verification_claims"] == []
    response = response_from_graph_final(final, mode=RAGMode.orchestrated_graph)
    assert response.verification.score is None
    assert response.verification.claims == []
    assert response.next_action is None


def test_orchestrated_graph_stream_distinguishes_model_assessment_from_approval() -> None:
    nodes = orchestrated_graph.build_orchestrated_graph_nodes(
        retriever=FakeRetriever(),
        query_chain=FakeChain("query"),
        answer_chain=FakeChain("Draft answer."),
        verifier=fake_verifier,
    )
    adapter = OrchestratedGraphModeAdapter(
        orchestrated_graph.build_orchestrated_graph_rag_graph(
            nodes=nodes, checkpointer=InMemorySaver()
        )
    )
    request = RAGRequest(query="What is known?", mode=RAGMode.orchestrated_graph)
    items = list(adapter.stream(request, RunContext(run_id="stream-test")))
    progress = [item for item in items if isinstance(item, ProgressEvent)]

    assert any(item.decision == "assessment_supported" for item in progress)
    assert all(item.verified is not True for item in progress)
    assert not any("human review" in (item.reason or "").lower() for item in progress)
    assert isinstance(items[-1], RAGResponse)
    assert items[-1].answer == "Draft answer."
    assert items[-1].draft_answer is None
    assert items[-1].next_action is NextAction.no_follow_up_needed


@pytest.mark.parametrize(
    "decision", [{"approved": False}, {}, {"approved": "true"}, "yes"]
)
def test_single_graph_rejected_review_does_not_finalize_draft(decision) -> None:
    from langgraph.types import Command

    nodes = agentic_rag_graph.RagGraphNodes(
        retriever=FakeRetriever(),
        answer_chain=FakeChain("The treatment did not reduce mortality."),
        rewrite_chain=FakeChain("new query"),
    )
    graph = agentic_rag_graph.build_rag_graph(nodes=nodes, checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "rejected"}}
    pending = graph.invoke({"question": "What happened?", "max_retries": 0}, config)
    assert "__interrupt__" in pending
    result = graph.invoke(Command(resume=decision), config)
    if "final" not in result:
        assert graph.get_state(config).next == ("human_review",)
        return
    assert result["final"]["needs_human_review"] is True
    assert "treatment" not in result["final"]["answer"]


def test_single_graph_approved_review_can_finalize_draft() -> None:
    from langgraph.types import Command

    nodes = agentic_rag_graph.RagGraphNodes(
        retriever=FakeRetriever(),
        answer_chain=FakeChain("Draft answer."),
        rewrite_chain=FakeChain("new query"),
    )
    graph = agentic_rag_graph.build_rag_graph(nodes=nodes, checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "approved"}}
    pending = graph.invoke({"question": "What happened?", "max_retries": 0}, config)
    assert "__interrupt__" in pending
    result = graph.invoke(Command(resume={"approved": True}), config)
    assert result["final"]["answer"] == "Draft answer."
    assert result["final"]["human_approved"] is True


@pytest.mark.parametrize(
    "assessment",
    [
        {"method": "token_overlap_stub", "verdict": "supported", "claims": []},
        {"method": "semantic_claim_assessment", "verdict": "supported", "claims": []},
        {
            "method": "semantic_claim_assessment",
            "verdict": "supported",
            "claims": [
                {
                    "claim": "A",
                    "status": "contradicted",
                    "evidence_chunk_ids": ["chunk-1"],
                }
            ],
        },
        {
            "method": "semantic_claim_assessment",
            "verdict": "supported",
            "claims": [
                {
                    "claim": "A",
                    "status": "supported",
                    "evidence_chunk_ids": ["not-retrieved"],
                }
            ],
        },
    ],
)
def test_untrustworthy_positive_verifier_payload_never_releases(assessment) -> None:
    def verifier(**kwargs):
        return json.dumps(
            {
                **assessment,
                "verified": True,
                "faithfulness_score": 1.0,
                "unsupported_claims": [],
            }
        )

    nodes = orchestrated_graph.build_orchestrated_graph_nodes(
        retriever=FakeRetriever(),
        query_chain=FakeChain("query"),
        answer_chain=FakeChain("Unsupported draft."),
        verifier=verifier,
    )
    graph = orchestrated_graph.build_orchestrated_graph_rag_graph(
        nodes=nodes, checkpointer=InMemorySaver()
    )
    final = graph.invoke(
        {"question": "What is known?", "retry_count": 0, "max_retries": 0},
        {"configurable": {"thread_id": "bad-assessment"}},
    )["final"]
    assert final["verified"] is False
    assert "Unsupported draft" not in final["answer"]
    assert final["draft_answer"] is None
    assert final["needs_human_review"] is False


@pytest.mark.parametrize(
    "claims",
    [
        "invalid",
        ["invalid"],
        [{"claim": "A", "status": "supported", "evidence_chunk_ids": [{}]}],
    ],
)
def test_malformed_claims_fail_closed_without_error(claims) -> None:
    def verifier(**kwargs):
        return json.dumps(
            {
                "verified": True,
                "faithfulness_score": 1.0,
                "unsupported_claims": [],
                "method": "semantic_claim_assessment",
                "verdict": "supported",
                "claims": claims,
            }
        )

    result = orchestrated_graph.VerifierAgent(verifier=verifier)(
        {"answer": "A", "context": "Evidence", "docs": FakeRetriever().invoke("")}
    )
    assert result["verified"] is False


def test_stale_verified_state_cannot_bypass_finalization() -> None:
    final = orchestrated_graph.finalize(
        {
            "answer": "Stale answer.",
            "verified": True,
            "needs_verification": False,
            "context": "Fresh evidence",
            "docs": FakeRetriever().invoke(""),
            "verification_method": "semantic_claim_assessment",
            "verification_verdict": "supported",
            "verification_claims": [
                {
                    "claim": "Stale answer.",
                    "status": "supported",
                    "evidence_chunk_ids": ["old-chunk"],
                }
            ],
        }
    )["final"]
    assert final["verified"] is False
    assert "Stale answer" not in final["answer"]
