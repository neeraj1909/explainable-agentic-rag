import json

import pytest
from langchain_core.documents import Document
from langgraph.checkpoint.memory import InMemorySaver

from app.graphs import agentic_rag_graph, multi_agent_graph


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
            "verdict": "faithful",
            "method": "fake_verifier",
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


def test_multi_agent_graph_runs_with_injected_nodes_only(monkeypatch) -> None:
    monkeypatch.setattr(multi_agent_graph, "get_llm_client", fail_provider_construction)
    monkeypatch.setattr(
        multi_agent_graph,
        "build_attributed_retriever",
        fail_provider_construction,
    )
    nodes = multi_agent_graph.MultiAgentGraphNodes(
        orchestrator=multi_agent_graph.OrchestratorAgent(),
        query_planner=multi_agent_graph.QueryPlannerAgent(FakeChain("grounded query")),
        retriever=multi_agent_graph.RetrieverAgent(FakeRetriever()),
        explainer=multi_agent_graph.ExplainerAgent(FakeChain("Grounded answer.")),
        verifier=multi_agent_graph.VerifierAgent(
            faithfulness_threshold=0.35,
            verifier=fake_verifier,
        ),
        finalizer=multi_agent_graph.finalize,
    )

    graph = multi_agent_graph.build_multi_agent_rag_graph(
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

    assert result["final"]["answer"] == "Grounded answer."
    assert result["final"]["verified"] is True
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


def test_multi_agent_empty_retrieval_stops_within_retry_budget() -> None:
    class EmptyRetriever:
        def __init__(self):
            self.calls = 0

        def invoke(self, query):
            self.calls += 1
            return []

    retriever = EmptyRetriever()
    nodes = multi_agent_graph.build_multi_agent_graph_nodes(
        retriever=retriever,
        query_chain=FakeChain("new query"),
        answer_chain=FakeChain("fabricated answer"),
    )
    graph = multi_agent_graph.build_multi_agent_rag_graph(
        nodes=nodes, checkpointer=InMemorySaver()
    )
    result = graph.invoke(
        {"question": "What is known?", "retry_count": 0, "max_retries": 2},
        {"configurable": {"thread_id": "empty"}},
    )
    assert retriever.calls == 3
    assert result["final"]["needs_human_review"] is True
    assert "fabricated answer" not in result["final"]["answer"]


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
