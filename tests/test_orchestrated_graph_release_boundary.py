"""Provider-free checks across the graph, adapter, and service boundaries."""

import pytest
from langchain_core.documents import Document
from langgraph.checkpoint.memory import InMemorySaver

from app.contracts import RAGMode, RAGRequest, RAGResponse
from app.graphs.orchestrated_graph import (
    build_orchestrated_graph_nodes,
    build_orchestrated_graph_rag_graph,
)
from app.rag.mode_adapters import OrchestratedGraphModeAdapter
from app.schemas import NextAction
from app.services.rag_service import ModeHandler, RAGService, RunContext
from app.tools.semantic_verification import SemanticVerifier

ANSWER = "The treatment reduced mortality by 10%."


class Retriever:
    def __init__(self, *, empty=False):
        self.empty = empty

    def invoke(self, query):
        if self.empty:
            return []
        return [
            Document(
                page_content=ANSWER,
                metadata={"source": "paper.pdf", "chunk_id": "chunk-1", "page": 0},
            )
        ]


class Chain:
    def __init__(self, answer):
        self.answer = answer

    def invoke(self, payload):
        return self.answer


def build_service(assessment, *, empty=False):
    def assess(_messages):
        if isinstance(assessment, Exception):
            raise assessment
        return assessment

    nodes = build_orchestrated_graph_nodes(
        retriever=Retriever(empty=empty),
        query_chain=Chain("treatment"),
        answer_chain=Chain(ANSWER),
        verifier=SemanticVerifier(assess),
    )
    graph = build_orchestrated_graph_rag_graph(nodes=nodes, checkpointer=InMemorySaver())
    adapter = OrchestratedGraphModeAdapter(graph)
    return RAGService(
        mode_handlers={RAGMode.orchestrated_graph: ModeHandler(adapter.answer, adapter.stream)},
        run_context_provider=lambda request: RunContext(run_id="release-boundary"),
    )


def claim(status="supported", chunk_id="chunk-1"):
    return {
        "claim": ANSWER,
        "status": status,
        "evidence_chunk_ids": [chunk_id],
    }


def request():
    return RAGRequest(query="What happened?", mode=RAGMode.orchestrated_graph, max_retries=0)


def test_semantically_supported_answer_reaches_service_and_stream():
    service = build_service({"claims": [claim()]})
    direct = service.answer(request())
    streamed = list(service.stream(request()))[-1]
    for response in (direct, streamed):
        assert isinstance(response, RAGResponse)
        assert response.answer == ANSWER
        assert response.verification.verified is True
        assert response.verification.claims[0].evidence_chunk_ids == ["chunk-1"]
        assert response.evidence[0].chunk_id == "chunk-1"
        assert response.next_action == NextAction.no_follow_up_needed
        assert response.draft_answer is None


@pytest.mark.parametrize(
    "assessment,empty",
    [
        ({"claims": [claim("contradicted")]}, False),
        ({"claims": [claim("insufficient")]}, False),
        ({"claims": [claim(chunk_id="missing")]}, False),
        ({"claims": []}, False),
        (TimeoutError("provider failed"), False),
        ({"claims": [claim()]}, True),
    ],
)
def test_unverified_response_abstains_at_service_boundary(assessment, empty):
    response = build_service(assessment, empty=empty).answer(request())
    assert response.answer != ANSWER
    assert response.verification.verified is False
    assert response.draft_answer is None
    assert response.next_action is not NextAction.human_review
