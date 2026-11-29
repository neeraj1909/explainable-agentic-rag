from __future__ import annotations

import argparse
import inspect
import json
import math
import sys
from collections.abc import Sequence
from contextlib import redirect_stdout
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any
from pydantic import BaseModel, Field

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langgraph.checkpoint.memory import InMemorySaver, PersistentDict
from langgraph.graph import StateGraph, START, END

from app.config import get_llm_client
from app.contracts import ProgressEvent, RAGMode, RAGRequest, RAGResponse
from app.graphs.state import AgentName, OrchestratedGraphRAGState
from app.rag.config import TOP_K
from app.rag.retriever import build_attributed_retriever
from app.rag.two_step_rag import format_context
from app.tools.verification_tools import calculate_faithfulness_stub
from app.observability import setup_phoenix_tracing


CHECKPOINT_DIR = Path(".langgraph_checkpoints")
CHECKPOINT_FILE = CHECKPOINT_DIR / "orchestrated_graph.pkl"


def build_persistent_checkpointer(
    checkpoint_file: Path = CHECKPOINT_FILE,
) -> InMemorySaver:
    checkpoint_file.parent.mkdir(parents=True, exist_ok=True)

    return InMemorySaver(
        factory=partial(
            PersistentDict,
            filename=str(checkpoint_file),
        )
    )


class RouteStepModel(BaseModel):
    step: int
    agent: str
    decision: str
    reason: str
    called_by: str | None = None


class OrchestratorOutput(BaseModel):
    task_plan: list[str] = Field(default_factory=list)
    next_agent: AgentName
    orchestrator_decision_reason: str
    route_history: list[dict[str, Any]] = Field(default_factory=list)


class QueryPlannerOutput(BaseModel):
    query: str
    retry_count: int
    docs: list[Any] = Field(default_factory=list)
    context: str = ""
    answer: str = ""
    explanation: str = ""
    needs_verification: bool = False
    faithfulness_score: float | None = None
    unsupported_claims: list[str] = Field(default_factory=list)
    verified: bool = False
    verification_method: str | None = None
    verification_verdict: str | None = None
    verification_claims: list[dict[str, Any]] = Field(default_factory=list)
    route_history: list[dict[str, Any]] = Field(default_factory=list)


class RetrieverOutput(BaseModel):
    query: str
    context: str
    relevance_reason: str
    route_history: list[dict[str, Any]] = Field(default_factory=list)


class ExplainerOutput(BaseModel):
    answer: str
    explanation: str
    needs_verification: bool = True
    route_history: list[dict[str, Any]] = Field(default_factory=list)


class VerifierOutput(BaseModel):
    faithfulness_score: float
    unsupported_claims: list[str] = Field(default_factory=list)
    verified: bool
    needs_verification: bool = False
    verification_method: str | None = None
    verification_verdict: str | None = None
    verification_claims: list[dict[str, Any]] = Field(default_factory=list)
    route_history: list[dict[str, Any]] = Field(default_factory=list)


class FinalOutput(BaseModel):
    answer: str | None = None
    draft_answer: str | None = None
    explanation: str | None = None
    sources: list[dict[str, Any]] = Field(default_factory=list)

    faithfulness_score: float | None = None
    unsupported_claims: list[str] = Field(default_factory=list)
    verified: bool = False
    verification_method: str | None = None
    verification_verdict: str | None = None
    verification_claims: list[dict[str, Any]] = Field(default_factory=list)

    retry_count: int = 0
    max_retries: int = 2
    needs_human_review: bool = False
    human_review_reason: str | None = None

    task_plan: list[str] = Field(default_factory=list)
    route_history: list[dict[str, Any]] = Field(default_factory=list)


query_planner_prompt = ChatPromptTemplate.from_template(
    """
    You are a retrieval query planning agent.
    
    Your job:
    - Create or improve a search query for document retrieval.
    - Do not answer the user's question.
    - Return only the search query.
    
    User question:
    {question}
    
    Previous query:
    {query}
    
    Retry count:
    {retry_count}
    
    Reason the previous attempt was weak:
    {reason}
    
    Unsupported claims from previous answer:
    {unsupported_claims}
    
    Improved retrieval query:
    """
)


explainer_prompt = ChatPromptTemplate.from_template(
    """
    You are an answer/ explainer agent in a orchestrated-graph RAG system.
    
    Your job:
    - Answer the user's question using only the provided context.
    - Cite source and chunk_id metadata when possible.
    - If the answer is not supported by the context, say:
      "I don't know based on the provided documents."
    - Do not invent facts.
    
    Question:
    {question}
    
    Context:
    {context}
    
    Answer: 
    """
)


def _append_route(
    state: OrchestratedGraphRAGState,
    agent: str,
    decision: str,
    reason: str,
    called_by: str | None = "orchestrator",
) -> list[dict[str, Any]]:
    route_history = list(state.get("route_history", []))

    route_step = RouteStepModel(
        step=len(route_history) + 1,
        agent=agent,
        decision=decision,
        reason=reason,
        called_by=called_by,
    )

    route_history.append(route_step.model_dump(exclude_none=True))

    return route_history


class OrchestratorAgent:
    """
    Rule-based orchestrator for the role-based graph.

    It does not retrieve, answer, or verify directly.
    It only decides which specialist agent should run next.
    """

    def __call__(self, state: OrchestratedGraphRAGState) -> dict[str, Any]:
        task_plan = state.get(
            "task_plan",
            [
                "Plan retrieval query",
                "Retrieval evidence",
                "Generate grounded answer",
                "Verify answer against evidence",
                "Finalize auditable response",
            ],
        )

        retry_count = state.get("retry_count", 0)
        max_retries = state.get("max_retries", 2)

        if not state.get("query"):
            next_agent: AgentName = "query_planner"
            reason = "No retrieval query exists yet."

        elif not state.get("docs") and not state.get("retrieval_attempted"):
            next_agent: AgentName = "retriever_agent"
            reason = "A query exists, but evidence has not been retrieved yet."

        elif not state.get("docs"):
            next_agent = "query_planner" if retry_count < max_retries else "finalize"
            reason = "Retrieval returned no evidence; retry or stop at the retry limit."

        elif not state.get("answer"):
            next_agent: AgentName = "explainer_agent"
            reason = "Evidence is available, but no answer has been generated yet"

        elif state.get("needs_verification", False):
            next_agent = "verifier_agent"
            reason = "An answer exists, but it has not been verified yet."

        elif state.get("verified"):
            next_agent: AgentName = "finalize"
            reason = "Automated assessment supports the answer."

        elif retry_count < max_retries:
            next_agent: AgentName = "query_planner"
            reason = (
                "Answer was not verified, but retry budget remains. "
                "Improve the retrieval query and try again."
            )

        else:
            next_agent: AgentName = "finalize"
            reason = (
                "Answer was not verified and retry budget is exhausted. "
                "Finalize with verification failure details."
            )

        output = OrchestratorOutput(
            task_plan=task_plan,
            next_agent=next_agent,
            orchestrator_decision_reason=reason,
            route_history=_append_route(
                state=state,
                agent="orchestrator",
                decision=next_agent,
                reason=reason,
                called_by=None,
            ),
        )

        return output.model_dump()


class QueryPlannerAgent:
    """
    Agent responsible for creating the initial retrieval query and improving it
    after failed verification.
    """

    def __init__(self, query_chain):
        self.query_chain = query_chain

    def __call__(self, state: OrchestratedGraphRAGState) -> dict[str, Any]:
        current_query = state.get("query") or state["question"]
        retry_count = state.get("retry_count", 0)

        should_rewrite = (
            bool(state.get("answer")) or state.get("retrieval_attempted", False)
        ) and not state.get("verified", False)

        if should_rewrite:
            reason = state.get(
                "orchestration_decision_reason",
                "Previous answer failed verification.",
            )

            rewritten_query = self.query_chain.invoke(
                {
                    "question": state["question"],
                    "query": current_query,
                    "retry_count": retry_count,
                    "reason": reason,
                    "unsupported_claims": state.get("unsupported_claims", []),
                }
            ).strip()

            next_retry_count = retry_count + 1
            query = rewritten_query or current_query

        else:
            query = current_query
            next_retry_count = retry_count

        output = QueryPlannerOutput(
            query=query,
            retry_count=next_retry_count,
            docs=[],
            context="",
            answer="",
            explanation="",
            needs_verification=False,
            route_history=_append_route(
                state=state,
                agent="query_planner",
                decision="query_ready",
                reason=(
                    "Improved query after failed verification."
                    if should_rewrite
                    else "Prepared initial retrieval query."
                ),
            ),
        )

        payload = output.model_dump()
        payload["retrieval_attempted"] = False
        return payload


class RetrieverAgent:
    """
    Agent responsible only for retrieving evidence from the existing retriever.
    """

    def __init__(self, retriever):
        self.retriever = retriever

    def __call__(self, state: OrchestratedGraphRAGState) -> dict[str, Any]:
        query = state.get("query") or state["question"]
        docs = self.retriever.invoke(query)

        relevance_reason = (
            f"Retrieved {len(docs)} document chunks."
            if docs
            else "No document chunks retrieved."
        )

        output = RetrieverOutput(
            query=query,
            docs=[],
            context=format_context(docs),
            relevance_reason=relevance_reason,
            route_history=_append_route(
                state=state,
                agent="retriever_agent",
                decision="evidence_retrieved",
                reason=relevance_reason,
            ),
        )

        payload = output.model_dump(exclude={"docs"})
        payload["docs"] = docs
        payload["retrieval_attempted"] = True

        return payload


class ExplainerAgent:
    """
    Agent responsible only for producing an answer from verified/ retrieved context.
    """

    def __init__(self, answer_chain):
        self.answer_chain = answer_chain

    def __call__(self, state: OrchestratedGraphRAGState) -> dict[str, Any]:
        answer = self.answer_chain.invoke(
            {
                "question": state["question"],
                "context": state.get("context", ""),
            }
        )

        output = ExplainerOutput(
            answer=answer,
            explanation=(
                "The answer was generated by the explainer agent from retrieved "
                "document chunks using a grounded RAG prompt."
            ),
            needs_verification=True,
            route_history=_append_route(
                state=state,
                agent="explainer_agent",
                decision="answer_generated",
                reason="Generated a context-grounded draft answer.",
            ),
        )

        return output.model_dump()


class _DuplicateEvidenceIdentifier(ValueError):
    """A retrieved chunk ID cannot unambiguously identify its evidence."""


def _supported_claims(claims: Any, evidence_ids: list[str]) -> bool:
    """Require nonempty, well-formed support tied to unambiguous evidence."""
    if (
        not isinstance(claims, list)
        or not claims
        or not evidence_ids
        or len(set(evidence_ids)) != len(evidence_ids)
    ):
        return False
    for claim in claims:
        if not isinstance(claim, dict):
            return False
        text, ids = claim.get("claim"), claim.get("evidence_chunk_ids")
        if (
            not isinstance(text, str)
            or not text.strip()
            or claim.get("status") != "supported"
            or not isinstance(ids, list)
            or not ids
            or not all(isinstance(item, str) and item in evidence_ids for item in ids)
            or len(ids) != len(set(ids))
        ):
            return False
    return True


class VerifierAgent:
    """
    Agent responsible only for checking whether the answer is supported by context.
    """

    def __init__(
        self,
        faithfulness_threshold: float = 0.50,
        verifier: Any = calculate_faithfulness_stub,
    ):
        self.faithfulness_threshold = faithfulness_threshold
        self.verifier = verifier

    def __call__(self, state: OrchestratedGraphRAGState) -> dict[str, Any]:
        kwargs = {
            "answer": state.get("answer", ""),
            "evidence": state.get("context", ""),
            "threshold": self.faithfulness_threshold,
        }
        try:
            evidence_ids = [
                value
                for doc in state.get("docs", [])
                if isinstance((value := _doc_metadata(doc).get("chunk_id")), str)
                and value.strip()
            ]
            if len(evidence_ids) != len(set(evidence_ids)):
                # The response adapter deduplicates evidence by chunk ID; do
                # not judge ambiguous evidence that cannot survive that mapping.
                raise _DuplicateEvidenceIdentifier
            parameters = inspect.signature(self.verifier).parameters
            if "evidence_chunk_ids" in parameters:
                kwargs["evidence_chunk_ids"] = set(evidence_ids)
            payload = json.loads(self.verifier(**kwargs))
            if not isinstance(payload, dict):
                raise ValueError("verifier response must be an object")
            faithfulness_score = payload.get("faithfulness_score", 0.0)
            unsupported_claims = payload.get("unsupported_claims", [])
            if (
                isinstance(faithfulness_score, bool)
                or not isinstance(faithfulness_score, (int, float))
                or not math.isfinite(faithfulness_score)
                or not 0 <= faithfulness_score <= 1
                or not isinstance(unsupported_claims, list)
                or not all(
                    isinstance(item, str) and item.strip()
                    for item in unsupported_claims
                )
                or not isinstance(payload.get("claims", []), list)
                or not all(isinstance(item, dict) for item in payload.get("claims", []))
                or any(
                    payload.get(key) is not None and not isinstance(payload[key], str)
                    for key in ("method", "verdict")
                )
            ):
                raise ValueError("invalid verifier payload")
            unsupported_claims = list(
                dict.fromkeys(item.strip() for item in unsupported_claims)
            )
        except _DuplicateEvidenceIdentifier:
            payload = {
                "verdict": "duplicate_evidence_identifiers",
                "method": "verification_error",
            }
            faithfulness_score = 0.0
            unsupported_claims = []
        except Exception:
            # Provider and parsing errors may include sensitive input; keep the
            # state fail-closed without copying the exception into the response.
            payload = {
                "verdict": "assessment_unavailable",
                "method": "verification_error",
            }
            faithfulness_score = 0.0
            unsupported_claims = []

        verified = (
            payload.get("verified") is True
            and payload.get("method") == "semantic_claim_assessment"
            and payload.get("verdict") == "supported"
            and faithfulness_score >= self.faithfulness_threshold
            and not unsupported_claims
            and _supported_claims(payload.get("claims"), evidence_ids)
            and bool(state.get("docs"))
            and bool(state.get("context", "").strip())
        )

        reason = (
            "Automated assessment judged the answer supported by the evidence."
            if verified
            else "Semantic verification is unavailable or claims are unsupported."
        )

        output = VerifierOutput(
            faithfulness_score=faithfulness_score,
            unsupported_claims=unsupported_claims,
            verified=verified,
            needs_verification=False,
            verification_method=payload.get("method"),
            verification_verdict=payload.get("verdict"),
            verification_claims=payload.get("claims", []),
            route_history=_append_route(
                state=state,
                agent="verifier_agent",
                decision="assessment_supported"
                if verified
                else "assessment_not_supported",
                reason=reason,
            ),
        )

        return output.model_dump()


def route_from_orchestrator(state: OrchestratedGraphRAGState) -> AgentName:
    return state.get("next_agent", "finalize")


def _doc_metadata(doc: Document | dict[str, Any]) -> dict[str, Any]:
    if isinstance(doc, dict):
        return doc.get("metadata", {})
    return doc.metadata


def _doc_content(doc: Document | dict[str, Any]) -> str | None:
    if isinstance(doc, dict):
        return doc.get("page_content") or doc.get("content")
    return doc.page_content


def finalize(state: OrchestratedGraphRAGState) -> dict[str, Any]:
    docs = state.get("docs", [])

    sources = []

    for doc in docs:
        metadata = _doc_metadata(doc)

        sources.append(
            {
                "source": metadata.get("source"),
                "chunk_id": metadata.get("chunk_id"),
                "page": metadata.get("page"),
                "content": _doc_content(doc),
                "retriever_score": metadata.get("retriever_score"),
                "retriever_rank": metadata.get("retriever_rank"),
                "reranker_score": metadata.get("reranker_score"),
                "selected_rank": metadata.get("selected_rank"),
                "reason_selected": metadata.get("reason_selected"),
            }
        )

    retry_count = state.get("retry_count", 0)
    max_retries = state.get("max_retries", 2)
    answer = state.get("answer") or ""
    evidence_ids = [
        chunk_id
        for doc in docs
        if isinstance((chunk_id := _doc_metadata(doc).get("chunk_id")), str)
        and chunk_id.strip()
    ]
    # The assessment is automated and fallible, but only its positive result
    # permits release. Missing evidence and incomplete checks fail closed.
    release = (
        state.get("verified") is True
        and state.get("verification_method") == "semantic_claim_assessment"
        and state.get("verification_verdict") == "supported"
        and _supported_claims(state.get("verification_claims"), evidence_ids)
        and not state.get("needs_verification", False)
        and bool(answer.strip())
        and bool(docs)
        and bool(state.get("context", "").strip())
        and not state.get("unsupported_claims")
    )

    final_output = FinalOutput(
        answer=answer
        if release
        else "I cannot provide a supported answer based on the retrieved evidence.",
        draft_answer=None,
        explanation=state.get("explanation"),
        sources=sources,
        faithfulness_score=state.get("faithfulness_score"),
        unsupported_claims=state.get("unsupported_claims", []),
        verified=release,
        verification_method=state.get("verification_method"),
        verification_verdict=state.get("verification_verdict"),
        verification_claims=state.get("verification_claims", []),
        retry_count=retry_count,
        max_retries=max_retries,
        needs_human_review=False,
        human_review_reason=None,
        task_plan=state.get("task_plan", []),
        route_history=_append_route(
            state=state,
            agent="finalize",
            decision="answer_released" if release else "answer_withheld",
            reason=(
                "Automated assessment supported the answer."
                if release
                else "No answer passed the evidence assessment."
            ),
        ),
    )

    return {"final": final_output.model_dump()}


@dataclass(slots=True)
class OrchestratedGraphNodes:
    """Injectable specialist nodes for the orchestrator-led graph."""

    orchestrator: Any
    query_planner: Any
    retriever: Any
    explainer: Any
    verifier: Any
    finalizer: Any


def build_orchestrated_graph_nodes(
    k: int = TOP_K,
    *,
    retriever: Any | None = None,
    llm: Any | None = None,
    query_chain: Any | None = None,
    answer_chain: Any | None = None,
    verifier: Any = calculate_faithfulness_stub,
) -> OrchestratedGraphNodes:
    """Construct specialist nodes while allowing complete fake injection."""

    resolved_retriever = (
        retriever if retriever is not None else build_attributed_retriever(k=k)
    )
    if query_chain is None or answer_chain is None:
        resolved_llm = llm if llm is not None else get_llm_client()
        query_chain = (
            query_chain or query_planner_prompt | resolved_llm | StrOutputParser()
        )
        answer_chain = (
            answer_chain or explainer_prompt | resolved_llm | StrOutputParser()
        )

    return OrchestratedGraphNodes(
        orchestrator=OrchestratorAgent(),
        query_planner=QueryPlannerAgent(query_chain),
        retriever=RetrieverAgent(resolved_retriever),
        explainer=ExplainerAgent(answer_chain),
        verifier=VerifierAgent(verifier=verifier),
        finalizer=finalize,
    )


def build_orchestrated_graph_rag_graph(
    k: int = TOP_K,
    checkpoint_file: Path = CHECKPOINT_FILE,
    *,
    nodes: OrchestratedGraphNodes | None = None,
    checkpointer: Any | None = None,
):
    """
    Build an orchestrator-led orchestrated-graph RAG workflow using existing project
    components.

    Agents:
    - OrchestratorAgent: decides next specialist.
    - QueryPlannerAgent: prepares or rewrites retrieval query.
    - RetrieverAgent: retrieves attributed evidence.
    - ExplainerAgent: generates grounded answer.
    - VerifierAgent: checks answer faithfulness.
    - Finalizer: returns auditable final payload.
    """

    resolved_nodes = nodes or build_orchestrated_graph_nodes(k=k)

    graph = StateGraph(OrchestratedGraphRAGState)

    graph.add_node("orchestrator", resolved_nodes.orchestrator)
    graph.add_node("query_planner", resolved_nodes.query_planner)
    graph.add_node("retriever_agent", resolved_nodes.retriever)
    graph.add_node("explainer_agent", resolved_nodes.explainer)
    graph.add_node("verifier_agent", resolved_nodes.verifier)
    graph.add_node("finalize", resolved_nodes.finalizer)

    graph.add_edge(START, "orchestrator")

    graph.add_conditional_edges(
        "orchestrator",
        route_from_orchestrator,
        {
            "query_planner": "query_planner",
            "retriever_agent": "retriever_agent",
            "explainer_agent": "explainer_agent",
            "verifier_agent": "verifier_agent",
            "finalize": "finalize",
        },
    )

    graph.add_edge("query_planner", "orchestrator")
    graph.add_edge("retriever_agent", "orchestrator")
    graph.add_edge("explainer_agent", "orchestrator")
    graph.add_edge("verifier_agent", "orchestrator")
    graph.add_edge("finalize", END)

    resolved_checkpointer = (
        checkpointer
        if checkpointer is not None
        else build_persistent_checkpointer(checkpoint_file)
    )

    return graph.compile(checkpointer=resolved_checkpointer)


def stream_orchestrated_graph_rag_graph_event(
    question: str,
    k: int = TOP_K,
    max_retries: int = 2,
    thread_id: str = "default",
    checkpoint_file: Path = CHECKPOINT_FILE,
    *,
    service: Any | None = None,
):
    resolved_service = service or _build_orchestrated_graph_service(
        k=k,
        checkpoint_file=checkpoint_file,
    )
    yield from resolved_service.stream(
        RAGRequest(
            query=question,
            mode=RAGMode.orchestrated_graph,
            top_k=k,
            max_retries=max_retries,
            thread_id=thread_id,
            stream=True,
        )
    )


def print_orchestrated_graph_rag_stream(
    question: str,
    k: int = TOP_K,
    max_retries: int = 2,
    thread_id: str = "default",
    *,
    service: Any | None = None,
) -> RAGResponse | None:
    final_result: RAGResponse | None = None

    for event in stream_orchestrated_graph_rag_graph_event(
        question=question,
        k=k,
        max_retries=max_retries,
        thread_id=thread_id,
        service=service,
    ):
        if isinstance(event, ProgressEvent):
            print(f"[{event.event}] {event.message}")
        else:
            final_result = event

    return final_result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the canonical orchestrator-led orchestrated-graph RAG workflow."
    )
    parser.add_argument("--query", required=True, help="Question to answer.")
    parser.add_argument("--k", type=int, default=TOP_K)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--thread-id", default="orchestrated-graph-cli")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--stream", action="store_true")
    return parser.parse_args(argv)


def main(
    argv: Sequence[str] | None = None,
    *,
    service: Any | None = None,
) -> None:
    args = parse_args(argv)
    with redirect_stdout(sys.stderr):
        setup_phoenix_tracing()

    resolved_service = service or _build_orchestrated_graph_service(k=args.k)
    request = RAGRequest(
        query=args.query,
        mode=RAGMode.orchestrated_graph,
        top_k=args.k,
        max_retries=args.max_retries,
        thread_id=args.thread_id,
        stream=args.stream,
    )
    if args.stream:
        final: RAGResponse | None = None
        for item in resolved_service.stream(request):
            if isinstance(item, ProgressEvent):
                print(f"[{item.event}] {item.message}", file=sys.stderr)
            else:
                final = item
        if final is None:
            raise RuntimeError(
                "orchestrated-graph stream ended without a final response"
            )
    else:
        final = resolved_service.answer(request)

    if args.json:
        print(final.model_dump_json(indent=2))
    else:
        from app.rag.cli import format_canonical_response

        print(format_canonical_response(final))


def _build_orchestrated_graph_service(
    *,
    k: int,
    checkpoint_file: Path | None = None,
):
    from app.bootstrap import build_default_rag_service

    return build_default_rag_service(
        modes=(RAGMode.orchestrated_graph,),
        top_k=k,
        checkpoint_file=checkpoint_file,
    )


if __name__ == "__main__":
    main()
