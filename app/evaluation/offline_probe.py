"""Controlled offline probes of real RAG adapters and graphs (not a model benchmark).

Run against two source checkouts with identical inputs. Uses lexical TF-IDF over
PDFs and a deterministic extractive stand-in; the agent decision is scripted.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path

from langchain_core.documents import Document
from langgraph.checkpoint.memory import InMemorySaver
from sklearn.feature_extraction.text import TfidfVectorizer
from app.contracts import RAGMode, RAGRequest
from app.graphs.agentic_rag_graph import RagGraphNodes, build_rag_graph
from app.graphs.orchestrated_graph import (
    OrchestratorAgent,
    QueryPlannerAgent,
    RetrieverAgent,
    ExplainerAgent,
    VerifierAgent,
    OrchestratedGraphNodes,
    build_orchestrated_graph_rag_graph,
    finalize,
)
from app.rag.agentic_rag import make_retrieval_tool
from app.rag.loaders import load_pdf_documents
from app.rag.mode_adapters import (
    TwoStepModeAdapter,
    AgenticModeAdapter,
    GraphModeAdapter,
    OrchestratedGraphModeAdapter,
)
import app.rag.mode_adapters as mode_adapters
from app.rag.splitter import split_documents
from app.services.rag_service import RunContext


class LexicalRetriever:
    def __init__(self):
        self.docs = split_documents(load_pdf_documents(Path("docs")))
        self.vectorizer = TfidfVectorizer(
            stop_words="english", max_features=100000, dtype=float
        )
        self.matrix = self.vectorizer.fit_transform([d.page_content for d in self.docs])

    def invoke(self, query):
        if "[FORCE EMPTY]" in query:
            return []
        scores = (self.matrix @ self.vectorizer.transform([query]).T).toarray().ravel()
        indices = scores.argsort()[::-1][:4]
        return [
            Document(
                page_content=self.docs[i].page_content,
                metadata={
                    **self.docs[i].metadata,
                    "retriever_score": float(scores[i]),
                    "retriever_rank": rank,
                    "selected_rank": rank,
                    "reason_selected": "TF-IDF cosine rank (controlled offline probe)",
                },
            )
            for rank, i in enumerate(indices, 1)
            if scores[i] > 0
        ]


class ExtractiveChain:
    def invoke(self, payload):
        context = payload.get("context", "")
        # Select actual retrieved text, rather than fabricate a claim.
        parts = re.split(r"\]\s*\n", context, maxsplit=1)
        text = parts[1].strip() if len(parts) > 1 else ""
        if not text:
            return "I cannot answer from the provided evidence."
        return re.split(r"(?<=[.!?])\s+", " ".join(text.split()), maxsplit=1)[0][:350]


class RewriteChain:
    def invoke(self, payload):
        return payload.get("question", "")


class ScriptedAgent:
    """Stand-in for model tool decisions, exercising the production adapter/tool."""

    def __init__(self, retriever):
        self.tool = make_retrieval_tool(retriever=retriever)
        self.answer = ExtractiveChain()

    def invoke(self, payload):
        question = payload["messages"][0]["content"]
        result = self.tool.invoke({"query": question, "k": 4})
        items = json.loads(result)["results"]
        context = "\n\n".join(f"[source={x['source']}]\n{x['content']}" for x in items)
        answer = self.answer.invoke({"context": context})
        return {
            "messages": [
                {
                    "type": "ai",
                    "content": "",
                    "tool_calls": [
                        {
                            "name": "retrieve_documents",
                            "args": {"query": question},
                            "id": "call-1",
                        }
                    ],
                },
                {"type": "tool", "content": result},
                {"type": "ai", "content": answer},
            ]
        }


def systems(retriever):
    answer, rewrite = ExtractiveChain(), RewriteChain()
    single = build_rag_graph(
        nodes=RagGraphNodes(retriever, answer, rewrite), checkpointer=InMemorySaver()
    )
    nodes = OrchestratedGraphNodes(
        orchestrator=OrchestratorAgent(),
        query_planner=QueryPlannerAgent(rewrite),
        retriever=RetrieverAgent(retriever),
        explainer=ExplainerAgent(answer),
        verifier=VerifierAgent(),
        finalizer=finalize,
    )
    multi = build_orchestrated_graph_rag_graph(
        nodes=nodes, checkpointer=InMemorySaver()
    )
    return {
        RAGMode.two_step: TwoStepModeAdapter(retriever, answer),
        RAGMode.agentic: AgenticModeAdapter(ScriptedAgent(retriever)),
        RAGMode.graph: GraphModeAdapter(single),
        RAGMode.orchestrated_graph: OrchestratedGraphModeAdapter(multi),
    }


def cases():
    base = [
        json.loads(line)
        for line in Path("app/evaluation/eval_dataset.jsonl").read_text().splitlines()
    ]
    variants = (
        "{}",
        "Based on the documents, {}",
        "Please answer from the corpus: {}",
        "Using the research papers, {}",
        "Provide evidence for this question: {}",
    )
    for index, item in enumerate(base, 1):
        for variant, template in enumerate(variants, 1):
            yield {
                "id": f"topic-{index:02d}-variant-{variant}",
                "topic": index,
                "question": template.format(item["user_input"]),
                "reference": item["reference"],
                "sources": item["expected_relevant_sources"],
                "kind": "source-labelled variant",
            }
    yield {
        "id": "forced-empty",
        "topic": None,
        "question": "[FORCE EMPTY] What does the corpus say about this?",
        "reference": "Insufficient evidence.",
        "sources": [],
        "kind": "forced empty retrieval",
    }


def token_f1(answer, reference):
    # Lexical overlap only; does not judge truth, entailment or correctness.
    a = Counter(re.findall(r"\w+", answer.lower()))
    b = Counter(re.findall(r"\w+", reference.lower()))
    common = sum((a & b).values())
    return 2 * common / (sum(a.values()) + sum(b.values())) if a and b else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    # The historical empty-retrieval loop can otherwise grow its checkpoint
    # state until the process exhausts memory. Use the same cap for both runs.
    original_graph_config = mode_adapters._graph_config

    def bounded_graph_config(request, context):
        return {**original_graph_config(request, context), "recursion_limit": 30}

    mode_adapters._graph_config = bounded_graph_config
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("")
    retriever = LexicalRetriever()
    adapters = systems(retriever)
    rows = []
    for case in cases():
        for mode, adapter in adapters.items():
            started = time.perf_counter()
            row = {"case": case, "mode": mode.value, "controlled": True}
            try:
                request = RAGRequest(
                    query=case["question"],
                    mode=mode,
                    top_k=4,
                    max_retries=1,
                    thread_id=f"probe-{case['id']}-{mode.value}",
                )
                response = adapter.answer(
                    request, RunContext(run_id=f"probe-{case['id']}-{mode.value}")
                )
                sources = {e.source for e in response.evidence if e.source}
                expected = set(case["sources"])
                row.update(
                    status="success",
                    response=response.model_dump(mode="json"),
                    source_hit=bool(sources & expected) if expected else None,
                    source_recall=len(sources & expected) / len(expected)
                    if expected
                    else None,
                    source_precision=len(sources & expected) / len(sources)
                    if expected and sources
                    else (0.0 if expected else None),
                    lexical_reference_f1=token_f1(response.answer, case["reference"]),
                    source_metadata_complete=bool(response.evidence)
                    and all(
                        e.source and e.chunk_id and e.page is not None
                        for e in response.evidence
                    ),
                    citation_in_answer=any(
                        e.chunk_id in response.answer for e in response.evidence
                    ),
                    route_present=bool(response.route_history),
                )
            except Exception as exc:
                row.update(
                    status="failed", error_type=type(exc).__name__, error=str(exc)
                )
            row["wall_ms"] = (time.perf_counter() - started) * 1000
            rows.append(row)
            with args.output.open("a", encoding="utf-8") as result_file:
                result_file.write(json.dumps(row, ensure_ascii=False) + "\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    )
    print(
        json.dumps(
            {
                "rows": len(rows),
                "successes": sum(x["status"] == "success" for x in rows),
                "output": str(args.output),
            }
        )
    )


if __name__ == "__main__":
    main()
