"""Composition tests for the orchestrated-graph semantic verifier."""

from app.bootstrap import build_default_rag_service
from app.contracts import RAGMode
from app.tools.semantic_verification import SemanticAssessment, SemanticVerifier


class FakeLLM:
    def __init__(self):
        self.calls = []

    def with_structured_output(self, schema, *, method):
        self.calls.append((schema, method))
        return self

    def invoke(self, messages):
        raise AssertionError("composition must not invoke the provider")


class FakeAdapter:
    def __init__(self, graph):
        self.graph = graph

    def answer(self, *args, **kwargs):
        raise AssertionError("test should only compose the service")

    def stream(self, *args, **kwargs):
        raise AssertionError("test should only compose the service")


def install_graph_fakes(monkeypatch, captured):
    def build_nodes(**kwargs):
        captured.append(kwargs)
        return object()

    monkeypatch.setattr(
        "app.graphs.orchestrated_graph.build_orchestrated_graph_nodes", build_nodes
    )
    monkeypatch.setattr(
        "app.graphs.orchestrated_graph.build_orchestrated_graph_rag_graph",
        lambda **kwargs: object(),
    )
    monkeypatch.setattr(
        "app.graphs.orchestrated_graph.build_persistent_checkpointer",
        lambda *args: object(),
    )
    monkeypatch.setattr("app.rag.mode_adapters.OrchestratedGraphModeAdapter", FakeAdapter)


def test_orchestrated_graph_composes_injected_llm_without_provider_calls(monkeypatch):
    captured = []
    install_graph_fakes(monkeypatch, captured)
    llm = FakeLLM()
    retriever = object()

    build_default_rag_service(
        modes=[RAGMode.orchestrated_graph], top_k=5, llm=llm, retriever=retriever
    )

    assert llm.calls == [(SemanticAssessment, "json_schema")]
    assert isinstance(captured[0]["verifier"], SemanticVerifier)
    assert captured[0]["llm"] is llm
    assert captured[0]["retriever"] is retriever


def test_orchestrated_graph_accepts_injected_verifier_without_constructing_client(monkeypatch):
    captured = []
    install_graph_fakes(monkeypatch, captured)
    llm = object()
    verifier = object()

    build_default_rag_service(
        modes=[RAGMode.orchestrated_graph],
        top_k=5,
        llm=llm,
        retriever=object(),
        semantic_verifier=verifier,
    )

    assert captured[0]["verifier"] is verifier


def test_default_orchestrated_graph_uses_semantic_builder_without_invoking_provider(
    monkeypatch,
):
    captured = []
    install_graph_fakes(monkeypatch, captured)
    llm = object()
    verifier = object()
    calls = []
    monkeypatch.setattr("app.config.get_llm_client", lambda: llm)
    monkeypatch.setattr(
        "app.tools.semantic_verification.build_semantic_verifier",
        lambda: calls.append("built") or verifier,
    )

    build_default_rag_service(modes=[RAGMode.orchestrated_graph], top_k=5, retriever=object())

    assert calls == ["built"]
    assert captured[0]["verifier"] is verifier
    assert captured[0]["llm"] is llm
