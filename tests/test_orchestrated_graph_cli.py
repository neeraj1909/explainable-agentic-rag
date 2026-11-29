"""Public naming of the orchestrated graph workflow."""

from app.contracts import RAGMode, RAGResponse
from app.evaluation import cli as evaluation_cli
from app.rag import cli as rag_cli


def test_preferred_mode_is_accepted_by_cli_and_evaluation():
    mode = "orchestrated-graph"
    assert (
        rag_cli.parse_args(["--query", "What happened?", "--mode", mode]).mode == mode
    )
    assert evaluation_cli.parse_args(["--modes", mode]).modes == [mode]
    assert RAGMode(mode).value == mode


def test_cli_dispatches_orchestrated_graph_without_injected_service(monkeypatch):
    calls = []

    class Service:
        def answer(self, request):
            calls.append(request.mode)
            return RAGResponse(mode=request.mode, answer="An answer.")

    def build_service(modes, *, top_k):
        assert modes == (RAGMode.orchestrated_graph,)
        return Service()

    monkeypatch.setattr(rag_cli, "_build_service", build_service)
    response = rag_cli.run_query("orchestrated-graph", "What happened?")
    assert calls == [RAGMode.orchestrated_graph]
    assert response.mode is RAGMode.orchestrated_graph
