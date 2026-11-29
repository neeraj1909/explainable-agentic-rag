"""Offline checks for evaluation draft authority and provenance boundaries."""

import asyncio
import json

import pytest

from app.evaluation import evaluate_orchestrated_graph_drafts as runner


def test_select_answer_preserves_draft_authority():
    pending = {
        "draft_answer": "A draft",
        "answer": "Human review required",
        "verification": {"verified": True},
        "next_action": "human_review",
    }
    assert runner.select_answer(pending) == ("A draft", "unverified_draft")
    pending["draft_answer"] = None
    assert runner.select_answer(pending) == ("", "withheld")
    pending["answer"] = "Approved answer"
    pending["next_action"] = "no_follow_up_needed"
    assert runner.select_answer(pending) == ("Approved answer", "released_answer")
    pending["draft_answer"] = "An older draft"
    assert runner.select_answer(pending) == ("Approved answer", "released_answer")


def test_resume_refuses_mixed_provenance(tmp_path):
    runner.prepare_output(tmp_path, "responses", {"model": "one"})
    (tmp_path / "responses.jsonl").write_text("{}\n")
    runner.prepare_output(tmp_path, "responses", {"model": "one"})
    with pytest.raises(ValueError, match="provenance differs"):
        runner.prepare_output(tmp_path, "responses", {"model": "two"})


def test_scoring_rejects_duplicated_or_mismatched_cases(tmp_path, monkeypatch):
    case = {"id": "id-1", "question": "Q", "reference": "R"}
    row = {"case": case, "mode": "orchestrated-graph", "status": "success", "response": {}}
    (tmp_path / "responses.jsonl").write_text(
        json.dumps(row) + "\n" + json.dumps(row) + "\n"
    )
    monkeypatch.setattr(runner, "load_cases", lambda: [case])
    with pytest.raises(ValueError, match="duplicate"):
        asyncio.run(runner.score(tmp_path, "custom", 1))


def test_custom_judge_schema_rejects_false_non_abstention():
    j = {
        "chunk_relevance": [True],
        "reference_claims": [{"claim": "r", "supported": True}],
        "response_type": "abstention",
        "correctness": "complete",
        "answer_relevance": "not_applicable",
        "answer_claims": [],
        "citations": "not_applicable",
        "reason": "none",
    }
    assert not runner.valid_judgment(j, 1)
    j["correctness"] = "not_applicable"
    assert runner.valid_judgment(j, 1)


def test_collection_records_matched_settings_and_injects_llm(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import app.bootstrap

    settings = SimpleNamespace(
        chat_model="test-chat",
        embedding_model="test-embedding",
        use_reranker=False,
        docs_dir="docs",
        chunk_size=800,
        chunk_overlap=120,
        fetch_k_multiplier=4,
        chat_timeout_seconds=30,
        embedding_timeout_seconds=45,
    )
    case = {"id": "a-01", "question": "q", "reference": "r"}
    calls = {}
    sentinel_llm = object()

    class FakeService:
        def answer(self, request):
            return SimpleNamespace(
                model_dump=lambda **_: {
                    "answer": "pending",
                    "draft_answer": "draft",
                    "next_action": "human_review",
                    "verification": {"verified": False},
                }
            )

    def fake_llm(**kwargs):
        calls["llm"] = kwargs
        return sentinel_llm

    def fake_service(**kwargs):
        calls["service"] = kwargs
        return FakeService()

    monkeypatch.setattr(runner, "get_settings", lambda: settings)
    monkeypatch.setattr(runner, "get_llm_client", fake_llm)
    monkeypatch.setattr(runner, "load_cases", lambda: [case])
    monkeypatch.setattr(runner, "digest", lambda _: "hash")
    monkeypatch.setattr(runner, "tree_digest", lambda _: "tree-hash")
    monkeypatch.setattr(app.bootstrap, "build_default_rag_service", fake_service)
    runner.run_collection(tmp_path)
    assert calls["llm"] == {"settings": settings, "streaming": False, "temperature": 0}
    assert calls["service"]["llm"] is sentinel_llm
    metadata = json.loads((tmp_path / "responses-provenance.json").read_text())
    assert {
        k: metadata[k]
        for k in (
            "temperature",
            "streaming",
            "chunk_size",
            "chunk_overlap",
            "fetch_k_multiplier",
            "chat_timeout_seconds",
            "embedding_timeout_seconds",
        )
    } == {
        "temperature": 0,
        "streaming": False,
        "chunk_size": 800,
        "chunk_overlap": 120,
        "fetch_k_multiplier": 4,
        "chat_timeout_seconds": 30,
        "embedding_timeout_seconds": 45,
    }
