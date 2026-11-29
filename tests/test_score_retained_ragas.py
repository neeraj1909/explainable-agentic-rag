"""Tests for retained-result scoring boundaries without network calls."""

import asyncio
import json

import pytest
from types import SimpleNamespace

from app.evaluation import score_retained_ragas as runner
from app.evaluation.metrics import EvaluationSample, MetricBinding, RagasMetricSuite


class FakeMetric:
    def __init__(self):
        self.calls = 0

    async def ascore(self, **kwargs):
        self.calls += 1
        return SimpleNamespace(value=0.75)


def test_abstentions_skip_answer_metrics_and_successful_runs_resume(
    tmp_path, monkeypatch
):
    sample = EvaluationSample(
        user_input="q", response="a", retrieved_contexts=["c"], reference="r"
    )
    rows = [
        ({"case": {"id": "a"}, "mode": "graph"}, sample, False),
        ({"case": {"id": "b"}, "mode": "orchestrated-graph"}, sample, True),
    ]
    context, answer = FakeMetric(), FakeMetric()
    suite = RagasMetricSuite(
        bindings=(
            MetricBinding(
                "context_recall",
                context,
                ("user_input", "reference", "retrieved_contexts"),
            ),
            MetricBinding(
                "faithfulness", answer, ("user_input", "response", "retrieved_contexts")
            ),
        )
    )
    monkeypatch.setattr(runner, "OUTPUT", tmp_path)
    monkeypatch.setattr(runner, "load_samples", lambda: rows)
    monkeypatch.setattr(runner, "sha256", lambda _: "hash")
    monkeypatch.setattr(
        runner,
        "get_settings",
        lambda: SimpleNamespace(chat_model="test", embedding_model="test"),
    )
    monkeypatch.setattr(runner, "build_ragas_metric_suite", lambda **_: suite)
    asyncio.run(runner.run(None, 2))
    records = [
        json.loads(line)
        for line in (tmp_path / "scores.jsonl").read_text().splitlines()
    ]
    assert len(records) == 2
    withheld = next(r for r in records if r["case_id"] == "b")
    assert withheld["metrics"]["faithfulness"] is None
    assert context.calls == 2 and answer.calls == 1
    asyncio.run(runner.run(None, 2))
    assert context.calls == 2 and answer.calls == 1
    assert len((tmp_path / "scores.jsonl").read_text().splitlines()) == 2


def test_resume_rejects_changed_input_provenance(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "OUTPUT", tmp_path)
    monkeypatch.setattr(runner, "load_samples", lambda: [])
    monkeypatch.setattr(runner, "sha256", lambda _: "new-hash")
    monkeypatch.setattr(
        runner,
        "get_settings",
        lambda: SimpleNamespace(chat_model="test", embedding_model="test"),
    )
    monkeypatch.setattr(
        runner, "build_ragas_metric_suite", lambda **_: SimpleNamespace(bindings=())
    )
    (tmp_path / "scores.jsonl").write_text("")
    (tmp_path / "provenance.json").write_text("{}")
    with pytest.raises(ValueError, match="provenance differs"):
        asyncio.run(runner.run(None, 1))
    assert (tmp_path / "provenance.json").read_text() == "{}"
